"""The HTTP interface. Handlers check and translate; the worker thread does the work."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response

from kvern.api.http import AccessKey, BodyLimit, EventStream, error_response, watch_disconnect
from kvern.api.schemas import ChatRequest, GenerateRequest, TokenizeRequest
from kvern.api.worker import EngineWorker, Job, NotReadyError
from kvern.config import EngineConfig
from kvern.engine import InferenceEngine
from kvern.exceptions import (
    InvalidRequestError,
    QueueFullError,
    QueueTimeoutError,
    RequestTimeoutError,
)
from kvern.runtime.memory import GPUUtilization

logger = logging.getLogger(__name__)

# Metrics are only numbers about the server, and Prometheus asks for them without a key.
PUBLIC_PATHS = frozenset({"/", "/health", "/ready", "/metrics"})
PAGE = Path(__file__).with_name("page.html")


def create_app(
    config: EngineConfig,
    load: Callable[[], InferenceEngine] | None = None,
    api_key: str | None = None,
    on_load_failure: Callable[[], None] = lambda: None,
) -> FastAPI:
    worker = EngineWorker(
        load or (lambda: InferenceEngine.from_config(config)),
        config.scheduler.max_waiting_requests,
        on_load_failure=on_load_failure,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        worker.start()  # Loads the model in the background. Until then, /ready says no.
        try:
            yield
        finally:
            await asyncio.to_thread(worker.stop)
            tokenizing.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Kvern", lifespan=lifespan)
    app.state.worker = worker
    app.add_middleware(BodyLimit, max_bytes=config.server.max_body_bytes)
    if api_key:
        app.add_middleware(AccessKey, key=api_key, public=PUBLIC_PATHS)
    _add_error_handlers(app)

    model_name = config.model.name
    started_at = time.time()
    # A long text would hold up every other request, so this happens in a thread, one at a time.
    tokenizing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvern-tokenizer")

    async def encode(request: Request, function: Callable, text) -> list[int]:
        """Tokenize, unless the client leaves before it is its turn."""
        async with watch_disconnect(request.receive) as unless_gone:
            loop = asyncio.get_running_loop()
            return await unless_gone(loop.run_in_executor(tokenizing, function, text))

    def submit(prompt_ids: list[int], body: GenerateRequest | ChatRequest) -> Job:
        engine = worker.ready_engine()
        defaults = config.generation
        # Only a limit the client asked for may be too large. The default one gives way.
        room = min(
            engine.batcher.executor.max_context - len(prompt_ids),
            engine.cache.num_blocks * engine.cache.block_size - len(prompt_ids) + 1,
        )
        if 0 < room < defaults.max_new_tokens:
            defaults = defaults.model_copy(update={"max_new_tokens": room})
        return worker.submit(prompt_ids, body.sampling(defaults), body.priority)

    async def respond(
        request: Request,
        job: Job,
        stream: bool,
        events: Callable[[Job], AsyncIterator[dict | str]],
        answer: Callable[[Job, str], dict],
    ) -> Response:
        headers = {"x-request-id": job.id}
        if stream:
            return EventStream(
                events(job),
                on_close=lambda: worker.release(job),
                send_timeout_s=config.server.send_timeout_s,
                headers=headers,
            )
        pieces, ended = [], False
        try:
            async with watch_disconnect(request.receive) as unless_gone:
                while not ended:
                    text, ended = await unless_gone(job.read())
                    pieces.append(text)
        finally:
            if not ended:
                worker.release(job)
        if job.error is not None:
            status, error = _describe_failure(job.error)
            return JSONResponse({"error": error}, status, headers)
        return JSONResponse(answer(job, "".join(pieces)), headers=headers)

    # --- Text generation ---

    @app.post("/v1/generate")
    async def generate(body: GenerateRequest, request: Request) -> Response:
        """Generate text for one prompt."""
        engine = worker.ready_engine()
        function = engine.encode if body.chat_template else engine.tokenizer.encode
        job = submit(await encode(request, function, body.prompt), body)

        async def events(job: Job):
            ended = False
            while not ended:
                text, ended = await job.read()
                if text:
                    yield {"id": job.id, "text": text}
            if job.error is not None:
                yield {"error": _describe_failure(job.error)[1]}
            else:
                yield {"id": job.id, "model": model_name, "text": "", **_summary(job)}
            yield "[DONE]"

        def answer(job: Job, text: str) -> dict:
            return {"id": job.id, "model": model_name, "text": text, **_summary(job)}

        return await respond(request, job, body.stream, events, answer)

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, request: Request) -> Response:
        """Generate the next message of a chat. Compatible with OpenAI clients."""
        engine = worker.ready_engine()
        if body.model != model_name:
            message = f"the model {body.model!r} does not exist. This server runs {model_name!r}"
            raise HTTPException(404, message)
        messages = [message.as_template_input() for message in body.messages]
        job = submit(await encode(request, engine.tokenizer.encode_chat, messages), body)
        created = int(time.time())

        def envelope(kind: str, choices: list[dict], **more) -> dict:
            return {
                "id": job.id,
                "object": kind,
                "created": created,
                "model": model_name,
                "choices": choices,
                **more,
            }

        def chunk(delta: dict, finish_reason: str | None = None) -> dict:
            choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}
            return envelope("chat.completion.chunk", [choice])

        async def events(job: Job):
            yield chunk({"role": "assistant", "content": ""})
            ended = False
            while not ended:
                text, ended = await job.read()
                if text:
                    yield chunk({"content": text})
            if job.error is not None:
                yield {"error": _describe_failure(job.error)[1]}
            else:
                yield chunk({}, job.status)
                if body.stream_options and body.stream_options.include_usage:
                    yield envelope("chat.completion.chunk", [], usage=_usage(job))
            yield "[DONE]"

        def answer(job: Job, text: str) -> dict:
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": None,
                "finish_reason": job.status,
            }
            return envelope("chat.completion", [choice], usage=_usage(job))

        return await respond(request, job, bool(body.stream), events, answer)

    @app.post("/v1/tokenize")
    async def tokenize(body: TokenizeRequest, request: Request) -> dict:
        """Show the tokens a text is split into."""
        engine = worker.ready_engine()
        function = engine.encode if body.chat_template else engine.tokenizer.encode
        token_ids = await encode(request, function, body.text)
        return {"token_ids": token_ids, "count": len(token_ids)}

    # --- Requests ---

    def find(request_id: str) -> Job:
        job = worker.find(request_id)
        if job is None:
            raise HTTPException(404, f"no request {request_id!r} is known")
        return job

    @app.get("/v1/requests/{request_id}")
    async def show_request(request_id: str) -> dict:
        """Report the progress of a request, or how it ended. Recent requests are remembered."""
        job = find(request_id)
        return {"id": job.id, "status": job.status, "usage": _usage(job)}

    @app.delete("/v1/requests/{request_id}", status_code=202)
    async def cancel_request(request_id: str) -> dict:
        """End a request early. Its own client receives the text produced so far."""
        job = find(request_id)
        worker.cancel(job)
        return {"id": job.id, "status": job.status}

    # --- The server itself ---

    @app.get("/v1/models")
    async def models() -> dict:
        model = {"id": model_name, "object": "model", "created": int(started_at)}
        return {"object": "list", "data": [{**model, "owned_by": "kvern"}]}

    @app.get("/health")
    async def health() -> Response:
        """Say whether the process works. An orchestrator should restart it if not."""
        if worker.step_seconds() > config.server.stall_timeout_s:
            return JSONResponse({"status": "stalled"}, 503)
        return JSONResponse({"status": worker.state}, 200 if worker.is_alive else 503)

    @app.get("/ready")
    async def ready() -> Response:
        """Say whether requests are accepted. Load balancers should wait for it."""
        return JSONResponse({"status": worker.state}, 200 if worker.state == "ready" else 503)

    gpu = GPUUtilization()

    async def utilization() -> int | None:
        if worker.state != "ready":
            return None
        return await gpu.read(worker.engine.model.device)

    @app.get("/stats")
    async def stats() -> dict:
        """Show what the server is doing right now."""
        return {
            "model": model_name,
            "uptime_s": time.time() - started_at,
            "gpu_utilization_percent": await utilization(),
            **worker.stats(),
        }

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(worker.metrics.render(await utilization()), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def page() -> HTMLResponse:
        # The page may run its own code and talk to this server, and nothing else.
        policy = "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
        policy += "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        headers = {"content-security-policy": policy}
        return HTMLResponse(PAGE.read_text(encoding="utf-8"), headers=headers)

    return app


def _usage(job: Job) -> dict:
    view = job.view()
    return {
        "prompt_tokens": view.prompt_tokens,
        "completion_tokens": view.completion_tokens,
        "total_tokens": view.prompt_tokens + view.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": view.cached_prompt_tokens},
    }


def _summary(job: Job) -> dict:
    view, timing = job.view(), {}
    for name in ("queue", "ttft", "tpot", "generation"):
        seconds = getattr(view, f"{name}_s")
        timing[f"{name}_ms"] = None if seconds is None else round(1000 * seconds, 2)
    return {"finish_reason": view.status, "usage": _usage(job), "timing": timing}


def _describe_failure(error: Exception) -> tuple[int, dict]:
    """Tell the client what kind of failure it was. Details stay in the server's log."""
    if isinstance(error, NotReadyError):
        return 503, {"message": str(error), "type": "server_error", "code": 503}
    if isinstance(error, QueueTimeoutError):
        return 503, {"message": str(error), "type": "overloaded_error", "code": 503}
    if isinstance(error, RequestTimeoutError):
        return 504, {"message": str(error), "type": "timeout_error", "code": 504}
    return 500, {"message": "generation failed", "type": "server_error", "code": 500}


def _add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(InvalidRequestError)
    async def invalid(request: Request, error: InvalidRequestError):
        return error_response(400, str(error), "invalid_request_error")

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValidationError)
    async def malformed(request: Request, error: RequestValidationError | ValidationError):
        # Name the fields, but do not repeat their content.
        problems = []
        for item in error.errors():
            where = ".".join(str(part) for part in item["loc"] if part != "body")
            message = item["msg"].removeprefix("Value error, ")
            problems.append(f"{where}: {message}" if where else message)
        return error_response(400, "; ".join(problems), "invalid_request_error")

    @app.exception_handler(QueueFullError)
    async def overloaded(request: Request, error: QueueFullError):
        return error_response(429, str(error), "overloaded_error", retry_after="1")

    @app.exception_handler(NotReadyError)
    async def unavailable(request: Request, error: NotReadyError):
        return error_response(503, str(error), "server_error", retry_after="5")

    @app.exception_handler(ClientDisconnect)
    async def client_left(request: Request, error: ClientDisconnect):
        return Response(status_code=499)  # Nobody will see it. The number is for the logs.

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException):
        kind = "server_error" if error.status_code >= 500 else "invalid_request_error"
        response = error_response(error.status_code, str(error.detail), kind)
        response.headers.update(error.headers or {})
        return response

    @app.exception_handler(Exception)
    async def unexpected(request: Request, error: Exception):
        return error_response(500, "internal error", "server_error")
