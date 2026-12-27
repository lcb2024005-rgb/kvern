import asyncio
import gc
import json
import threading
import weakref

import httpx
import pytest
from helpers import wait_for

from kvern.api.app import create_app
from kvern.config import EngineConfig

MODEL = EngineConfig().model.name
HELLO = {"prompt": "hello", "chat_template": False}


def chat(content="hello", **more):
    return {"model": MODEL, "messages": [{"role": "user", "content": content}], **more}


def events(response):
    """Decode a finished event stream. Every one must end with [DONE]."""
    data = [line[6:] for line in response.text.split("\n\n") if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    return [json.loads(item) for item in data[:-1]]


def error(response):
    body = response.json()["error"]
    assert body["code"] == response.status_code
    return response.status_code, body["message"]


def is_idle(client):
    engine = client.worker.engine
    return not engine.batcher.has_work and engine.cache.available_blocks == engine.cache.num_blocks


@pytest.fixture
def client(serve):
    with serve() as client:
        yield client


# --- Answers ---


def test_generate_gives_the_same_text_streamed_or_not(client):
    whole = client.post("/v1/generate", json=HELLO).json()
    assert whole["finish_reason"] == "length"
    assert whole["usage"]["prompt_tokens"] == 5
    assert whole["usage"]["completion_tokens"] == 8
    assert whole["timing"]["ttft_ms"] > 0
    response = client.post("/v1/generate", json={**HELLO, "stream": True})
    assert response.headers["content-type"].startswith("text/event-stream")
    parts = events(response)
    assert "".join(part["text"] for part in parts) == whole["text"]
    assert parts[-1]["finish_reason"] == "length"
    assert {part["id"] for part in parts} == {response.headers["x-request-id"]}


def test_chat_has_the_shape_openai_clients_expect(client):
    whole = client.post("/v1/chat/completions", json=chat(max_tokens=5)).json()
    assert whole["object"] == "chat.completion"
    [choice] = whole["choices"]
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "length"
    assert whole["usage"]["completion_tokens"] == 5

    body = chat(max_tokens=5, stream=True, stream_options={"include_usage": True})
    first, *middle, last, usage = events(client.post("/v1/chat/completions", json=body))
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(chunk["choices"][0]["delta"]["content"] for chunk in middle)
    assert text == choice["message"]["content"]
    assert last["choices"][0]["finish_reason"] == "length"
    assert (usage["choices"], usage["usage"]["completion_tokens"]) == ([], 5)


def test_chat_accepts_content_given_in_parts(client):
    parts = [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]
    a = client.post("/v1/chat/completions", json=chat(parts)).json()
    b = client.post("/v1/chat/completions", json=chat("hello")).json()
    assert a["choices"] == b["choices"]


def test_the_default_limit_shrinks_to_fit_but_a_given_one_is_checked(client):
    # The tiny model reads 128 tokens at most.
    long = {"prompt": "x" * 125, "chat_template": False}
    assert client.post("/v1/generate", json=long).json()["usage"]["completion_tokens"] == 3
    status, message = error(client.post("/v1/generate", json={**long, "max_new_tokens": 8}))
    assert (status, "128" in message) == (400, True)


def test_simultaneous_requests_give_the_same_answers_as_single_ones(client):
    bodies = [{**HELLO, "prompt": f"prompt {n}", "stream": n % 2 == 0} for n in range(12)]
    alone = [client.post("/v1/generate", json={**b, "stream": False}).json() for b in bodies]

    async def together():
        async with httpx.AsyncClient(base_url=client.base_url, trust_env=False) as many:
            return await asyncio.gather(*(many.post("/v1/generate", json=b) for b in bodies))

    for body, expected, response in zip(bodies, alone, asyncio.run(together()), strict=True):
        if body["stream"]:
            text = "".join(part["text"] for part in events(response))
        else:
            text = response.json()["text"]
        assert text == expected["text"]
    assert is_idle(client)


def test_tokenize(client):
    reply = client.post("/v1/tokenize", json={"text": "hé"}).json()
    assert (reply["count"], len(reply["token_ids"])) == (3, 3)


def test_models_and_page(client):
    assert [m["id"] for m in client.get("/v1/models").json()["data"]] == [MODEL]
    page = client.get("/")
    assert "Kvern" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]


# --- Bad requests ---


@pytest.mark.parametrize(
    "path, body, status, part",
    [
        ("/v1/generate", {}, 400, "prompt"),
        ("/v1/generate", {"prompt": ""}, 400, "prompt"),
        ("/v1/generate", {**HELLO, "typo": 1}, 400, "typo"),
        ("/v1/generate", {**HELLO, "temperature": -1}, 400, "temperature"),
        ("/v1/generate", {**HELLO, "max_new_tokens": 0}, 400, "max_new_tokens"),
        ("/v1/generate", {**HELLO, "max_new_tokens": 10**9}, 400, "context length"),
        ("/v1/generate", {**HELLO, "stop": [""]}, 400, "stop"),
        ("/v1/generate", {**HELLO, "prompt": "\ud800"}, 400, "unicode"),
        ("/v1/chat/completions", chat(n=2), 400, "n is not supported"),
        ("/v1/chat/completions", chat(tools=[{}]), 400, "tools is not supported"),
        ("/v1/chat/completions", {"model": MODEL, "messages": []}, 400, "messages"),
        ("/v1/chat/completions", {**chat(), "model": "gpt-9"}, 404, "gpt-9"),
        ("/v1/nothing", {}, 404, "Not Found"),
    ],
)
def test_bad_requests_say_what_is_wrong(client, path, body, status, part):
    # `json=` would refuse to send half a surrogate pair, which any client could do.
    response = client.post(
        path, content=json.dumps(body), headers={"content-type": "application/json"}
    )
    actual, message = error(response)
    assert (actual, part in message) == (status, True), message
    assert is_idle(client)


def test_broken_json_is_a_client_error(client):
    response = client.post(
        "/v1/generate", content="{", headers={"content-type": "application/json"}
    )
    assert error(response)[0] == 400


def test_too_large_bodies_are_refused(serve):
    with serve(server={"max_body_bytes": 1000}) as client:
        assert error(client.post("/v1/generate", json={"prompt": "x" * 1000}))[0] == 413
        assert client.post("/v1/generate", json=HELLO).status_code == 200


def test_an_api_key_protects_everything_but_the_health_checks(serve):
    with serve(api_key="s3cret") as client:
        for path in ("/", "/health", "/ready"):
            assert client.get(path).status_code == 200
        for path in ("/stats", "/v1/models", "/openapi.json", "/v1/requests/x"):
            assert client.get(path).status_code == 401
        for value in ("Bearer wrong", "s3cret", "Bearer é".encode()):
            response = client.post("/v1/generate", json=HELLO, headers={"authorization": value})
            assert error(response)[0] == 401
        good = {"authorization": "Bearer s3cret"}
        assert client.post("/v1/generate", json=HELLO, headers=good).status_code == 200


# --- Leaving, cancelling and overload ---


@pytest.mark.parametrize("path, body", [("/v1/generate", HELLO), ("/v1/chat/completions", chat())])
def test_a_client_that_leaves_a_stream_frees_its_slot(serve, path, body):
    with serve(step_s=0.02) as client:
        body = {**body, "max_tokens" if "messages" in body else "max_new_tokens": 90}
        with client.stream("POST", path, json={**body, "stream": True}) as response:
            response_text = response.iter_text()  # Dropping it would close the connection.
            next(response_text)
            job = client.worker.find(response.headers["x-request-id"])
        wait_for(lambda: job.status == "cancelled", 2)
        wait_for(lambda: is_idle(client), 2)
        assert job.view().completion_tokens < 90


def test_a_client_that_leaves_without_streaming_frees_its_slot(serve):
    with serve(step_s=0.02) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post("/v1/generate", json={**HELLO, "max_new_tokens": 100}, timeout=0.2)
        wait_for(lambda: is_idle(client), 1)


def test_a_client_that_leaves_the_queue_frees_its_place(serve):
    with serve(step_s=0.02, max_active_requests=1, max_waiting_requests=1) as client:
        long = {**HELLO, "max_new_tokens": 100, "stream": True}
        with client.stream("POST", "/v1/generate", json=long) as first:
            first_text = first.iter_text()  # Dropping it would close the connection.
            next(first_text)
            with client.stream("POST", "/v1/generate", json=long) as second:
                waiting = client.worker.find(second.headers["x-request-id"])
                assert waiting.status == "waiting"
            wait_for(lambda: waiting.status == "cancelled", 1)
            shown = client.get(f"/v1/requests/{waiting.id}").json()
            assert shown["usage"]["completion_tokens"] == 0
            running = client.worker.find(first.headers["x-request-id"])
            assert running.status == "running"


def test_requests_can_be_looked_up_and_cancelled(serve):
    with serve(step_s=0.02) as client:
        body = {**HELLO, "max_new_tokens": 100, "stream": True}
        with client.stream("POST", "/v1/generate", json=body) as response:
            parts = response.iter_text()
            text = next(parts)
            path = "/v1/requests/" + response.headers["x-request-id"]
            assert client.get(path).json()["status"] == "running"
            assert client.delete(path).status_code == 202
            text += "".join(parts)
        assert '"finish_reason": "cancelled"' in text
        shown = client.get(path).json()
        assert shown["status"] == "cancelled"
        assert 0 < shown["usage"]["completion_tokens"] < 100
        assert client.delete(path).json()["status"] == "cancelled"
        for method in ("GET", "DELETE"):
            assert client.request(method, "/v1/requests/req_unknown").status_code == 404


def test_running_requests_are_never_forgotten(serve, monkeypatch):
    monkeypatch.setattr("kvern.api.worker.REMEMBERED_JOBS", 2)
    with serve(step_s=0.01) as client:
        body = {**HELLO, "max_new_tokens": 110, "stream": True}
        with client.stream("POST", "/v1/generate", json=body) as response:
            response_text = response.iter_text()  # Dropping it would close the connection.
            next(response_text)
            live = "/v1/requests/" + response.headers["x-request-id"]
            short = {**HELLO, "max_new_tokens": 1}
            ids = [client.post("/v1/generate", json=short).json()["id"] for _ in range(4)]
            found = [client.get(f"/v1/requests/{i}").status_code for i in ids]
            assert found == [404, 404, 200, 200]
            assert client.get(live).json()["status"] == "running"
            assert client.delete(live).status_code == 202
            assert '"cancelled"' in "".join(response_text)
        # Now it is history too, and the most recent part of it.
        assert client.get(live).json()["status"] == "cancelled"
        assert client.get(f"/v1/requests/{ids[2]}").status_code == 404


def test_history_keeps_numbers_but_not_prompts_tokens_or_text(serve, monkeypatch):
    with serve(step_s=0.01) as client:
        engine, kept = client.worker.engine, []
        start = engine.start

        def remember(*args):
            generation = start(*args)
            kept.extend([weakref.ref(generation), weakref.ref(generation.request)])
            return generation

        monkeypatch.setattr(engine, "start", remember)
        done = client.post("/v1/generate", json=HELLO).json()
        streamed = client.post("/v1/generate", json={**HELLO, "stream": True})
        long = {**HELLO, "max_new_tokens": 100, "stream": True}
        with client.stream("POST", "/v1/generate", json=long) as response:
            response_text = response.iter_text()  # Dropping it would close the connection.
            next(response_text)
            gone = response.headers["x-request-id"]
        wait_for(lambda: client.worker.find(gone).status == "cancelled")
        engine.batcher.executor.fail = RuntimeError("broken")
        failed = client.post("/v1/generate", json=HELLO).headers["x-request-id"]
        wait_for(lambda: is_idle(client))
        gc.collect()
        assert len(kept) == 8
        assert [ref() for ref in kept] == [None] * 8

        ids = [done["id"], streamed.headers["x-request-id"], gone, failed]
        shown = [client.get(f"/v1/requests/{i}").json() for i in ids]
        assert [s["status"] for s in shown] == ["length", "length", "cancelled", "error"]
        assert shown[0]["usage"] == done["usage"]
        assert all(s["usage"]["prompt_tokens"] == 5 for s in shown)
        for job in map(client.worker.find, ids):
            assert (job.prompt_ids, job._unread) == ([], "")
            assert job.error is None or job.error.__traceback__ is None
        # Cancelling a finished request still changes nothing.
        assert client.delete(f"/v1/requests/{ids[0]}").json()["status"] == "length"


def test_text_waits_for_its_reader_even_if_somebody_cancels_the_finished_request(serve):
    with serve() as client:
        expected = client.post("/v1/generate", json=HELLO).json()["text"]
        worker = client.worker
        prompt_ids = worker.engine.encode("hello", chat=False)

        async def read_late(meanwhile):
            job = worker.submit(prompt_ids, worker.engine.config.generation)
            while job.status != "length":
                await asyncio.sleep(0.01)
            meanwhile(job)
            return await asyncio.wait_for(job.read(), 5)

        assert asyncio.run(read_late(lambda job: None)) == (expected, True)
        delete = asyncio.run(read_late(lambda job: client.delete(f"/v1/requests/{job.id}")))
        assert delete == (expected, True)
        assert asyncio.run(read_late(worker.release)) == ("", True)


def test_overload_is_refused_at_once_and_ends_with_the_load(serve):
    with serve(step_s=0.03, max_active_requests=1, max_waiting_requests=2) as client:

        async def burst():
            async with httpx.AsyncClient(base_url=client.base_url, trust_env=False) as many:
                sent = [many.post("/v1/generate", json=HELLO, timeout=20) for _ in range(10)]
                return await asyncio.gather(*sent)

        responses = asyncio.run(burst())
        refused = [r for r in responses if r.status_code == 429]
        answered = [r for r in responses if r.status_code == 200]
        assert len(refused) + len(answered) == 10
        assert refused and len(answered) >= 2
        assert all(r.headers["retry-after"] == "1" for r in refused)
        assert len({r.json()["text"] for r in answered}) == 1
        assert client.post("/v1/generate", json=HELLO).status_code == 200


def test_a_reader_that_stops_reading_does_not_slow_the_others(serve):
    with serve(step_s=0.005) as client:
        body = {**HELLO, "max_new_tokens": 100, "stream": True}
        with client.stream("POST", "/v1/generate", json=body) as ignored:
            # Never read from `ignored`. The engine must finish it regardless.
            assert client.post("/v1/generate", json=HELLO).status_code == 200
            job = client.worker.find(ignored.headers["x-request-id"])
            wait_for(lambda: job.status == "length", 5)


# --- Failures and life cycle ---


def test_a_model_failure_is_reported_and_the_server_carries_on(serve):
    with serve() as client:
        executor = client.worker.engine.batcher.executor
        executor.fail = RuntimeError("secret detail")
        status, message = error(client.post("/v1/generate", json=HELLO))
        assert (status, message) == (500, "generation failed")
        [part] = events(client.post("/v1/generate", json={**HELLO, "stream": True}))
        assert part["error"]["message"] == "generation failed"
        executor.fail = None
        assert client.post("/v1/generate", json=HELLO).status_code == 200


def test_a_bug_in_the_loop_ends_the_requests_but_not_the_server(serve, monkeypatch):
    with serve() as client:
        batcher = client.worker.engine.batcher
        step = batcher.step
        monkeypatch.setattr(batcher, "step", lambda: 1 / 0)
        assert error(client.post("/v1/generate", json=HELLO))[0] == 500
        monkeypatch.setattr(batcher, "step", step)
        assert client.post("/v1/generate", json=HELLO).status_code == 200
        assert is_idle(client)


def test_not_ready_while_the_model_loads(serve):
    may_load = threading.Event()

    def load():
        may_load.wait(10)
        raise OSError("no such model")

    with serve(load=load) as client:
        assert client.get("/health").json() == {"status": "loading"}
        assert client.get("/ready").status_code == 503
        assert client.get("/stats").json()["state"] == "loading"
        response = client.post("/v1/generate", json=HELLO)
        assert (error(response)[0], response.headers["retry-after"]) == (503, "5")
        may_load.set()
        wait_for(lambda: client.worker.state == "failed")
        wait_for(lambda: client.get("/health").status_code == 503)


def test_stopping_the_server_ends_running_requests(serve):
    with serve(step_s=0.05) as client:
        body = {**HELLO, "max_new_tokens": 100}
        replies = []
        thread = threading.Thread(
            target=lambda: replies.append(httpx.post(f"{client.base_url}/v1/generate", json=body))
        )
        thread.start()
        wait_for(lambda: client.worker.stats()["running_requests"] == 1)
        client.worker.stop()
        thread.join(10)
        assert error(replies[0]) == (503, "the server is shutting down")
        assert client.worker.state == "stopped"
        assert is_idle(client)


def test_stats_show_the_work_in_progress(serve):
    with serve(step_s=0.02) as client:
        body = {**HELLO, "max_new_tokens": 60, "stream": True}
        with client.stream("POST", "/v1/generate", json=body) as response:
            response_text = response.iter_text()  # Dropping it would close the connection.
            next(response_text)
            stats = client.get("/stats").json()
        assert (stats["running_requests"], stats["waiting_requests"]) == (1, 0)
        assert stats["kv_cache"]["used_blocks"] == 16  # 5 + 60 - 1 tokens, 4 to a block.


def test_the_api_description_can_be_built():
    paths = create_app(EngineConfig(), load=lambda: None).openapi()["paths"]
    assert {
        "/v1/generate",
        "/v1/chat/completions",
        "/v1/tokenize",
        "/v1/requests/{request_id}",
    } <= set(paths)
