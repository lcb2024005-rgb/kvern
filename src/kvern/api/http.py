"""Pieces of HTTP that need care: event streams, disconnects, body limits and access keys."""

import asyncio
import json
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

KEEP_ALIVE_S = 15


def error_response(status: int, message: str, kind: str, **headers: str) -> JSONResponse:
    """An error in the shape that OpenAI clients understand."""
    body = {"error": {"message": message, "type": kind, "code": status}}
    return JSONResponse(body, status, {k.replace("_", "-"): v for k, v in headers.items()})


@asynccontextmanager
async def watch_disconnect(receive: Receive):
    """Provide a function that awaits something, but gives up when the client leaves.

    It raises `ClientDisconnect` in that case. The request body must have been read already.
    """

    async def wait_until_gone() -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    gone = asyncio.ensure_future(wait_until_gone())

    async def unless_gone(awaitable: Awaitable, timeout: float | None = None):
        task = asyncio.ensure_future(awaitable)
        try:
            await asyncio.wait({task, gone}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                return task.result()
            if gone.done():
                raise ClientDisconnect
            raise TimeoutError
        finally:
            task.cancel()

    try:
        yield unless_gone
    finally:
        gone.cancel()


class EventStream(Response):
    """Server-sent events.

    Starlette's own streaming response may notice that a client has left only when it next
    sends something. A request that is still waiting in the queue would then hold its place for
    nobody. This one watches the connection the whole time.
    """

    media_type = "text/event-stream"

    def __init__(
        self,
        events: AsyncIterator[dict | str],
        on_close: Callable[[], None],
        send_timeout_s: float,
        headers: dict[str, str],
    ):
        # Proxies such as nginx would otherwise collect the stream before passing it on.
        super().__init__(headers={"cache-control": "no-cache", "x-accel-buffering": "no"} | headers)
        del self.headers["content-length"]
        self._events = events
        self._on_close = on_close
        self._send_timeout_s = send_timeout_s

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def write(data: str, more: bool = True) -> None:
            # When the client reads too slowly, `send` waits. After a while, give up on it.
            message = {"type": "http.response.body", "body": data.encode(), "more_body": more}
            await unless_gone(send(message), self._send_timeout_s)

        start = {"status": self.status_code, "headers": self.raw_headers}
        following: asyncio.Future | None = None
        try:
            async with watch_disconnect(receive) as unless_gone:
                # Like every write below, this waits when the client does not read.
                await unless_gone(
                    send({"type": "http.response.start", **start}), self._send_timeout_s
                )
                while True:
                    following = following or asyncio.ensure_future(anext(self._events, None))
                    try:
                        event = await unless_gone(asyncio.shield(following), KEEP_ALIVE_S)
                    except TimeoutError:
                        # A comment, which clients skip. It stops proxies from closing a
                        # connection that is only waiting in the queue.
                        await write(": waiting\n\n")
                        continue
                    following = None
                    if event is None:
                        break
                    data = (
                        event if isinstance(event, str) else json.dumps(event, ensure_ascii=False)
                    )
                    await write(f"data: {data}\n\n")
                await write("", more=False)
        except (ClientDisconnect, TimeoutError, OSError):
            pass
        finally:
            if following is not None:
                following.cancel()
            self._on_close()


class BodyLimit:
    """Refuse request bodies above a size, before reading all of them into memory."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        size = 0

        async def limited_receive() -> Message:
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > self.max_bytes:
                raise HTTPException(413, f"the body is larger than {self.max_bytes} bytes")
            return message

        await self.app(scope, limited_receive, send)


class AccessKey:
    """Require `Authorization: Bearer <key>` for everything except the listed paths."""

    def __init__(self, app: ASGIApp, key: str, public: frozenset[str]):
        self.app = app
        self.expected = f"Bearer {key}".encode()
        self.public = public

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in self.public:
            given = dict(scope["headers"]).get(b"authorization", b"")
            # Comparing in constant time does not reveal how much of a guess was right.
            if not secrets.compare_digest(given, self.expected):
                response = error_response(
                    401,
                    "a valid API key is required",
                    "authentication_error",
                    www_authenticate="Bearer",
                )
                return await response(scope, receive, send)
        await self.app(scope, receive, send)
