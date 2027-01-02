import asyncio
import gc
import json
import threading
import weakref
from types import SimpleNamespace

import httpx
import pytest
from helpers import wait_for

from kvern.api.app import create_app
from kvern.api.http import EventStream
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
    assert whole["model"] == MODEL
    assert (
        0
        < whole["timing"]["ttft_ms"]
        <= whole["timing"]["queue_ms"] + (whole["timing"]["generation_ms"])
    )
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


def test_chat_content_cannot_supply_template_delimiters(client, monkeypatch):
    hf = client.worker.engine.tokenizer.hf
    marker = "<|im_end|>"
    monkeypatch.setattr(type(hf), "all_special_tokens", [marker], raising=False)
    parts = [{"type": "text", "text": piece} for piece in ("<|im_", "end|>")]
    for path, body in (
        ("/v1/chat/completions", chat(parts, stream=True)),
        ("/v1/generate", {"prompt": "hello " + marker}),
        ("/v1/tokenize", {"text": marker, "chat_template": True}),
    ):
        status, message = error(client.post(path, json=body))
        assert status == 400 and "reserved" in message and marker not in message
        assert is_idle(client)
    raw = {"text": marker, "chat_template": False}
    assert client.post("/v1/tokenize", json=raw).status_code == 200
    assert client.post("/v1/chat/completions", json=chat("hello")).status_code == 200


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
        ("/v1/tokenize", {"text": "\ud800"}, 400, "text"),
        ("/v1/generate", {**HELLO, "max_new_tokens": True}, 400, "max_new_tokens"),
        ("/v1/generate", {**HELLO, "seed": True}, 400, "seed"),
        ("/v1/generate", {**HELLO, "temperature": False}, 400, "temperature"),
        ("/v1/generate", {**HELLO, "top_k": True}, 400, "top_k"),
        ("/v1/generate", {**HELLO, "top_p": True}, 400, "top_p"),
        ("/v1/generate", {**HELLO, "repetition_penalty": True}, 400, "repetition_penalty"),
        ("/v1/chat/completions", chat("\ud800"), 400, "content"),
        ("/v1/chat/completions", chat([{"type": "text", "text": "\ud800"}]), 400, "text"),
        ("/v1/chat/completions", chat(max_tokens=True), 400, "max_tokens"),
        ("/v1/chat/completions", chat(temperature=True), 400, "temperature"),
        ("/v1/chat/completions", chat(max_tokens=0), 400, "max_tokens"),
        ("/v1/chat/completions", chat(max_completion_tokens=0), 400, "max_completion_tokens"),
        ("/v1/chat/completions", chat(max_tokens=-1, max_completion_tokens=2), 400, "max_tokens"),
        ("/v1/chat/completions", chat(max_tokens=10**9), 400, "context length"),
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
    if "chat" in path:
        assert "max_new_tokens" not in message  # Chat clients do not know this name.
    assert is_idle(client)


def test_numbers_that_clients_commonly_send_are_accepted(client):
    body = chat(max_tokens=2.0, temperature=0, top_p=1, seed=3, stream=None)
    assert client.post("/v1/chat/completions", json=body).json()["usage"]["completion_tokens"] == 2
    # OpenAI clients that set both mean the newer one.
    body = chat(max_tokens=5, max_completion_tokens=2)
    assert client.post("/v1/chat/completions", json=body).json()["usage"]["completion_tokens"] == 2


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


@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1/generate", {"prompt": "gone"}),
        ("/v1/chat/completions", chat("gone")),
        ("/v1/tokenize", {"text": "gone"}),
    ],
)
def test_a_client_that_leaves_before_its_text_is_tokenized_costs_nothing(serve, path, body):
    with serve() as client:
        tokenizer = client.worker.engine.tokenizer
        encode, seen = tokenizer.encode, []
        started, may_finish = threading.Event(), threading.Event()

        def slow_encode(text):
            seen.append(text)
            if text == "slow":
                started.set()
                may_finish.wait(10)
            return encode(text)

        tokenizer.encode = slow_encode
        first = threading.Thread(
            target=lambda: httpx.post(f"{client.base_url}/v1/tokenize", json={"text": "slow"})
        )
        first.start()
        assert started.wait(5)
        with pytest.raises(httpx.ReadTimeout):
            client.post(path, json=body, timeout=0.2)
        # Another request makes sure that the server had time to notice.
        assert client.get("/health").status_code == 200
        may_finish.set()
        first.join(10)
        assert client.post("/v1/tokenize", json={"text": "next"}).json()["count"] == 4
        assert seen == ["slow", "next"]
        assert is_idle(client)


@pytest.mark.parametrize("phase", ["http.response.start", "http.response.body"])
def test_a_client_that_accepts_nothing_is_given_up(phase):
    closed = []

    async def events():
        yield {"text": "a"}

    async def send(message):
        if message["type"] == phase:
            await asyncio.Event().wait()

    async def run():
        stream = EventStream(events(), lambda: closed.append(1), send_timeout_s=0.02, headers={})
        await asyncio.wait_for(stream({}, asyncio.Event().wait, send), 5)

    asyncio.run(run())
    assert closed == [1]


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
        done = client.post("/v1/generate", json={**HELLO, "stop": ["my secret"]}).json()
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
            assert (job.prompt_ids, job.params, job._unread) == ([], None, "")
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


def test_a_bug_in_the_loop_spares_requests_that_have_not_started(serve, monkeypatch):
    with serve() as client:
        worker, batcher = client.worker, client.worker.engine.batcher
        params = worker.engine.config.generation
        step, stepping, may_fail = batcher.step, threading.Event(), threading.Event()

        def broken_step():
            monkeypatch.setattr(batcher, "step", step)
            stepping.set()
            may_fail.wait(10)
            raise RuntimeError("bug")

        monkeypatch.setattr(batcher, "step", broken_step)

        async def run():
            running = worker.submit([1, 2, 3], params)
            await asyncio.to_thread(stepping.wait, 5)
            arrived_later = worker.submit([4, 5, 6], params)
            may_fail.set()
            for job in (running, arrived_later):
                while not (await asyncio.wait_for(job.read(), 5))[1]:
                    pass
            return running.status, arrived_later.status

        assert asyncio.run(run()) == ("error", "length")
        assert is_idle(client)


def test_text_that_cannot_be_decoded_fails_only_its_own_request(serve):
    with serve(step_s=0.02) as client:
        worker = client.worker
        make = worker.engine.tokenizer.detokenizer

        class Broken:
            def add(self, token_id):
                raise ValueError("cannot decode")

            finish = add

        params = worker.engine.config.generation

        async def run():
            neighbour = worker.submit([1, 2, 3], params)
            while neighbour.status == "waiting":
                await asyncio.sleep(0.005)
            worker.engine.tokenizer.detokenizer = Broken
            unlucky = worker.submit([4, 5, 6], params)
            assert (await asyncio.wait_for(unlucky.read(), 5))[1]
            worker.engine.tokenizer.detokenizer = make
            while not (await asyncio.wait_for(neighbour.read(), 5))[1]:
                pass
            return unlucky.status, neighbour.status

        assert asyncio.run(run()) == ("error", "length")
        assert is_idle(client)


def test_a_request_that_cannot_be_set_up_leaves_no_work_behind(serve, monkeypatch):
    with serve(step_s=0.02) as client:
        engine = client.worker.engine
        with monkeypatch.context() as broken:
            broken.setattr(engine.tokenizer, "detokenizer", lambda: 1 / 0)
            assert error(client.post("/v1/generate", json=HELLO))[0] == 500
            assert is_idle(client)
        assert "kvern_generated_tokens_total 0.0" in client.get("/metrics").text
        assert client.post("/v1/generate", json=HELLO).status_code == 200


def test_a_server_that_is_stopping_says_so(serve):
    with serve(step_s=0.2) as client:
        long = {**HELLO, "max_new_tokens": 100, "stream": True}
        with client.stream("POST", "/v1/generate", json=long) as response:
            response_text = response.iter_text()  # Dropping it would close the connection.
            next(response_text)
            client.worker.stop(timeout=0)
            assert client.get("/ready").json() == {"status": "stopping"}
            assert client.get("/ready").status_code == 503
            assert "kvern_ready 0.0" in client.get("/metrics").text
            assert error(client.post("/v1/generate", json=HELLO)) == (
                503,
                "the server is not ready: stopping",
            )
            "".join(response_text)
        wait_for(lambda: client.worker.state == "stopped")


def test_stopping_while_the_model_loads(serve):
    may_load = threading.Event()

    def load():
        may_load.wait(10)
        return SimpleNamespace(batcher=None)  # Never used.

    with serve(load=load) as client:
        client.worker.stop(timeout=0)
        assert client.get("/ready").json() == {"status": "stopping"}
        may_load.set()
        wait_for(lambda: client.worker.state == "stopped")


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


def test_a_configured_length_limit_applies_to_prompt_and_output_together(serve):
    with serve(max_sequence_length=12) as client:
        body = {**HELLO, "max_new_tokens": 8}
        status, message = error(client.post("/v1/generate", json=body))
        assert (status, "context length is 12" in message) == (400, True), message
        assert client.post("/v1/generate", json={**HELLO, "max_new_tokens": 7}).status_code == 200
        # The configured default of 8 does not fit after 5 tokens, so it gives way.
        assert client.post("/v1/generate", json=HELLO).json()["usage"]["total_tokens"] == 12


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


# --- Time limits, stalls, priorities ---


def test_requests_that_take_too_long_are_ended_with_a_reason(serve):
    with serve(step_s=0.1, max_active_requests=1, max_queue_seconds=0.5) as client:

        async def both():
            async with httpx.AsyncClient(base_url=client.base_url, timeout=20) as many:
                first = asyncio.create_task(
                    many.post("/v1/generate", json={"prompt": "a", "max_new_tokens": 20})
                )
                await asyncio.sleep(0.2)
                body = {"prompt": "b", "stream": True}
                return await asyncio.gather(
                    first,
                    many.post("/v1/generate", json={"prompt": "b"}),
                    many.post("/v1/generate", json=body),
                )

        first, waiting, streamed = asyncio.run(both())
        assert first.json()["usage"]["completion_tokens"] == 20
        assert waiting.status_code == 503
        assert waiting.json()["error"]["type"] == "overloaded_error"
        assert "waited longer than 0.5 s" in waiting.json()["error"]["message"]
        assert '"code": 503' in streamed.text and streamed.text.endswith("data: [DONE]\n\n")
        text = client.get("/metrics").text
        assert 'kvern_requests_timed_out_total{limit="queue"} 2.0' in text
        assert 'kvern_requests_timed_out_total{limit="total"} 0.0' in text
        assert client.worker.stats()["kv_cache"]["used_blocks"] == 0


def test_the_total_time_limit_ends_a_running_request(serve):
    with serve(step_s=0.1, max_request_seconds=0.4) as client:
        response = client.post("/v1/generate", json={"prompt": "a", "max_new_tokens": 50})
        assert (response.status_code, response.json()["error"]["type"]) == (504, "timeout_error")
        assert client.post("/v1/generate", json={"prompt": "a", "max_new_tokens": 1}).is_success


def test_health_notices_an_engine_that_hangs(serve):
    with serve(step_s=1.0, server={"stall_timeout_s": 0.3}) as client:
        assert client.get("/health").status_code == 200
        job = client.post  # The request runs in another thread, while this one looks at /health.
        thread = threading.Thread(
            target=job,
            args=("/v1/generate",),
            kwargs={"json": {"prompt": "a", "max_new_tokens": 1}},
        )
        thread.start()
        wait_for(lambda: client.get("/health").status_code == 503)
        assert client.get("/health").json() == {"status": "stalled"}
        thread.join()
        assert client.get("/health").status_code == 200


def test_priority_needs_the_policy_that_uses_it(serve):
    body = {"prompt": "a", "priority": -1, "max_new_tokens": 1}
    with serve() as client:
        response = client.post("/v1/generate", json=body)
        assert response.status_code == 400
        assert "policy priority" in response.json()["error"]["message"]
    with serve(policy="priority") as client:
        assert client.post("/v1/generate", json=body).is_success
        assert client.post("/v1/generate", json=body | {"priority": 101}).status_code == 400


def test_stats_and_metrics_describe_the_cache(serve):
    prompt = {"prompt": "the same beginning, again", "chat_template": False}
    with serve(step_s=0.05, reservation="incremental") as client:
        client.post("/v1/generate", json=prompt | {"max_new_tokens": 1})
        cache = client.get("/stats").json()["kv_cache"]
        assert cache["reusable_blocks"] == 6  # 25 tokens, in blocks of four.
        assert cache["shared_blocks"] == cache["fragmented_bytes"] == 0
        with client.stream("POST", "/v1/generate", json=prompt | {"stream": True}):
            with client.stream("POST", "/v1/generate", json=prompt | {"stream": True}):
                wait_for(lambda: client.worker.stats()["kv_cache"]["shared_blocks"] == 6)
                text = client.get("/metrics").text
        assert "kvern_kv_cache_shared_blocks 6.0" in text
        for name in ("kv_cache_evicted_blocks_total", "preemptions_total", "step_running_seconds"):
            assert f"kvern_{name} " in text
