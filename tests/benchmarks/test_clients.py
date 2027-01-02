"""Fixed-client benchmark tests with in-memory HTTP responses."""

import asyncio
import json
from importlib import import_module
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def bench(monkeypatch):
    async def forbidden(*args, **kwargs):
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    return import_module("benchmark_clients")


def answer(tokens=3):
    return {
        "finish_reason": "stop",
        "usage": {"completion_tokens": tokens},
        "timing": {"ttft_ms": 50, "tpot_ms": 20 if tokens > 1 else None},
        "text": "private answer",
    }


def run(bench, handler, clients=1, requests=1, timeout=3):
    async def measure():
        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        ) as client:
            return await bench.run_clients(client, clients, requests, 8, timeout)

    return asyncio.run(measure())


def test_clients_refill_while_an_earlier_request_is_still_running(bench):
    fourth = asyncio.Event()
    prompts = []
    active = peak = 0

    async def serve(request):
        nonlocal active, peak
        assert request.url.path == "/v1/generate"
        body = json.loads(request.content)
        assert body["max_new_tokens"] == 8 and body["temperature"] == 0
        prompts.append(body["prompt"])
        active += 1
        peak = max(peak, active)
        if len(prompts) == 1:
            await asyncio.wait_for(fourth.wait(), 1)
        elif len(prompts) == 4:
            fourth.set()
        await asyncio.sleep(0)
        active -= 1
        return httpx.Response(200, json=answer())

    row = run(bench, serve, clients=3, requests=8)
    assert peak == 3 and active == 0
    assert row["sent"] == row["completed"] == 8
    assert prompts == (bench.QUESTIONS * 2)[:8]


def test_only_completed_tokens_count_and_failures_take_wall_time(bench, monkeypatch):
    replies = iter(
        [
            httpx.Response(200, json=answer(1)),
            httpx.Response(200, json=answer(3)),
            httpx.Response(429),
            httpx.Response(503),
            httpx.Response(200, json={**answer(), "finish_reason": "cancelled"}),
            httpx.Response(200, text="not json"),
            httpx.ReadTimeout("private detail"),
            httpx.ConnectError("private detail"),
        ]
    )
    clock = 0
    monkeypatch.setattr(bench, "perf_counter", lambda: clock)

    def serve(request):
        nonlocal clock
        clock += 1
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    row = run(bench, serve, requests=8)
    assert row["statuses"] == {
        "200": 2,
        "429": 1,
        "503": 1,
        "cancelled": 1,
        "invalid_response": 1,
        "timeout": 1,
        "transport_error": 1,
    }
    assert (row["sent"], row["completed"], row["refused"], row["failed"]) == (8, 2, 1, 5)
    assert row["completion_tokens"] == 4 and row["elapsed_s"] == 8
    assert row["tokens_per_s"] == 0.5 and row["requests_per_s"] == 0.25
    assert row["ttft_s"]["p50"] == 0.05 and row["e2e_s"]["p95"] == 1
    assert row["tpot_s"] == {"count": 1, "p50": 0.02, "p95": 0.02, "p99": 0.02}
    assert "private" not in json.dumps(row)


@pytest.mark.parametrize(
    "change",
    [
        *[{"usage": {"completion_tokens": t}} for t in (0, -1, 9, True, 1.5, None)],
        *[{"timing": {"ttft_ms": t, "tpot_ms": 1}} for t in (-1, True, "2", float("nan"))],
        {"timing": {"ttft_ms": 1, "tpot_ms": float("inf")}},
        {"finish_reason": "running"},
        {"text": ""},
        {"usage": {}},
        {"timing": None},
        {"error": {"message": "private detail"}},
    ],
)
def test_malformed_replies_never_inflate_goodput(bench, change):
    data = json.dumps({**answer(), **change})
    row = run(bench, lambda r: httpx.Response(200, text=data))
    assert row["statuses"] == {"invalid_response": 1}
    assert row["tokens_per_s"] == 0 and row["e2e_s"]["p99"] is None


def test_deadline_cancels_a_stalled_client(bench):
    async def stalled(request):
        await asyncio.Event().wait()

    assert run(bench, stalled, timeout=0.01)["statuses"] == {"timeout": 1}


@pytest.mark.parametrize("elapsed", [0, -1, float("nan"), float("inf")])
def test_invalid_elapsed_time_cannot_produce_a_rate(bench, monkeypatch, elapsed):
    clock = iter([0, 0, 1, elapsed])
    monkeypatch.setattr(bench, "perf_counter", lambda: next(clock))
    with pytest.raises(ValueError, match="elapsed time"):
        run(bench, lambda request: httpx.Response(200, json=answer()))


@pytest.mark.parametrize(
    "options",
    [
        "--clients 0",
        "--clients 1 1",
        "--clients 2 --requests 1",
        "--clients 1025 --requests 1025",
        "--requests -1",
        "--requests 100001",
        "--max-tokens 1.5",
        "--timeout nan",
        "--timeout inf",
        "--timeout -1",
        "--url file:///test",
        "--url http://secret@test",
        "--url http://test?secret",
        "--url http://test:0",
        "--url http://test:65536",
    ],
)
def test_invalid_options_never_open_a_client(bench, monkeypatch, options):
    def fail(*a, **kw):
        raise AssertionError("client opened")

    monkeypatch.setattr(httpx, "AsyncClient", fail)
    with pytest.raises(SystemExit) as error:
        bench.main(options.split())
    assert error.value.code == 2


def test_cli_excludes_warmup_and_saves_only_measurements(bench, monkeypatch, tmp_path, capsys):
    client = httpx.AsyncClient
    sent = []

    def serve(request):
        sent.append(json.loads(request.content)["max_new_tokens"])
        return httpx.Response(200, json=answer())

    def mock(**kwargs):
        assert not kwargs["trust_env"] and kwargs["limits"].max_connections == 2
        return client(transport=httpx.MockTransport(serve), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock)
    path = tmp_path / "results" / "clients.json"
    bench.main(
        ["--clients", "1", "2", "--requests", "3", "--max-tokens", "256", "--output", str(path)]
    )
    output = path.read_text(encoding="utf-8")
    report = json.loads(output)
    assert sent == [4] + [256] * 6
    assert report["warmup_status"] == "200"
    assert [row["completion_tokens"] for row in report["rows"]] == [9, 9]
    combined = output + capsys.readouterr().out
    assert all(secret not in combined for secret in ["private answer", *bench.QUESTIONS])
