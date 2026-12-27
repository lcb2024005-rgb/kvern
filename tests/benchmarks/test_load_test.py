"""The load client, without a server: wrong arguments, and how it reads a stream."""

import asyncio
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import httpx
import pytest

script = Path(__file__).parents[2] / "benchmarks" / "load_test.py"
spec = spec_from_file_location("load_test", script)
bench = module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize(
    "arguments, part",
    [
        *[(["--rates", rate], "--rates") for rate in ("0", "-1", "nan", "inf", "-inf", "x")],
        (["--rates", "1", "-0.5"], "--rates"),
        *[(["--seconds", s], "--seconds") for s in ("0", "-30", "nan", "inf")],
        *[(["--max-tokens", n], "--max-tokens") for n in ("0", "-5", "2.5", "nan")],
        (["--rates", "1e308"], "too many requests"),
        (["--seconds", "1e300"], "too many requests"),
    ],
)
def test_wrong_arguments_are_refused_before_anything_is_sent(monkeypatch, capsys, arguments, part):
    def fail(*args, **kwargs):
        raise AssertionError("tried to connect or to schedule requests")

    monkeypatch.setattr(bench.httpx, "AsyncClient", fail)
    monkeypatch.setattr(bench, "run_rate", fail)
    with pytest.raises(SystemExit) as stopped:
        bench.main(arguments)
    assert stopped.value.code == 2
    *_, message = capsys.readouterr().err.splitlines()  # The lines before it name every option.
    assert part in message


def reply(texts, tokens):
    """Let `ask` read a stream with one event for each of these texts."""
    deltas = [{"role": "assistant", "content": ""}, *({"content": text} for text in texts), {}]
    chunks = [{"choices": [{"delta": delta}]} for delta in deltas]
    chunks.append({"choices": [], "usage": {"completion_tokens": tokens}})
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))

    async def ask():
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await bench.ask(client, "model", "question", 8)

    return asyncio.run(ask())


@pytest.mark.parametrize("texts, tokens", [(["all at once"], 8), (["a"], 1), ([], 3)])
def test_time_per_token_is_unknown_unless_text_arrived_twice(texts, tokens):
    result = reply(texts, tokens)
    assert (result["status"], result["tokens"]) == (200, tokens)
    assert result["tpot_s"] is None
    assert (result["ttft_s"] is None) == (not texts)


def test_time_per_token_is_measured_between_the_first_and_last_text():
    result = reply(["a", "b", "c"], 3)
    assert 0 < result["tpot_s"] < result["e2e_s"]


def test_unknown_times_are_left_out_of_the_percentiles(monkeypatch):
    times = iter([None, 0.2, None, 0.4])

    async def ask(*args):
        tpot = next(times, None)
        return {"status": 200, "tokens": 1, "ttft_s": 0.1, "tpot_s": tpot, "e2e_s": 0.1}

    monkeypatch.setattr(bench, "ask", ask)
    row = asyncio.run(bench.run_rate(None, "model", 200, 0.1, 8))
    assert row["sent"] == row["completed"] > 4
    assert row["tpot_s"] == {"count": 2, "p50": 0.2, "p95": 0.4, "p99": 0.4}
    assert row["ttft_s"]["count"] == row["sent"]
