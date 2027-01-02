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


def reply(texts, tokens, leave_out="", **options):
    """Let `ask` read a stream with one event for each of these texts."""
    deltas = [{"role": "assistant", "content": ""}, *({"content": text} for text in texts), {}]
    chunks = [{"choices": [{"delta": delta}]} for delta in deltas]
    if leave_out != "finish":
        chunks[-1]["choices"][0]["finish_reason"] = "stop"
    if leave_out != "usage":
        chunks.append({"choices": [], "usage": {"completion_tokens": tokens}})
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    body += "" if leave_out == "done" else "data: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))

    async def ask():
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await bench.ask(client, "model", "question", 8, **options)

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

    async def ask(*args, **options):
        tpot = next(times, None)
        return {"status": 200, "tokens": 1, "ttft_s": 0.1, "tpot_s": tpot, "e2e_s": 0.1}

    monkeypatch.setattr(bench, "ask", ask)
    row = asyncio.run(bench.run_rate(None, "model", 200, 0.1, 8))
    assert row["sent"] == row["completed"] > 4
    assert row["tpot_s"] == {"count": 2, "p50": 0.2, "p95": 0.4, "p99": 0.4}
    assert row["ttft_s"]["count"] == row["sent"]


@pytest.mark.parametrize("missing", ["done", "usage", "finish"])
def test_a_reply_that_breaks_off_is_not_a_success(missing):
    assert reply(["a", "b"], 2, leave_out=missing) == {"status": "incomplete"}


def test_a_client_can_hang_up():
    assert reply(["a", "b", "c"], 3, leave_after=2) == {"status": "cancelled"}


def test_time_counts_from_when_the_request_was_due():
    due = bench.time.perf_counter() - 5
    result = reply(["a", "b"], 2, due=due)
    assert result["ttft_s"] > 5 and result["e2e_s"] > 5
    assert result["tpot_s"] < 1


def test_every_kind_of_ending_is_counted_apart(monkeypatch):
    good = {"status": 200, "tokens": 10, "ttft_s": 0.1, "tpot_s": 0.1, "e2e_s": 1.0}
    slow = good | {"ttft_s": 9.0}
    endings = [good, slow, *({"status": s} for s in (429, 503, 504, "incomplete", "cancelled"))]
    sent = []

    async def ask(client, model, messages, limit, due, leave_after):
        sent.append(due)
        if len(sent) % 8 == 0:
            raise httpx.ReadError("gone")
        return endings[len(sent) % 8 - 1]

    monkeypatch.setattr(bench, "ask", ask)
    row = asyncio.run(bench.run_rate(None, "m", 400, 0.2, 8, objectives=(2, 0.3)))
    whole = len(sent) // 8
    assert row["sent"] == len(sent) == sum(row["statuses"].values())
    assert row["refused"] == row["statuses"]["429"] + row["statuses"]["503"]
    assert row["cancelled"] == row["statuses"]["cancelled"]
    assert row["failed"] == sum(row["statuses"][s] for s in ("504", "incomplete", "ReadError"))
    assert row["completed"] >= 2 * whole > 0
    assert abs(row["good_requests_per_s"] / row["requests_per_s"] - 0.5) < 0.2


def test_warm_up_requests_are_sent_but_not_counted(monkeypatch):
    sent = []

    async def ask(*args):
        sent.append(args)
        return {"status": 200, "tokens": 1, "ttft_s": 0.1, "tpot_s": None, "e2e_s": 0.1}

    monkeypatch.setattr(bench, "ask", ask)
    row = asyncio.run(bench.run_rate(None, "m", 200, 0.1, 8, warmup=0.1))
    assert 0 < row["sent"] < len(sent)


def test_workloads_share_a_beginning_or_do_not():
    rng = bench.random.Random(0)
    first = {
        name: {bench.make_messages(name, rng)[0]["content"] for _ in range(50)}
        for name in bench.WORKLOADS
    }
    assert first["shared"] == {bench.SYSTEM}
    assert len(first["unique"]) == len(first["long"]) == 50
    assert first["short"] <= set(bench.QUESTIONS)
    assert 0 < sum(len(text) > 1000 for text in first["mixed"]) < 25


def test_percentiles_from_few_samples_are_marked():
    values = {"count": 50, "p50": 1.0, "p95": 2.0, "p99": 3.0}
    assert bench.show(values) == "1.0 / 2.0 / ~3.0"
