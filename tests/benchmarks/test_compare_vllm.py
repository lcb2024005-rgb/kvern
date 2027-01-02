"""The comparison of servers, with made-up servers: same work for all, and no help from a cache."""

import asyncio
import json
from importlib import import_module
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    return import_module("compare_vllm")


def fake_server(seen, cached=0, extra_prompt_tokens=0, status=200):
    """Answers every request with two pieces of text, and remembers what it was asked."""

    async def handle(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "model"}]})
        body = json.loads(request.content)
        seen.append((body["messages"][0]["content"], body["max_tokens"]))
        await asyncio.sleep(0.001)
        usage = {
            "prompt_tokens": len(body["messages"][1]["content"]) + extra_prompt_tokens,
            "completion_tokens": body["max_tokens"],
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        chunks = [{"choices": [{"delta": {"content": text}}]} for text in ("a", "b")]
        chunks[-1]["choices"][0]["finish_reason"] = "length"
        chunks.append({"choices": [], "usage": usage})
        text = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(status, text=text)

    return httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://test")


def test_all_servers_get_the_same_requests_and_none_twice(bench):
    seen = {"ours": [], "theirs": []}
    servers = {name: fake_server(seen[name]) for name in seen}
    report = asyncio.run(bench.compare(servers, [1, 3], per_client=2, repeats=5))
    assert sorted(seen["ours"]) == sorted(seen["theirs"])
    beginnings = [system for system, _ in seen["ours"]]
    assert len(set(beginnings)) == len(beginnings)  # The warm-up is part of these.
    assert [(r["server"], r["clients"]) for r in report["rows"]] == [
        ("ours", 1),
        ("theirs", 1),
        ("ours", 3),
        ("theirs", 3),
    ]
    for row in report["rows"]:
        assert row["ttft_ms"]["requests"] == row["clients"] * 2 * 5
        assert len(row["tokens_per_s"]["ci95"]) == 2 and row["early_stops"] == 0
        assert not any("texts" in run for run in row["rounds"])
    assert [pair["identical_texts"] for pair in report["pairs"]] == [1, 1]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"cached": 16}, "prefix cache"),
        ({"extra_prompt_tokens": 1}, "different numbers of prompt tokens"),
        ({"status": 429}, "failed: 429"),
    ],
)
def test_an_unfair_or_failed_run_is_not_reported(bench, options, message):
    servers = {"ours": fake_server([]), "theirs": fake_server([], **options)}
    with pytest.raises(ValueError, match=message):
        asyncio.run(bench.compare(servers, [1], per_client=1, repeats=1))


def test_wrong_servers_are_refused(bench, capsys):
    for wrong in (["--server", "vllm"], ["--server", "a=1", "--server", "a=2"], []):
        with pytest.raises(SystemExit):
            bench.main(wrong)
