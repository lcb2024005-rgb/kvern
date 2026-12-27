import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import pytest

# The benchmark is a standalone script, outside the installed package.
script = Path(__file__).parents[2] / "benchmarks" / "experiments" / "compare_servers.py"
spec = spec_from_file_location("compare_servers", script)
bench = module_from_spec(spec)
spec.loader.exec_module(bench)

STREAM = (
    b": keepalive\r\n\r\n"
    b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\r\n\r\n'
    b'event: message\ndata: {"choices":\ndata: [{"delta":{"content":"abc"}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"def"}}]}\n\n'
    b'data: {"choices":[],"usage":{"completion_tokens":4}}\n\n'
    b"data: [DONE]\n\n"
)


def test_ttft_skips_role_and_tpot_uses_usage(monkeypatch):
    ticks = iter([1.0, 2.0, 5.0, 6.0, 7.0])
    monkeypatch.setattr(bench, "perf_counter", lambda: next(ticks))
    assert bench.measure(STREAM.splitlines(True), 0.0) == {
        "completion_tokens": 4,
        "text_chunks": 2,
        "ttft_ms": 2000,
        "tpot_ms": 1000,
        "latency_ms": 7000,
    }


def test_missing_information():
    with pytest.raises(ValueError, match="incomplete"):
        bench.measure(STREAM.split(b"data: [DONE]")[0].splitlines(True), 0)
    with pytest.raises(ValueError, match="completion_tokens"):
        bench.measure(STREAM.replace(b"usage", b"ignored").splitlines(True), 0)
    with pytest.raises(ValueError, match="streaming error"):
        bench.measure([b'data: {"error":{}}\n', b"\n"], 0)
    single = STREAM.replace(b'"def"', b'""')
    assert bench.measure(single.splitlines(True), 0)["tpot_ms"] is None


def test_nearest_rank_percentiles_and_throughput():
    rows = [
        {"completion_tokens": 1, "ttft_ms": i, "tpot_ms": None, "latency_ms": 500}
        for i in range(1, 101)
    ]
    summary = bench.summarize(rows)
    assert summary["ttft_ms"] == {"count": 100, "p50": 50, "p95": 95, "p99": 99}
    assert summary["tpot_ms"]["p99"] is None
    assert summary["requests_per_s"] == summary["output_tokens_per_s"] == 2


@pytest.mark.parametrize("spec", ["bad=0", "bad=65536", "bad=example.org:80", "bad=http://host"])
def test_only_numeric_local_ports(spec):
    with pytest.raises(argparse.ArgumentTypeError):
        bench.server(spec)


def test_cli_replays_same_prompts_and_excludes_warmup():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            self.wfile.write(STREAM)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as http, patch.object(Path, "write_text") as write:
        thread = Thread(target=http.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            bench.main(
                [
                    "--server",
                    f"first={http.server_port}",
                    "--server",
                    f"second={http.server_port}",
                    "--prompt",
                    "first question",
                    "--prompt",
                    "second question",
                    "--repeats",
                    "2",
                    "--output",
                    "results.json",
                ]
            )
        finally:
            http.shutdown()
            thread.join()

    assert len(received) == 10
    assert received[:5] == received[5:]
    assert all(path == "/v1/chat/completions" for path, _ in received)
    assert all(body["stream_options"]["include_usage"] for _, body in received)
    data = write.call_args.args[0]
    assert "first question" not in data
    servers = json.loads(data)["servers"]
    assert list(servers) == ["first", "second"]
    for result in servers.values():
        assert [r["prompt_index"] for r in result["samples"]] == [0, 1, 0, 1]
        assert result["summary"]["latency_ms"]["count"] == 4
