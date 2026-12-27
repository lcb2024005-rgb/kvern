"""Compare streaming chat servers on 127.0.0.1, one request at a time.

python benchmarks/experiments/compare_servers.py --server vllm=8001 --server sglang=8002
"""

import argparse
import json
import re
from http.client import HTTPConnection, HTTPException
from math import ceil
from pathlib import Path
from time import perf_counter


def sse_data(lines):
    """Read blank-line-delimited SSE events, ignoring comments and event metadata."""
    parts = []
    for line in lines:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            parts.append(line[5:].removeprefix(b" "))
        elif not line and parts:
            yield b"\n".join(parts)
            parts.clear()


def measure(lines, start):
    first = last = tokens = None
    chunks = 0
    for data in sse_data(lines):
        now = perf_counter()
        if data.strip() == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError("server sent a streaming error")
        if event.get("usage"):
            tokens = event["usage"].get("completion_tokens")
        choices = event.get("choices")
        if choices and choices[0].get("delta", {}).get("content"):
            if first is None:
                first = now
            last = now
            chunks += 1
    else:
        raise ValueError("incomplete stream, missing [DONE]")

    if first is None:
        raise ValueError("no visible output")
    if type(tokens) is not int or tokens < 1:
        raise ValueError("need positive usage.completion_tokens from the server")
    # One SSE text chunk can contain several tokens. A single chunk gives no decode interval.
    return {
        "completion_tokens": tokens,
        "text_chunks": chunks,
        "ttft_ms": 1000 * (first - start),
        "tpot_ms": 1000 * (last - first) / (tokens - 1) if tokens > 1 and chunks > 1 else None,
        "latency_ms": 1000 * (now - start),
    }


def request(port, model, prompt, max_tokens, timeout):
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    # A direct loopback connection uses no proxies, credentials or redirects.
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        start = perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with conn.getresponse() as reply:
            if reply.status != 200:
                raise ValueError(f"HTTP {reply.status}")
            if reply.headers.get_content_type() != "text/event-stream":
                raise ValueError("expected text/event-stream")
            return measure(reply, start)
    finally:
        conn.close()


def summarize(rows):
    seconds = sum(r["latency_ms"] for r in rows) / 1000
    summary = {
        "requests_per_s": len(rows) / seconds,
        "output_tokens_per_s": sum(r["completion_tokens"] for r in rows) / seconds,
    }
    for key in ("ttft_ms", "tpot_ms", "latency_ms"):
        values = sorted(r[key] for r in rows if r[key] is not None)
        summary[key] = {"count": len(values)}
        for p in (50, 95, 99):
            rank = ceil(p * len(values) / 100)
            summary[key][f"p{p}"] = values[rank - 1] if values else None
    return summary


def server(spec):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+=[0-9]{1,5}", spec):
        raise argparse.ArgumentTypeError("expected NAME=PORT on 127.0.0.1")
    name, port = spec.split("=")
    if not 1 <= int(port) <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return name, int(port)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server", action="append", required=True, type=server, metavar="NAME=PORT"
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prompt", action="append", help="repeat to build an ordered prompt list")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1, help="unmeasured requests per server")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=120, help="socket timeout in seconds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if len(dict(args.server)) != len(args.server):
        parser.error("server names must be unique")
    if min(args.repeats, args.max_tokens, args.timeout) < 1 or args.warmup < 0:
        parser.error("repeats, max-tokens and timeout must be positive, warmup must be nonnegative")

    prompts = args.prompt or ["Explain a KV cache in two sentences.", "Count from 1 to 20."]
    results = {}
    for name, port in args.server:
        rows = []
        for i in range(-args.warmup, args.repeats * len(prompts)):
            index = i % len(prompts)
            try:
                row = request(port, args.model, prompts[index], args.max_tokens, args.timeout)
            except (HTTPException, OSError, ValueError) as exc:
                parser.error(f"{name} on port {port}, prompt {index}: {exc}")
            if i >= 0:
                rows.append({"prompt_index": index, **row})
        results[name] = {"port": port, "summary": summarize(rows), "samples": rows}

    report = {
        "model": args.model,
        "prompt_lengths_chars": [len(p) for p in prompts],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "servers": results,
    }
    print(json.dumps({name: result["summary"] for name, result in results.items()}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
