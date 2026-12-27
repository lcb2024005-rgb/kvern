"""Compare fixed numbers of clients against a running Kvern server.

    python benchmarks/benchmark_clients.py --clients 1 2 4 8 --requests 16 --max-tokens 24

Each client starts its next request as soon as the last ends, until the shared workload
runs out. Every level gets the same prompts. E2E is client wall time. TTFT and TPOT are
server timings from /v1/generate. The output limit is a ceiling, and generation can stop early.
"""

import argparse
import asyncio
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx
from load_test import MAX_REQUESTS, QUESTIONS, percentile, positive, positive_int


def seconds(ms):
    if ms is None:
        return None
    if type(ms) not in (float, int) or not math.isfinite(ms) or ms < 0:
        raise ValueError("invalid server timing")
    return ms / 1000


async def ask(client, prompt, max_tokens, timeout):
    body = {"prompt": prompt, "temperature": 0, "max_new_tokens": max_tokens}
    started = perf_counter()
    try:
        async with asyncio.timeout(timeout):
            response = await client.post("/v1/generate", json=body)
        if response.status_code != 200:
            return {"status": str(response.status_code)}
        data = response.json()
        if not isinstance(data, dict) or "error" in data:
            return {"status": "invalid_response"}
        reason = data["finish_reason"]
        if reason == "cancelled":
            return {"status": "cancelled"}
        tokens = data["usage"]["completion_tokens"]
        if (
            reason not in ("length", "stop")
            or type(tokens) is not int
            or not 1 <= tokens <= max_tokens
            or not isinstance(data["text"], str)
            or not data["text"]
        ):
            return {"status": "invalid_response"}
        timing = data["timing"]
        latency = perf_counter() - started
        if not math.isfinite(latency) or latency < 0:
            return {"status": "invalid_timing"}
        return {
            "status": "200",
            "finish": reason,
            "tokens": tokens,
            "e2e_s": latency,
            "ttft_s": seconds(timing["ttft_ms"]),
            "tpot_s": seconds(timing["tpot_ms"]) if tokens > 1 else None,
        }
    except (TimeoutError, httpx.TimeoutException):
        return {"status": "timeout"}
    except httpx.HTTPError:
        return {"status": "transport_error"}
    except (ValueError, TypeError, KeyError, OverflowError):
        return {"status": "invalid_response"}


async def run_clients(client, clients, requests, max_tokens, timeout):
    work = iter(range(requests))
    replies = []

    async def worker():
        # One shared iterator on this event loop, with one request in flight per worker.
        for i in work:
            prompt = QUESTIONS[i % len(QUESTIONS)]
            replies.append(await ask(client, prompt, max_tokens, timeout))

    started = perf_counter()
    await asyncio.gather(*(worker() for _ in range(clients)))
    elapsed = perf_counter() - started
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid elapsed time")
    statuses = Counter(r["status"] for r in replies)
    done = [r for r in replies if r["status"] == "200"]
    tokens = sum(r["tokens"] for r in done)
    row = {
        "clients": clients,
        "sent": len(replies),
        "completed": len(done),
        "refused": statuses["429"],
        "failed": len(replies) - len(done) - statuses["429"],
        "statuses": dict(statuses),
        "finish_reasons": dict(Counter(r["finish"] for r in done)),
        "elapsed_s": elapsed,
        "completion_tokens": tokens,
        "tokens_per_s": tokens / elapsed,
        "requests_per_s": len(done) / elapsed,
    }
    for name in ("ttft_s", "tpot_s", "e2e_s"):
        values = [r[name] for r in done if r[name] is not None]
        row[name] = {"count": len(values)}
        row[name].update({f"p{p}": percentile(values, p) for p in (50, 95, 99)})
    return row


async def run(args):
    rows = []
    limits = httpx.Limits(max_connections=max(args.clients))
    async with httpx.AsyncClient(
        base_url=args.url, limits=limits, timeout=args.timeout, trust_env=False
    ) as client:
        warmup = await ask(client, QUESTIONS[0], min(4, args.max_tokens), args.timeout)
        print(f"Warmup status {warmup['status']} (excluded)")
        print("| Clients | Sent | Completed | Refused | Failed | Tokens/s | E2E p95 s |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for count in args.clients:
            row = await run_clients(client, count, args.requests, args.max_tokens, args.timeout)
            rows.append(row)
            p95 = row["e2e_s"]["p95"]
            latency = "-" if p95 is None else f"{p95:.3f}"
            print(
                f"| {count} | {row['sent']} | {row['completed']} | {row['refused']} "
                f"| {row['failed']} | {row['tokens_per_s']:.2f} | {latency} |",
                flush=True,
            )
    return {
        "requests_per_level": args.requests,
        "max_tokens": args.max_tokens,
        "timeout_s": args.timeout,
        "warmup_status": warmup["status"],
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=positive_int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--requests", type=positive_int, default=16, help="total per level")
    parser.add_argument("--max-tokens", type=positive_int, default=24)
    parser.add_argument("--timeout", type=positive, default=600, help="seconds per request")
    parser.add_argument("--output", type=Path, help="save the numbers as JSON")
    args = parser.parse_args(argv)
    try:
        url = httpx.URL(args.url)
    except httpx.InvalidURL:
        parser.error("invalid --url")
    if (
        url.scheme not in ("http", "https")
        or not url.host
        or (url.port is not None and not 1 <= url.port <= 65535)
        or url.userinfo
        or url.query
        or url.fragment
    ):
        parser.error("--url needs an HTTP server without credentials, query or fragment")
    if len(set(args.clients)) != len(args.clients) or max(args.clients) > args.requests:
        parser.error("--clients must be distinct and cannot exceed --requests")
    if args.requests > MAX_REQUESTS or max(args.clients) > 1024:
        parser.error(f"at most {MAX_REQUESTS} requests per level and 1024 concurrent clients")
    report = asyncio.run(run(args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        args.output.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
