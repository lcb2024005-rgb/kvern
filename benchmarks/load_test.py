"""Send requests to a running server at several rates, and measure what clients experience.

    kvern-server --config configs/cpu-short-queue.yaml
    python benchmarks/load_test.py --rates 0.25 0.5 1 2 --output results/load_cpu.json

Requests arrive at random moments, whether or not earlier ones are done, as they would from
independent users. A test that waits for answers before asking again would slow down together
with the server and hide the overload.
"""

import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path

import httpx

MAX_REQUESTS = 100_000  # For each rate. Beyond this, a typing error is more likely.
SYSTEM = (
    "You are a helpful assistant for a small museum. Answer briefly and politely. If you do "
    "not know something, say so. Opening hours are nine to five, and Mondays are closed."
)
QUESTIONS = [
    "When are you open?",
    "Can I come on a Monday, and if not, which day would you suggest instead?",
    "Tell me something about water mills.",
    "How did people grind grain by hand before there were mills? Please explain the steps.",
    "Is there a cafe?",
]


def percentile(values: list[float], percent: float) -> float | None:
    """The smallest value that at least this share of all values does not exceed."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, -int(-percent * len(ordered) // 100) - 1)]


async def ask(client: httpx.AsyncClient, model: str, question: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first = last = usage = None
    pieces = 0
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        if response.status_code != 200:
            return {"status": response.status_code}
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                return {"status": event["error"]["code"]}
            usage = event.get("usage") or usage
            if event["choices"] and event["choices"][0]["delta"].get("content"):
                last = time.perf_counter()
                first = first or last
                pieces += 1
    tokens = usage["completion_tokens"]
    return {
        "status": 200,
        "tokens": tokens,
        "ttft_s": first - started if first else None,
        # Text that arrives all at once says nothing about the time between tokens.
        "tpot_s": (last - first) / (tokens - 1) if pieces > 1 and tokens > 1 else None,
        "e2e_s": time.perf_counter() - started,
    }


async def run_rate(client, model: str, rate: float, seconds: float, max_tokens: int) -> dict:
    rng = random.Random(0)
    tasks, started = [], time.perf_counter()
    due = rng.expovariate(rate)
    while due < seconds:
        await asyncio.sleep(max(0, started + due - time.perf_counter()))
        limit = rng.randint(max(1, max_tokens // 4), max_tokens)
        tasks.append(asyncio.create_task(ask(client, model, rng.choice(QUESTIONS), limit)))
        due += rng.expovariate(rate)
    replies = await asyncio.gather(*tasks, return_exceptions=True)
    took = time.perf_counter() - started
    # A broken connection is a failed request, not a reason to lose the other results.
    replies = [r if isinstance(r, dict) else {"status": type(r).__name__} for r in replies]
    done = [r for r in replies if r["status"] == 200]
    refused = sum(r["status"] == 429 for r in replies)
    row = {
        "rate_per_s": rate,
        "sent": len(replies),
        "completed": len(done),
        "refused": refused,
        "failed": len(replies) - len(done) - refused,
        "tokens_per_s": sum(r["tokens"] for r in done) / took,
    }
    for name in ("ttft_s", "tpot_s", "e2e_s"):
        values = [r[name] for r in done if r[name] is not None]
        row[name] = {"count": len(values)}
        row[name].update({f"p{p}": percentile(values, p) for p in (50, 95, 99)})
    return row


def positive(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"{text} is not a finite number above 0")
    return value


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a whole number above 0")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--rates", type=positive, nargs="+", default=[0.25, 0.5, 1])
    parser.add_argument("--seconds", type=positive, default=30, help="how long each rate is sent")
    parser.add_argument("--max-tokens", type=positive_int, default=24)
    parser.add_argument("--output", type=Path, help="save the numbers as JSON")
    args = parser.parse_args(argv)
    if max(args.rates) * args.seconds > MAX_REQUESTS:
        parser.error(f"too many requests: a rate may send at most {MAX_REQUESTS} on average")
    asyncio.run(run(args))


async def run(args: argparse.Namespace) -> None:
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(
        base_url=args.url, timeout=600, limits=limits, trust_env=False
    ) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]
        await ask(client, model, QUESTIONS[0], 4)  # Warm up.
        print("| Requests/s | Sent | Refused | Failed | Tokens/s | TTFT p50/p95/p99 s ", end="")
        print("| TPOT p50/p95/p99 ms | Total p50/p95/p99 s |")
        print("|---:|---:|---:|---:|---:|---|---|---|")
        rows = []
        for rate in args.rates:
            row = await run_rate(client, model, rate, args.seconds, args.max_tokens)
            rows.append(row)

            def show(name, scale=1, digits=1, row=row):
                values = [row[name][p] for p in ("p50", "p95", "p99") if row[name]["count"]]
                return " / ".join(f"{scale * v:.{digits}f}" for v in values) or "-"

            print(
                f"| {rate} | {row['sent']} | {row['refused']} | {row['failed']} "
                f"| {row['tokens_per_s']:.1f} | {show('ttft_s', digits=2)} "
                f"| {show('tpot_s', 1000, 0)} | {show('e2e_s')} |",
                flush=True,
            )
        report = {
            "model": model,
            "seconds_per_rate": args.seconds,
            "max_tokens": args.max_tokens,
            "server": (await client.get("/stats")).json(),
            "rows": rows,
        }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2) + "\n"
        args.output.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
