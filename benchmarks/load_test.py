"""Send requests to a running server at several rates, and measure what clients experience.

    kvern-server --config configs/cpu-short-queue.yaml
    python benchmarks/load_test.py --rates 0.25 0.5 1 2 --output results/load_open_cpu.json

Requests arrive at random moments, whether or not earlier ones are done, as they would from
independent users. A test that waits for answers before asking again would slow down together
with the server and hide the overload. `benchmark_clients.py` is such a test, on purpose.

Times are measured by the client, and start when a request was due. If this program falls behind,
that counts against the result instead of disappearing from it.

Requests that are due in the first --warmup seconds are sent but not counted. A reply counts as
completed only when it ended properly: a finish reason, the usage and [DONE].
"""

import argparse
import asyncio
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import httpx

MAX_REQUESTS = 100_000  # For each rate. Beyond this, a typing error is more likely.
FEW_SAMPLES = {"p95": 20, "p99": 100}  # With fewer, the percentile is just the slowest request.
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
STORY = "The river turned the mill, and the mill turned grain into flour for the village. "
WORKLOADS = {
    "shared": "a common system prompt and a short question",
    "unique": "the same, but every prompt begins differently, so nothing can be reused",
    "short": "only a short question",
    "long": "a text of about 400 tokens and a question, each beginning differently",
    "mixed": "four short ones for every long one",
}


def make_messages(workload: str, rng: random.Random) -> list[dict]:
    question = {"role": "user", "content": rng.choice(QUESTIONS)}
    if workload == "mixed":
        workload = "long" if rng.random() < 0.2 else "short"
    if workload == "short":
        return [question]
    if workload == "shared":
        return [{"role": "system", "content": SYSTEM}, question]
    beginning = f"Visitor number {rng.randrange(10**9)}. "
    text = STORY * 22 if workload == "long" else SYSTEM
    return [{"role": "system", "content": beginning + text}, question]


def percentile(values: list[float], percent: float) -> float | None:
    """The smallest value that at least this share of all values does not exceed."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, -int(-percent * len(ordered) // 100) - 1)]


async def ask(
    client: httpx.AsyncClient,
    model: str,
    question: str | list[dict],
    max_tokens: int,
    due: float | None = None,
    leave_after: int | None = None,
) -> dict:
    """Send one chat request and read the reply. With `leave_after`, hang up after that much."""
    if isinstance(question, str):
        question = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    body = {
        "model": model,
        "messages": question,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter() if due is None else due
    usage, finished, done, arrivals, text = None, False, False, [], ""
    async with client.stream("POST", "/v1/chat/completions", json=body) as response:
        if response.status_code != 200:
            return {"status": response.status_code}
        async for line in response.aiter_lines():
            if line == "data: [DONE]":
                done = True
            if not line.startswith("data: ") or done:
                continue
            event = json.loads(line[6:])
            if "error" in event:
                return {"status": event["error"]["code"]}
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                finished = finished or bool(choice.get("finish_reason"))
                if piece := choice["delta"].get("content"):
                    arrivals.append(time.perf_counter())
                    text += piece
                    if len(arrivals) == leave_after:
                        return {"status": "cancelled"}
    ended = time.perf_counter()
    if not (done and finished and usage):
        return {"status": "incomplete"}
    tokens, pieces = usage["completion_tokens"], len(arrivals)
    return {
        "status": 200,
        "tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "ttft_s": arrivals[0] - started if arrivals else None,
        # Text that arrives all at once says nothing about the time between tokens.
        "tpot_s": (arrivals[-1] - arrivals[0]) / (tokens - 1) if pieces > 1 < tokens else None,
        "gaps_s": [b - a for a, b in zip(arrivals, arrivals[1:], strict=False)],
        "e2e_s": ended - started,
        "text": text,
    }


def is_good(reply: dict, ttft_s: float, tpot_s: float) -> bool:
    """Whether a completed request met both objectives. An unknown time cannot break one."""
    return (reply["ttft_s"] or 0) <= ttft_s and (reply["tpot_s"] or 0) <= tpot_s


async def run_rate(
    client,
    model: str,
    rate: float,
    seconds: float,
    max_tokens: int,
    *,
    warmup: float = 0,
    workload: str = "shared",
    seed: int = 0,
    cancel_share: float = 0,
    objectives: tuple[float, float] = (math.inf, math.inf),
) -> dict:
    rng = random.Random(seed)
    counted, warming, started = [], [], time.perf_counter()
    offset, lateness = rng.expovariate(rate), 0.0
    while offset < warmup + seconds:
        due = started + offset
        await asyncio.sleep(max(0, due - time.perf_counter()))
        lateness = max(lateness, time.perf_counter() - due)
        limit = rng.randint(max(1, max_tokens // 4), max_tokens)
        leave_after = rng.randint(1, 4) if rng.random() < cancel_share else None
        request = ask(client, model, make_messages(workload, rng), limit, due, leave_after)
        (warming if offset < warmup else counted).append(asyncio.create_task(request))
        offset += rng.expovariate(rate)
    replies = await asyncio.gather(*counted, return_exceptions=True)
    took = time.perf_counter() - started - warmup  # Until the last answer was complete.
    await asyncio.gather(*warming, return_exceptions=True)
    # A broken connection is a failed request, not a reason to lose the other results.
    replies = [r if isinstance(r, dict) else {"status": type(r).__name__} for r in replies]
    statuses = Counter(str(r["status"]) for r in replies)
    done = [r for r in replies if r["status"] == 200]
    # The server protects itself with 429 (queue full) and 503 (waited too long).
    refused, cancelled = statuses["429"] + statuses["503"], statuses["cancelled"]
    good = [r for r in done if is_good(r, *objectives)]
    prompt_tokens = sum(r.get("prompt_tokens", 0) for r in done)
    row = {
        "rate_per_s": rate,
        "workload": workload,
        "sent": len(replies),
        "completed": len(done),
        "refused": refused,
        "cancelled": cancelled,
        "failed": len(replies) - len(done) - refused - cancelled,
        "statuses": dict(statuses),
        "measured_s": took,
        "tokens_per_s": sum(r["tokens"] for r in done) / took,
        "prompt_tokens_per_s": prompt_tokens / took,
        "requests_per_s": len(done) / took,
        "good_requests_per_s": len(good) / took,
        "good_share": len(good) / len(replies) if replies else None,
        "cached_prompt_share": sum(r.get("cached_tokens", 0) for r in done) / prompt_tokens
        if prompt_tokens
        else None,
        "latest_send_s": lateness,
    }
    for name in ("ttft_s", "tpot_s", "e2e_s"):
        values = [r[name] for r in done if r[name] is not None]
        row[name] = {"count": len(values)}
        row[name].update({f"p{p}": percentile(values, p) for p in (50, 95, 99)})
    gaps = [gap for r in done for gap in r.get("gaps_s", [])]
    row["gap_s"] = {"count": len(gaps), **{f"p{p}": percentile(gaps, p) for p in (50, 95, 99)}}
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


def share(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--rates", type=positive, nargs="+", default=[0.25, 0.5, 1])
    parser.add_argument("--seconds", type=positive, default=30, help="how long each rate is sent")
    parser.add_argument("--warmup", type=positive, default=5, help="seconds before that")
    parser.add_argument("--max-tokens", type=positive_int, default=24)
    parser.add_argument(
        "--workloads",
        nargs="+",
        choices=WORKLOADS,
        default=["shared"],
        help="; ".join(f"{name}: {text}" for name, text in WORKLOADS.items()),
    )
    parser.add_argument("--cancel-share", type=share, default=0, help="clients that hang up")
    parser.add_argument("--slo-ttft", type=positive, default=2.0, help="seconds, for goodput")
    parser.add_argument("--slo-tpot", type=positive, default=0.3, help="seconds, for goodput")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="save the numbers as JSON")
    args = parser.parse_args(argv)
    if max(args.rates) * (args.warmup + args.seconds) > MAX_REQUESTS:
        parser.error(f"too many requests: a rate may send at most {MAX_REQUESTS} on average")
    asyncio.run(run(args))


def show(values: dict, scale: float = 1, digits: int = 1) -> str:
    """The percentiles, with a ~ before those that rest on too few samples."""
    if not values["count"]:
        return "-"
    return " / ".join(
        f"{'~' if values['count'] < FEW_SAMPLES.get(p, 0) else ''}{scale * values[p]:.{digits}f}"
        for p in ("p50", "p95", "p99")
    )


async def run(args: argparse.Namespace) -> None:
    limits = httpx.Limits(max_connections=None)
    async with httpx.AsyncClient(
        base_url=args.url, timeout=600, limits=limits, trust_env=False
    ) as client:
        model = (await client.get("/v1/models")).json()["data"][0]["id"]
        await ask(client, model, QUESTIONS[0], 4)  # Warm up.
        print(
            "| Workload | Requests/s | Sent | Refused | Cancelled | Failed | Good | Tokens/s ",
            end="",
        )
        print("| TTFT p50/p95/p99 s | TPOT p50/p95/p99 ms | Total p50/p95/p99 s |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        rows = []
        for workload in args.workloads:
            for rate in args.rates:
                row = await run_rate(
                    client,
                    model,
                    rate,
                    args.seconds,
                    args.max_tokens,
                    warmup=args.warmup,
                    workload=workload,
                    seed=args.seed,
                    cancel_share=args.cancel_share,
                    objectives=(args.slo_ttft, args.slo_tpot),
                )
                rows.append(row)
                good = "-" if row["good_share"] is None else f"{row['good_share']:.0%}"
                print(
                    f"| {workload} | {rate} | {row['sent']} | {row['refused']} "
                    f"| {row['cancelled']} | {row['failed']} | {good} "
                    f"| {row['tokens_per_s']:.1f} | {show(row['ttft_s'], digits=2)} "
                    f"| {show(row['tpot_s'], 1000, 0)} | {show(row['e2e_s'])} |",
                    flush=True,
                )
        print("~ marks percentiles from fewer than 20 (p95) or 100 (p99) requests.")
        report = {
            "model": model,
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "seconds_per_rate": args.seconds,
            "warmup_s": args.warmup,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "cancel_share": args.cancel_share,
            "objectives": {"ttft_s": args.slo_ttft, "tpot_s": args.slo_tpot},
            "server": (await client.get("/stats")).json(),
            "rows": rows,
        }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2) + "\n"
        args.output.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
