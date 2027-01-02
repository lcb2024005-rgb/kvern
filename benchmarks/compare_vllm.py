"""Compare chat servers on one GPU under the same overlapping clients, such as Kvern and vLLM.

    python benchmarks/compare_vllm.py --server kvern=8000 --server vllm=8001 \\
        --output results/gpu/servers.json

Start the servers first. notebooks/gpu_run.ipynb has the commands. Every server gets the same
requests: same text, same output limit, same number of clients. Each client sends its next request
when the last one ended. Servers take turns, and the one that goes first changes every round.

Every prompt begins with its own random number, also in the warm-up, so a prefix cache never helps.
The script stops if a server reports reused tokens, counts a prompt differently, or fails a request.
"""

import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path

import httpx
from environment import describe_machine
from load_test import STORY, ask, percentile, positive_int
from statistics_tools import ratio, show, summarize

TASK = "Continue this story. Write at least two thousand words, and do not stop early."
STORY_REPEATS, OUTPUT_TOKENS = (1, 16), (32, 160)


def make_work(requests: int, seed: str) -> list[tuple[list[dict], int]]:
    """Messages and an output limit for each request. The same seed gives the same work."""
    rng = random.Random(seed)
    work = []
    for _ in range(requests):
        system = f"{rng.getrandbits(64)} is your number. You write long stories."
        text = STORY * rng.randint(*STORY_REPEATS) + TASK
        messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        work.append((messages, rng.randint(*OUTPUT_TOKENS)))
    return work


async def run_clients(client, model: str, work, clients: int) -> dict:
    """Let this many clients share the work, each with one request in flight."""
    left, replies = iter(enumerate(work)), [None] * len(work)

    async def one_client():
        for index, (messages, limit) in left:
            replies[index] = await ask(client, model, messages, limit)

    started, cpu = time.perf_counter(), time.process_time()
    await asyncio.gather(*(one_client() for _ in range(clients)))
    seconds = time.perf_counter() - started
    for reply in replies:
        if reply["status"] != 200 or reply["ttft_s"] is None:
            raise ValueError(f"a request failed: {reply['status']}")
        if reply["cached_tokens"]:
            raise ValueError("a prompt was found in the prefix cache")
    return {
        "seconds": seconds,
        "tokens": sum(r["tokens"] for r in replies),
        "early_stops": sum(r["tokens"] < w[1] for r, w in zip(replies, work, strict=True)),
        # Close to 1 would mean that this program, and not the server, was the limit.
        "client_cpu_share": (time.process_time() - cpu) / seconds,
        "ttft_ms": [round(1000 * r["ttft_s"], 1) for r in replies],
        "tpot_ms": [round(1000 * r["tpot_s"], 2) for r in replies if r["tpot_s"] is not None],
        "e2e_ms": [round(1000 * r["e2e_s"], 1) for r in replies],
        "prompt_tokens": [r["prompt_tokens"] for r in replies],
        "texts": [r["text"] for r in replies],
    }


def summarize_level(name: str, clients: int, rounds: list[dict]) -> dict:
    """Medians over the rounds, and percentiles over all requests of all rounds."""
    row = {
        "server": name,
        "clients": clients,
        "tokens_per_s": summarize([r["tokens"] / r["seconds"] for r in rounds]),
    }
    for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
        row[key] = summarize([percentile(r[key], 50) for r in rounds])
        values = [value for r in rounds for value in r[key]]
        row[key] |= {"requests": len(values), **{f"p{p}": percentile(values, p) for p in (50, 95)}}
    row["client_cpu_share"] = max(r["client_cpu_share"] for r in rounds)
    row["early_stops"] = sum(r["early_stops"] for r in rounds)
    row["rounds"] = rounds
    return row


async def compare(servers: dict[str, httpx.AsyncClient], levels, per_client, repeats) -> dict:
    models = {}
    for name, client in servers.items():
        models[name] = (await client.get("/v1/models")).json()["data"][0]["id"]
        # As many at once as in the largest level, so that nothing is allocated for the first time.
        for count in (1, max(levels)):
            await run_clients(client, models[name], make_work(2 * count, f"warm-up {count}"), count)
    runs = {(name, count): [] for count in levels for name in servers}
    for number in range(repeats):
        order = list(servers)[:: 1 if number % 2 == 0 else -1]
        for count in levels:
            work = make_work(count * per_client, f"round {number}, {count} clients")
            for name in order:
                runs[name, count].append(
                    await run_clients(servers[name], models[name], work, count)
                )
    first, rows, pairs = list(servers)[0], [], []
    for count in levels:
        for name in list(servers)[1:]:
            ours, theirs = runs[first, count], runs[name, count]
            if [r["prompt_tokens"] for r in ours] != [r["prompt_tokens"] for r in theirs]:
                raise ValueError("the servers counted different numbers of prompt tokens")
            texts = [
                a == b
                for x, y in zip(ours, theirs, strict=True)
                for a, b in zip(x["texts"], y["texts"], strict=True)
            ]
            speeds = [[r["tokens"] / r["seconds"] for r in rounds] for rounds in (theirs, ours)]
            waits = [[percentile(r["ttft_ms"], 50) for r in rounds] for rounds in (ours, theirs)]
            pairs.append(
                {
                    "clients": count,
                    "server": name,
                    "against": first,
                    "times_the_throughput": ratio(*speeds),
                    "times_shorter_ttft": ratio(*waits),
                    "identical_texts": sum(texts) / len(texts),
                }
            )
        for name in servers:
            for run in runs[name, count]:
                del run["texts"]  # Large, and not needed any more.
            rows.append(summarize_level(name, count, runs[name, count]))
    return {"models": models, "rows": rows, "pairs": pairs}


def server(text: str) -> tuple[str, int]:
    if not re.fullmatch(r"[a-z0-9_-]+=[0-9]{1,5}", text):
        raise argparse.ArgumentTypeError("expected NAME=PORT, for a server on 127.0.0.1")
    name, port = text.split("=")
    return name, int(port)


async def run(args) -> dict:
    options = {"timeout": 600, "trust_env": False, "limits": httpx.Limits(max_connections=None)}
    servers = {
        name: httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", **options)
        for name, port in args.server
    }
    try:
        return await compare(servers, args.clients, args.per_client, args.repeats)
    finally:
        for client in servers.values():
            await client.aclose()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--server", action="append", type=server, required=True, metavar="NAME=PORT"
    )
    parser.add_argument("--clients", type=positive_int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--per-client", type=positive_int, default=4, help="requests per client")
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--output", type=Path, help="save the numbers as JSON")
    args = parser.parse_args(argv)
    if len(dict(args.server)) != len(args.server):
        parser.error("server names must be different")
    report = {
        **describe_machine(),
        "requests_per_client": args.per_client,
        "repeats": args.repeats,
        "output_tokens": OUTPUT_TOKENS,
        **asyncio.run(run(args)),
    }
    print("| Clients | Server | Tokens/s [95% CI] | TTFT ms, median | p95 | TPOT ms, median |")
    print("|---:|---|---:|---:|---:|---:|")
    for row in report["rows"]:
        print(
            f"| {row['clients']} | {row['server']} | {show(row['tokens_per_s'])} "
            f"| {show(row['ttft_ms'], 0)} | {row['ttft_ms']['p95']:.0f} "
            f"| {show(row['tpot_ms'])} |"
        )
    for pair in report["pairs"]:
        print(
            f"{pair['clients']} clients: {pair['server']} writes "
            f"{show(pair['times_the_throughput'], 2)} times as many tokens/s as {pair['against']}. "
            f"Identical texts: {pair['identical_texts']:.0%}"
        )
    print("Busiest the clients got:", f"{max(r['client_cpu_share'] for r in report['rows']):.0%}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2)
        # Lists of numbers on one line each. There are thousands of them.
        text = re.sub(r"\[[\s\d.,e-]+\]", lambda m: " ".join(m[0].split()), text)
        args.output.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
