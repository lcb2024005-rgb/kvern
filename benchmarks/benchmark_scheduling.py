"""Measure what the scheduling options buy, and who pays for it.

    python benchmarks/benchmark_scheduling.py --output results/scheduling_cpu.json

overtaking   One request needs more memory than is free. May smaller ones pass it?
reservation  Requests may write 96 tokens but stop much earlier, and memory is scarce. Reserve
             everything at the start, or only what is needed? The second case, where all of them
             write as much as they may, shows the price of interrupting.
chunks       A long prompt arrives while others are writing. How much of it is read per step?
"""

from statistics import mean
from time import perf_counter

from common import finish_work, greedy, load_engine, make_batcher, make_prompts, parser, save
from statistics_tools import ratio, show, summarize


def run(engine, jobs, **options):
    """Run (prompt, limit, real length) jobs that all wait at the start."""
    batcher = make_batcher(engine, **options)
    started, requests = perf_counter(), []
    for prompt, limit, length in jobs:
        request = batcher.submit(prompt, greedy(limit))
        request.on_token = lambda r=request, n=length: stop_at(r, n)
        requests.append(request)
    rows = []
    while batcher.has_work:
        batcher.step()
        rows.append(len(batcher.scheduler.running))
    finish_work(engine)
    seconds = perf_counter() - started
    return {
        "seconds": seconds,
        "tokens_per_s": sum(len(r.token_ids) for r in requests) / seconds,
        "ttft_s": [r.token_times[0] - started for r in requests],
        "latency_s": [r.token_times[-1] - started for r in requests],
        "longest_gap_s": [
            max((b - a for a, b in zip(r.token_times, r.token_times[1:], strict=False)), default=0)
            for r in requests
        ],
        "mean_running": mean(rows),
        "preemptions": getattr(batcher.scheduler, "preemptions", 0),
        "outputs": [r.token_ids for r in requests],
    }


def stop_at(request, length):
    """Stands for an end token, which real requests produce long before their limit."""
    if len(request.token_ids) >= length:
        request.finish_reason = "stop"


def scenarios(engine):
    short = make_prompts(engine, 12, 32)
    long = make_prompts(engine, 1, 768)[0]
    large = make_prompts(engine, 1, 256)[0]
    # 24 blocks of 16 tokens. The first request takes 8, the large one needs 20.
    overtaking = [(short[0], 97, 40), (large, 65, 12)] + [(p, 17, 12) for p in short[1:7]]
    lengths = [8, 20, 12, 6, 16, 10, 24, 8, 14, 6, 18, 10]
    early = [(p, 97, n) for p, n in zip(short, lengths, strict=True)]
    yield (
        "overtaking",
        overtaking,
        {f"at most {n}": dict(slots=4, blocks=24, max_overtakes=n) for n in (0, 3, 100)},
    )
    # Room for four of the longest possible requests, or for three in the second case.
    for name, jobs, blocks in (
        ("reservation, early stops", early, 32),
        ("reservation, full length", [(p, 48, 48) for p in short[:6]], 15),
    ):
        yield (
            name,
            jobs,
            {r: dict(slots=8, blocks=blocks, reservation=r) for r in ("full", "incremental")},
        )
    yield (
        "chunks",
        [(p, 40, 40) for p in short[:3]] + [(long, 4, 4)],
        {f"{n} tokens": dict(slots=4, blocks=128, max_prefill_tokens=n) for n in (64, 256, 1024)},
    )


def main():
    options = parser(__doc__)
    options.add_argument("--only", nargs="+", help="names of scenarios, for example chunks")
    args = options.parse_args()
    if args.repeats < 1:
        options.error("--repeats must be above 0")
    engine = load_engine(args)
    report = []
    print(
        "| Scenario | Setting | Tokens/s | Speed | Mean TTFT s | Mean / longest latency s ", end=""
    )
    print("| Longest gap s | Running | Interruptions |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, jobs, settings in scenarios(engine):
        if args.only and not any(name.startswith(wanted) for wanted in args.only):
            continue
        runs = {setting: [] for setting in settings}
        order = list(settings)
        for number in range(args.repeats):
            for setting in order[:: 1 if number % 2 == 0 else -1]:
                runs[setting].append(run(engine, jobs, **settings[setting]))
        expected = runs[order[0]][0]["outputs"]
        for setting, results in runs.items():
            if any(r["outputs"] != expected for r in results):
                raise ValueError(f"{name}: {setting} changed the output")
            first = runs[order[0]]
            row = {
                "scenario": name,
                "setting": setting,
                "options": settings[setting],
                "jobs": [(len(prompt), limit, length) for prompt, limit, length in jobs],
                "tokens_per_s": summarize([r["tokens_per_s"] for r in results]),
                "speed_against_first": ratio(
                    [r["seconds"] for r in first], [r["seconds"] for r in results]
                ),
                "mean_ttft_s": summarize([mean(r["ttft_s"]) for r in results]),
                "mean_latency_s": summarize([mean(r["latency_s"]) for r in results]),
                "max_latency_s": summarize([max(r["latency_s"]) for r in results]),
                "longest_gap_s": summarize([max(r["longest_gap_s"]) for r in results]),
                "mean_running": mean(r["mean_running"] for r in results),
                "preemptions": results[0]["preemptions"],
                "ttft_s": [r["ttft_s"] for r in results],
                "latency_s": [r["latency_s"] for r in results],
            }
            report.append(row)
            print(
                f"| {name} | {setting} | {show(row['tokens_per_s'])} "
                f"| {show(row['speed_against_first'], 2)}x | {row['mean_ttft_s']['median']:.2f} "
                f"| {row['mean_latency_s']['median']:.2f} / {row['max_latency_s']['median']:.2f} "
                f"| {row['longest_gap_s']['median']:.2f} | {row['mean_running']:.1f} "
                f"| {row['preemptions']} |",
                flush=True,
            )
    save(args, engine, rows=report)


if __name__ == "__main__":
    main()
