"""Compare static and continuous batching at several batch sizes.

    python benchmarks/benchmark_batching.py --output results/batching_cpu.json

All requests are waiting at the start and want different output lengths. Static batching runs
them in groups that start and end together. Continuous batching refills a slot as soon as its
request finishes.
"""

from statistics import mean, median
from time import perf_counter

from common import greedy, load_engine, make_batcher, make_prompts, parser, save

from kvern.generation.generator import StaticGenerator

OUTPUT_LENGTHS = [4, 28, 8, 12, 24, 4, 6, 10]


def run_static(engine, prompts, slots):
    """Return total seconds, seconds until each request finished, and the output."""
    generator = StaticGenerator(engine.batcher.executor)
    params = [greedy(n) for n in OUTPUT_LENGTHS]
    started = perf_counter()
    latencies, outputs = [], []
    for i in range(0, len(prompts), slots):
        group_started = perf_counter() - started
        for r in generator.generate_batch(prompts[i : i + slots], params[i : i + slots]):
            # Counted when its own last token appeared, not when the group ended.
            latencies.append(group_started + r.ttft_s + sum(r.decode_step_s))
            outputs.append(r.token_ids)
    return perf_counter() - started, latencies, outputs


def run_continuous(engine, prompts, slots):
    batcher = make_batcher(engine, slots)
    started = perf_counter()
    lengths = zip(prompts, OUTPUT_LENGTHS, strict=True)
    requests = [batcher.submit(prompt, greedy(n)) for prompt, n in lengths]
    batcher.run()
    seconds = perf_counter() - started
    latencies = [r.token_times[-1] - started for r in requests]
    return seconds, latencies, [r.token_ids for r in requests]


MODES = {"static": run_static, "continuous": run_continuous}


def main():
    options = parser(__doc__)
    options.add_argument("--slots", type=int, nargs="+", default=[1, 2, 4, 8])
    options.add_argument("--prompt-tokens", type=int, default=32)
    args = options.parse_args()
    engine = load_engine(args)
    prompts = make_prompts(engine, len(OUTPUT_LENGTHS), args.prompt_tokens)

    # Go through every combination once per repeat, so a change in machine speed is shared.
    # With one slot the two modes do the same work.
    combinations = [(m, s) for s in args.slots for m in MODES if s > 1 or m == "continuous"]
    runs = {combination: [] for combination in combinations}
    for _ in range(args.repeats):
        for mode, slots in combinations:
            runs[mode, slots].append(MODES[mode](engine, prompts, slots))

    print("| Slots | Batching | Tokens/s | Mean latency s |")
    print("|---:|---|---:|---:|")
    rows, expected = [], runs[combinations[0]][0][2]
    for (mode, slots), results in runs.items():
        assert all(r[2] == expected for r in results), "batching changed the output"
        row = {
            "slots": slots,
            "batching": mode,
            "tokens_per_s": sum(OUTPUT_LENGTHS) / median(r[0] for r in results),
            "mean_latency_s": median(mean(r[1]) for r in results),
            "seconds": [r[0] for r in results],
        }
        rows.append(row)
        print(
            f"| {slots} | {mode} | {row['tokens_per_s']:.1f} | {row['mean_latency_s']:.1f} |",
            flush=True,
        )
    save(args, engine, prompt_tokens=args.prompt_tokens, output_lengths=OUTPUT_LENGTHS, rows=rows)


if __name__ == "__main__":
    main()
