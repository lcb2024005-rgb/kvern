"""Compare decoding with and without a KV cache at several prompt lengths.

python benchmarks/benchmark_kv_cache.py --output results/kv_cache_cpu.json
"""

from statistics import median

from common import greedy, load_engine, make_prompts, parser, save

from kvern.generation.generator import StaticGenerator


def summarize(runs):
    tpot = median(second for run in runs for second in run.decode_step_s)
    return {
        "ttft_ms": 1000 * median(run.ttft_s for run in runs),
        "tpot_ms": 1000 * tpot,
        "decode_tokens_per_s": 1 / tpot,
    }


def output_sweep(generator, prompt, lengths, repeats):
    """Keep the prompt fixed and start a fresh cache for every generated sequence."""
    rows = []
    expected = None
    for n in sorted(lengths, reverse=True):
        runs = [generator.generate(prompt, greedy(n)) for _ in range(repeats)]
        if expected is None:
            expected = runs[0].token_ids
        if any(len(r.token_ids) != n or r.token_ids != expected[:n] for r in runs):
            raise ValueError("greedy output changed with the length limit")
        rows.append(
            {
                "prompt_tokens": len(prompt),
                "new_tokens": n,
                **summarize(runs),
                "kv_cache_bytes": runs[0].kv_cache_bytes,
                "elapsed_s": [r.ttft_s + sum(r.decode_step_s) for r in runs],
            }
        )
        print(f"Verified {n} generated tokens over {repeats} fresh caches", flush=True)
    return rows[::-1]


def main():
    options = parser(__doc__)
    options.add_argument("--prompt-lengths", type=int, nargs="+", default=[32, 128, 512])
    options.add_argument("--new-tokens", type=int, default=6)
    options.add_argument(
        "--output-lengths",
        type=int,
        nargs="+",
        default=[],
        help="also measure cached output lengths using the first prompt size",
    )
    args = options.parse_args()
    if (
        args.repeats < 1
        or min(args.prompt_lengths) < 1
        or min([args.new_tokens, *args.output_lengths]) < 2
    ):
        options.error("use positive repeats and prompts, and at least two output tokens")
    engine = load_engine(args)
    generator = StaticGenerator(engine.batcher.executor)

    print("| Prompt | Cache | TTFT ms | TPOT ms | Decode tok/s | Decode speedup |")
    print("|---:|---|---:|---:|---:|---:|")
    rows = []
    for length in args.prompt_lengths:
        [prompt] = make_prompts(engine, 1, length)
        runs = {False: [], True: []}
        for _ in range(args.repeats):
            # Alternate, so a change in machine speed affects both equally.
            for use_cache in (False, True):
                runs[use_cache].append(
                    generator.generate(prompt, greedy(args.new_tokens), use_cache)
                )
        expected = runs[False][0].token_ids
        if any(r.token_ids != expected for group in runs.values() for r in group):
            raise ValueError("the cache changed the output")
        off, on = summarize(runs[False]), summarize(runs[True])
        speedup = off["tpot_ms"] / on["tpot_ms"]
        rows.append(
            {"prompt_tokens": length, "uncached": off, "cached": on, "decode_speedup": speedup}
        )
        for name, row, gain in (("off", off, 1), ("on", on, speedup)):
            print(
                f"| {length} | {name} | {row['ttft_ms']:.0f} | {row['tpot_ms']:.0f} "
                f"| {row['decode_tokens_per_s']:.1f} | {gain:.1f}x |",
                flush=True,
            )
    extras = {}
    if args.output_lengths:
        [fixed] = make_prompts(engine, 1, args.prompt_lengths[0])
        extras["output_sweep"] = output_sweep(generator, fixed, args.output_lengths, args.repeats)
    save(args, engine, new_tokens=args.new_tokens, rows=rows, **extras)


if __name__ == "__main__":
    main()
