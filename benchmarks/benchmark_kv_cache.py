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


def main():
    options = parser(__doc__)
    options.add_argument("--prompt-lengths", type=int, nargs="+", default=[32, 128, 512])
    options.add_argument("--new-tokens", type=int, default=6)
    args = options.parse_args()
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
        assert runs[False][0].token_ids == runs[True][0].token_ids, "the cache changed the output"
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
    save(args, engine, new_tokens=args.new_tokens, rows=rows)


if __name__ == "__main__":
    main()
