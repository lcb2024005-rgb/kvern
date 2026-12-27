"""Measure time to first token when many requests start with the same long text.

    python benchmarks/benchmark_prefix_cache.py --output results/prefix_cache_cpu.json

This is what happens when every chat begins with the same instructions.
"""

from statistics import median

from common import greedy, load_engine, make_batcher, make_prompts, parser, save


def main():
    options = parser(__doc__)
    options.add_argument("--shared-tokens", type=int, default=512)
    options.add_argument("--own-tokens", type=int, default=16)
    args = options.parse_args()
    engine = load_engine(args)
    [shared] = make_prompts(engine, 1, args.shared_tokens)
    endings = make_prompts(engine, 1 + args.repeats, args.own_tokens)

    print("| Prefix reuse | Prompt tokens computed | TTFT ms |")
    print("|---|---:|---:|")
    batchers = {reuse: make_batcher(engine, 1, prefix_caching=reuse) for reuse in (False, True)}
    results = {reuse: [] for reuse in batchers}
    for ending in endings:
        for reuse, batcher in batchers.items():
            request = batcher.submit(shared + ending, greedy(2))
            batcher.run()
            results[reuse].append(request.result())
    rows = []
    for reuse, (first, *later) in results.items():
        assert first.cached_prompt_tokens == 0
        assert [r.token_ids for r in later] == [r.token_ids for r in results[False][1:]]
        computed = args.shared_tokens + args.own_tokens - later[0].cached_prompt_tokens
        ttft_ms = 1000 * median(r.ttft_s for r in later)
        rows.append({"prefix_reuse": reuse, "computed_tokens": computed, "ttft_ms": ttft_ms})
        print(f"| {'on' if reuse else 'off'} | {computed} | {ttft_ms:.0f} |")
    save(args, engine, shared_tokens=args.shared_tokens, own_tokens=args.own_tokens, rows=rows)


if __name__ == "__main__":
    main()
