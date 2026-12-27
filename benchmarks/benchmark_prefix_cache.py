"""Measure time to first token when more and more of a prompt has been seen before.

    python benchmarks/benchmark_prefix_cache.py --output results/prefix_reuse_cpu.json

This is what happens when every chat begins with the same instructions. All prompts are equally
long. Only the share that they have in common with an earlier one changes.
"""

from common import greedy, load_engine, make_batcher, make_prompts, parser, save
from statistics_tools import show, summarize


def main():
    options = parser(__doc__)
    options.add_argument("--prompt-tokens", type=int, default=528)
    options.add_argument("--shared-tokens", type=int, nargs="+", default=[0, 128, 256, 384, 512])
    args = options.parse_args()
    if args.repeats < 1 or not 0 <= min(args.shared_tokens) <= max(args.shared_tokens):
        options.error("repeats must be above 0, and shared tokens not below")
    if max(args.shared_tokens) >= args.prompt_tokens:
        options.error("a prompt needs at least one token of its own")
    engine = load_engine(args)
    [common] = make_prompts(engine, 1, args.prompt_tokens)
    vocab = engine.batcher.executor.vocab_size
    times = {shared: [] for shared in args.shared_tokens}
    for number in range(args.repeats):
        for shared in args.shared_tokens:
            reusing = make_batcher(engine, 1, prefix_caching=True)
            plain = make_batcher(engine, 1, prefix_caching=False)
            if shared:
                # An earlier request with the same beginning. One more token completes the block.
                reusing.submit(common[:shared] + [1], greedy(1))
                reusing.run()
            # The rest differs from the earlier prompt in its first token, and in every repeat.
            own = [(token + 1 + number) % vocab for token in common[shared:]]
            results = []
            for batcher in (reusing, plain):
                request = batcher.submit(common[:shared] + own, greedy(2))
                batcher.run()
                results.append(request.result())
            if results[0].token_ids != results[1].token_ids:
                raise ValueError("reusing a prefix changed the output")
            times[shared].append((results[0].cached_prompt_tokens, results[0].ttft_s))

    print("| Shared tokens | Reused tokens | Hit ratio | TTFT ms [95% CI] |\n|---:|---:|---:|---:|")
    rows = []
    for shared, results in times.items():
        reused = results[0][0]
        row = {
            "shared_tokens": shared,
            "reused_tokens": reused,
            "hit_ratio": reused / args.prompt_tokens,
            "ttft_ms": summarize([1000 * seconds for _, seconds in results]),
        }
        rows.append(row)
        print(f"| {shared} | {reused} | {row['hit_ratio']:.0%} | {show(row['ttft_ms'], 0)} |")
    save(args, engine, prompt_tokens=args.prompt_tokens, rows=rows)


if __name__ == "__main__":
    main()
