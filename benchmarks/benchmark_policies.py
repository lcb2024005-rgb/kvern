"""Compare the scheduling policies when one long request arrives just before several short ones.

    python benchmarks/benchmark_policies.py --output results/policies_cpu.json

`fcfs` serves them as they came. `shortest` lets the short ones pass, which lowers the mean
latency, and the long request pays for it.
"""

from statistics import mean, median
from time import perf_counter

from common import greedy, load_engine, make_batcher, make_prompts, parser, save

# (prompt tokens, output tokens) in order of arrival.
REQUESTS = [(64, 32), (16, 4), (16, 6), (16, 4), (16, 8), (16, 6)]


def run_policy(engine, policy, prompts, slots):
    """Return each request's seconds until its last token, and the output."""
    batcher = make_batcher(engine, slots, policy=policy)
    requests = [
        batcher.submit(prompt, greedy(new))
        for prompt, (_, new) in zip(prompts, REQUESTS, strict=True)
    ]
    started = perf_counter()
    batcher.run()
    return [r.token_times[-1] - started for r in requests], [r.token_ids for r in requests]


def main():
    options = parser(__doc__)
    options.add_argument("--slots", type=int, default=1)
    args = options.parse_args()
    engine = load_engine(args)
    texts = make_prompts(engine, len(REQUESTS), max(tokens for tokens, _ in REQUESTS))
    prompts = [text[:tokens] for text, (tokens, _) in zip(texts, REQUESTS, strict=True)]

    policies = ["fcfs", "shortest"]
    runs = {policy: [] for policy in policies}
    for _ in range(args.repeats):  # Take turns, so a change in machine speed is shared.
        for policy in policies:
            runs[policy].append(run_policy(engine, policy, prompts, args.slots))

    print("| Policy | Mean latency s | Longest latency s | Order of completion |")
    print("|---|---:|---:|---|")
    rows, expected = [], runs["fcfs"][0][1]
    for policy, results in runs.items():
        assert all(r[1] == expected for r in results), "the policy changed the output"
        latencies = results[-1][0]
        row = {
            "policy": policy,
            "mean_latency_s": median(mean(r[0]) for r in results),
            "max_latency_s": median(max(r[0]) for r in results),
            "order": sorted(range(len(latencies)), key=latencies.__getitem__),
            "latencies_s": [r[0] for r in results],
        }
        rows.append(row)
        print(
            f"| {policy} | {row['mean_latency_s']:.2f} | {row['max_latency_s']:.2f} "
            f"| {row['order']} |",
            flush=True,
        )
    save(args, engine, slots=args.slots, requests=REQUESTS, rows=rows)


if __name__ == "__main__":
    main()
