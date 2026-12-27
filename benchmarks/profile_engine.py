"""Show which operations take the time while prompts are read and while tokens are written.

    python benchmarks/profile_engine.py --output results/raw/profile_cpu.json

Uses the PyTorch profiler. Profiling slows everything down a little, so compare the shares and
not the seconds. With a GPU, the shares are of GPU time.
"""

from time import perf_counter

import torch
from common import greedy, load_engine, make_batcher, make_prompts, parser, save
from torch.profiler import ProfilerActivity, profile


def measure(engine, stage, step, top):
    """Profile the calls that `step` makes until it returns False."""
    cuda = engine.model.device.type == "cuda"
    activities = [ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * cuda
    calls = 0
    with profile(activities=activities) as profiler:
        started = perf_counter()
        while step():
            calls += 1
        if cuda:
            torch.cuda.synchronize()
        seconds = perf_counter() - started
    # "Self" time leaves out nested operations, so that nothing is counted twice.
    attribute = "self_device_time_total" if cuda else "self_cpu_time_total"
    times = {event.key: getattr(event, attribute) for event in profiler.key_averages()}
    counts = {event.key: event.count for event in profiler.key_averages()}
    total = sum(times.values())
    names = sorted(times, key=times.get, reverse=True)
    names = names[:top] + [n for n in names[top:] if "scaled_dot_product" in n]
    operations = [{"name": n, "share": times[n] / total, "count": counts[n]} for n in names]
    return {
        "stage": stage,
        "seconds": seconds,
        "model_calls": calls,
        "operations": operations,
    }


def main():
    options = parser(__doc__)
    options.add_argument("--prompt-tokens", type=int, default=128)
    options.add_argument("--new-tokens", type=int, default=16)
    options.add_argument("--requests", type=int, default=4, help="how many run together")
    options.add_argument("--top", type=int, default=8, help="how many operations to show")
    args = options.parse_args()
    engine = load_engine(args)
    batcher = make_batcher(
        engine, args.requests, max_prefill_tokens=args.requests * args.prompt_tokens
    )
    prompts = make_prompts(engine, args.requests, args.prompt_tokens)
    requests = [batcher.submit(prompt, greedy(args.new_tokens)) for prompt in prompts]

    def prefill():
        if all(request.token_ids for request in requests):
            return False
        batcher.step()
        return True

    def decode():
        if not batcher.has_work:
            return False
        batcher.step()
        return True

    stages = [
        measure(engine, "prefill", prefill, args.top),
        measure(engine, "decode", decode, args.top),
    ]
    print("| Stage | Model calls | Seconds | Operation | Share of time | Times called |")
    print("|---|---:|---:|---|---:|---:|")
    for stage in stages:
        for op in stage["operations"]:
            print(
                f"| {stage['stage']} | {stage['model_calls']} | {stage['seconds']:.2f} "
                f"| {op['name']} | {op['share']:.1%} | {op['count']} |"
            )
    save(
        args,
        engine,
        requests=args.requests,
        prompt_tokens=args.prompt_tokens,
        new_tokens=args.new_tokens,
        stages=stages,
    )


if __name__ == "__main__":
    main()
