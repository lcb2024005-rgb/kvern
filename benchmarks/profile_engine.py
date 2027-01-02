"""Show which operations take the time while prompts are read and while tokens are written.

    python benchmarks/profile_engine.py --output results/raw/profile_cpu.json

Uses the PyTorch profiler. Profiling slows everything down, so each stage also runs once without
it, and the shares matter more than the seconds. With a GPU, the shares are of GPU time, and the
script also says for how much of the unprofiled time the GPU was busy at all. A GPU that is often
idle waits for the program that gives it work.
"""

from time import perf_counter

from common import finish_work, greedy, load_engine, make_batcher, make_prompts, parser, save
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile


def break_down(events, cuda: bool, top: int) -> dict:
    """Shares of the operations, and on a GPU also the number of kernels and their total time.

    On a GPU the profiler lists each kernel twice: in the device time of the operation that
    started it, and as an event of its own. Operations run on the CPU, kernels do not.
    """
    operations = [e for e in events if e.device_type == DeviceType.CPU]
    kernels = [e for e in events if e.device_type != DeviceType.CPU and not e.is_user_annotation]

    def rank(attribute):
        times = {e.key: getattr(e, attribute) for e in operations}
        counts = {e.key: e.count for e in operations}
        total = sum(times.values()) or 1
        names = sorted(times, key=times.get, reverse=True)
        names = names[:top] + [n for n in names[top:] if "scaled_dot_product" in n]
        return [{"name": n, "share": times[n] / total, "count": counts[n]} for n in names]

    if not cuda:
        return {"operations": rank("self_cpu_time_total")}
    return {
        "operations": rank("self_device_time_total"),
        "cpu_operations": rank("self_cpu_time_total"),
        "kernels": sum(e.count for e in kernels),
        "kernel_seconds": sum(e.self_device_time_total for e in kernels) / 1e6,
    }


def measure(engine, step, top=None) -> dict:
    """Time the calls that `step` makes until it returns False. With `top`, also profile them."""
    cuda = engine.model.device.type == "cuda"
    activities = [ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * cuda
    calls = 0
    profiler = profile(activities=activities) if top else None
    if profiler:
        profiler.start()
    started = perf_counter()
    while step():
        calls += 1
    finish_work(engine)
    seconds = perf_counter() - started
    if not profiler:
        return {"seconds": seconds, "model_calls": calls}
    profiler.stop()
    # "Self" time leaves out nested operations, so that nothing is counted twice.
    return {
        "seconds": seconds,
        "model_calls": calls,
        **break_down(profiler.key_averages(), cuda, top),
    }


def run_stages(engine, args, top=None) -> dict[str, dict]:
    budget = args.requests * args.prompt_tokens
    batcher = make_batcher(engine, args.requests, max_prefill_tokens=budget)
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

    return {"prefill": measure(engine, prefill, top), "decode": measure(engine, decode, top)}


def main():
    options = parser(__doc__)
    options.add_argument("--prompt-tokens", type=int, default=128)
    options.add_argument("--new-tokens", type=int, default=16)
    options.add_argument("--requests", type=int, default=4, help="how many run together")
    options.add_argument("--top", type=int, default=8, help="how many operations to show")
    args = options.parse_args()
    engine = load_engine(args)
    run_stages(engine, args)  # The first run with these sizes also allocates memory.
    plain = [run_stages(engine, args) for _ in range(args.repeats)]
    stages = []
    for name, profiled in run_stages(engine, args, args.top).items():
        seconds = sorted(run[name]["seconds"] for run in plain)
        stage = {"stage": name, **profiled, "seconds_without_profiler": seconds}
        stage["ms_per_call"] = 1000 * seconds[len(seconds) // 2] / profiled["model_calls"]
        if "kernels" in profiled:
            stage["kernels_per_call"] = profiled["kernels"] / profiled["model_calls"]
            stage["gpu_busy_share"] = profiled["kernel_seconds"] / seconds[len(seconds) // 2]
        stages.append(stage)
    print("| Stage | Model calls | Seconds | Operation | Share of time | Times called |")
    print("|---|---:|---:|---|---:|---:|")
    for stage in stages:
        for op in stage["operations"]:
            print(
                f"| {stage['stage']} | {stage['model_calls']} | {stage['seconds']:.2f} "
                f"| {op['name']} | {op['share']:.1%} | {op['count']} |"
            )
    for stage in stages:
        line = f"{stage['stage']}: {stage['ms_per_call']:.1f} ms per call without the profiler"
        if "kernels" in stage:
            line += f", {stage['kernels_per_call']:.0f} kernels per call"
            line += f", GPU busy for {stage['gpu_busy_share']:.0%} of the time"
        print(line)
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
