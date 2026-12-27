"""Separate the gains of batching: more rows, dropping finished rows, and refilling their slots.

    python benchmarks/benchmark_batching.py --output results/batching_modes_cpu.json

Every mode gets the same prompts, output lengths and settings, with empty caches.

serial       One request at a time.
static       Groups that start and end together. Finished rows go on being computed.
compacting   The same groups, but finished rows are dropped. Free slots stay empty.
continuous   Finished rows are dropped, and waiting requests take their slots.

With --arrivals, requests come at random moments instead of all at the start. Then `gated` starts
new requests only when nothing is running, like `compacting`, and `continuous` at once.

Until version 1.0 this script compared only `static` and `continuous`, with as many requests as
the largest number of slots, so that nothing was ever refilled there.
"""

import random
from statistics import mean
from time import perf_counter, sleep

from common import finish_work, greedy, load_engine, make_batcher, make_prompts, parser, save
from statistics_tools import ratio, show, summarize

from kvern.generation.generator import StaticGenerator

OUTPUT_LENGTHS = [4, 28, 8, 12, 24, 4, 6, 10, 16, 4, 20, 8]


def groups(prompts, slots):
    return [slice(i, i + slots) for i in range(0, len(prompts), slots)]


def run_static(engine, prompts, slots):
    """Return total seconds, seconds until each request finished, and the output."""
    generator = StaticGenerator(engine.batcher.executor)
    params = [greedy(n) for n in OUTPUT_LENGTHS]
    started = perf_counter()
    latencies, outputs = [], []
    for group in groups(prompts, slots):
        group_started = perf_counter() - started
        for r in generator.generate_batch(prompts[group], params[group]):
            # Counted when its own last token appeared, not when the group ended.
            latencies.append(group_started + r.ttft_s + sum(r.decode_step_s))
            outputs.append(r.token_ids)
    finish_work(engine)
    return perf_counter() - started, latencies, outputs


def run_batcher(engine, prompts, slots, refill):
    # All prompts of a group are read in one call, as in a static batch.
    batcher = make_batcher(engine, slots, max_prefill_tokens=slots * len(prompts[0]))
    started = perf_counter()
    requests = []
    for group in [slice(None)] if refill else groups(prompts, slots):
        for prompt, n in zip(prompts[group], OUTPUT_LENGTHS[group], strict=True):
            requests.append(batcher.submit(prompt, greedy(n)))
        batcher.run()
    finish_work(engine)
    seconds = perf_counter() - started
    return seconds, [r.token_times[-1] - started for r in requests], [r.token_ids for r in requests]


def run_serial(engine, prompts, slots):
    return run_batcher(engine, prompts, 1, refill=True)


def run_compacting(engine, prompts, slots):
    return run_batcher(engine, prompts, slots, refill=False)


def run_continuous(engine, prompts, slots):
    return run_batcher(engine, prompts, slots, refill=True)


def run_arrivals(engine, prompts, slots, times, gated):
    """Latency counts from the moment a request was due, also if it could not start then."""
    batcher = make_batcher(engine, slots, max_prefill_tokens=slots * len(prompts[0]))
    started = perf_counter()
    due, requests = list(zip(times, prompts, OUTPUT_LENGTHS, strict=True)), []
    while due or batcher.has_work:
        now = perf_counter() - started
        if not (gated and batcher.has_work):
            while due and due[0][0] <= now and len(batcher.scheduler.waiting) < slots:
                at, prompt, n = due.pop(0)
                requests.append((at, batcher.submit(prompt, greedy(n))))
        if batcher.has_work:
            batcher.step()
        elif due:
            sleep(max(0, due[0][0] - (perf_counter() - started)))
    seconds = perf_counter() - started
    latencies = [r.token_times[-1] - started - at for at, r in requests]
    return seconds, latencies, [r.token_ids for _, r in requests]


MODES = {"static": run_static, "compacting": run_compacting, "continuous": run_continuous}


def main():
    options = parser(__doc__)
    options.add_argument("--slots", type=int, nargs="+", default=[2, 4, 8])
    options.add_argument("--prompt-tokens", type=int, default=32)
    options.add_argument("--arrivals", type=float, help="mean requests per second")
    options.add_argument("--seed", type=int, default=0, help="for the moments of arrival")
    args = options.parse_args()
    if args.repeats < 1 or min(args.slots) < 1 or (args.arrivals or 1) <= 0:
        options.error("repeats, slots and arrivals must be above 0")
    engine = load_engine(args)
    prompts = make_prompts(engine, len(OUTPUT_LENGTHS), args.prompt_tokens)

    times = None
    if args.arrivals:
        rng, times = random.Random(args.seed), [0.0]
        while len(times) < len(prompts):
            times.append(times[-1] + rng.expovariate(args.arrivals))
        modes = {
            name: lambda e, p, s, gated=name == "gated": run_arrivals(e, p, s, times, gated)
            for name in ("gated", "continuous")
        }
        combinations = [(mode, slots) for slots in args.slots for mode in modes]
    else:
        modes = {"serial": run_serial, **MODES}
        combinations = [("serial", 1)] + [(m, s) for s in args.slots if s > 1 for m in MODES]

    # Go through every combination once per repeat, so a change in machine speed is shared.
    runs = {combination: [] for combination in combinations}
    for number in range(args.repeats):
        # In turn from the front and from the back, so that nobody is always the first.
        for mode, slots in combinations[:: 1 if number % 2 == 0 else -1]:
            runs[mode, slots].append(modes[mode](engine, prompts, slots))

    baseline = combinations[0]
    expected = runs[baseline][0][2]
    print("| Slots | Batching | Tokens/s [95% CI] | Mean latency s | Speed against first row |")
    print("|---:|---|---:|---:|---:|")
    rows = []
    for (mode, slots), results in runs.items():
        if any(r[2] != expected for r in results):
            raise ValueError("batching changed the output")
        seconds = [r[0] for r in results]
        row = {
            "slots": slots,
            "batching": mode,
            "tokens_per_s": summarize([sum(OUTPUT_LENGTHS) / s for s in seconds]),
            "mean_latency_s": summarize([mean(r[1]) for r in results]),
            "max_latency_s": summarize([max(r[1]) for r in results]),
            "speed_against_baseline": ratio([r[0] for r in runs[baseline]], seconds),
            "seconds": seconds,
        }
        # The two steps between static and continuous batching, each measured in pairs.
        for name, other in (("static", "static"), ("compacting", "compacting"), ("gated", "gated")):
            if (other, slots) in runs and other != mode:
                row[f"speed_against_{name}"] = ratio([r[0] for r in runs[other, slots]], seconds)
                row[f"latency_against_{name}"] = ratio(
                    [mean(r[1]) for r in results], [mean(r[1]) for r in runs[other, slots]]
                )
        rows.append(row)
        print(
            f"| {slots} | {mode} | {show(row['tokens_per_s'])} | {show(row['mean_latency_s'], 2)} "
            f"| {show(row['speed_against_baseline'], 2)}x |",
            flush=True,
        )
    save(
        args,
        engine,
        prompt_tokens=args.prompt_tokens,
        output_lengths=OUTPUT_LENGTHS,
        arrivals_per_s=args.arrivals,
        arrival_times_s=times,
        seed=args.seed,
        rows=rows,
    )


if __name__ == "__main__":
    main()
