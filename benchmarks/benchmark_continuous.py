"""Compare static and continuous batching on the same requests with the same slot count.

    python benchmarks/benchmark_continuous.py --output results/continuous_cpu.json

All requests are waiting at the start and want different output lengths. Static batching
runs them in groups that start and end together. Continuous batching refills each slot as
soon as its request finishes.
"""

import argparse
import json
import platform
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine
from kvern.scheduler.batching import ContinuousBatcher

FILLER = "The river turned the mill, and the mill turned grain into flour for the village. "
OUTPUT_LENGTHS = [4, 40, 8, 12, 32, 4, 6, 10, 4, 8, 36, 12]


def run_static(engine, prompts, params, slots):
    """Return total seconds, seconds until each request finished, and the output."""
    started = perf_counter()
    latencies, outputs = [], []
    for i in range(0, len(prompts), slots):
        group_started = perf_counter() - started
        for r in engine.generator.generate_batch(prompts[i : i + slots], params[i : i + slots]):
            # Counted when its own last token appeared, not when the group ended.
            latencies.append(group_started + r.ttft_s + sum(r.decode_step_s))
            outputs.append(r.token_ids)
    return perf_counter() - started, latencies, outputs


def run_continuous(engine, prompts, params, slots):
    started = perf_counter()
    batcher = ContinuousBatcher(engine.generator.executor, set(), slots)
    requests = [batcher.submit(p, s) for p, s in zip(prompts, params, strict=True)]
    batcher.run()
    seconds = perf_counter() - started
    latencies = [r.token_times[-1] - started for r in requests]
    return seconds, latencies, [r.token_ids for r in requests]


MODES = {"static": run_static, "continuous": run_continuous}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config")
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
    engine = InferenceEngine.from_config(config)
    # Fixed output lengths keep runs comparable, so end tokens are ignored.
    engine.generator.eos_token_ids = set()
    text_ids = engine.tokenizer.encode(FILLER * (args.prompt_tokens // 8 + 3))
    prompts = [text_ids[i : i + args.prompt_tokens] for i in range(len(OUTPUT_LENGTHS))]
    assert all(len(p) == args.prompt_tokens for p in prompts), "filler text is too short"
    params = [SamplingParams(temperature=0, max_new_tokens=n) for n in OUTPUT_LENGTHS]
    run_static(engine, prompts[:2], params[:1] * 2, 2)  # Warm up.

    # Alternate the modes, so a change in machine speed affects both.
    runs = {mode: [] for mode in MODES}
    for _ in range(args.repeats):
        for mode, run in MODES.items():
            runs[mode].append(run(engine, prompts, params, args.slots))

    print("| Batching | Total s | Tokens/s | Mean latency s | Median latency s |")
    print("|---|---:|---:|---:|---:|")
    rows = {}
    for mode, results in runs.items():
        seconds = median(r[0] for r in results)
        row = rows[mode] = {
            "seconds": seconds,
            "tokens_per_s": sum(OUTPUT_LENGTHS) / seconds,
            "mean_latency_s": median(mean(r[1]) for r in results),
            "median_latency_s": median(median(r[1]) for r in results),
            "all_seconds": [r[0] for r in results],
        }
        print(
            f"| {mode} | {seconds:.1f} | {row['tokens_per_s']:.1f} "
            f"| {row['mean_latency_s']:.1f} | {row['median_latency_s']:.1f} |"
        )
    same_output = runs["static"][0][2] == runs["continuous"][0][2]
    if not same_output:
        print("WARNING: static and continuous output differ")

    if args.output:
        report = {
            "model": config.model.name,
            "device": str(engine.model.device),
            "dtype": str(engine.model.dtype),
            "processor": platform.processor(),
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
            "slots": args.slots,
            "prompt_tokens": args.prompt_tokens,
            "output_lengths": OUTPUT_LENGTHS,
            "repeats": args.repeats,
            "same_output": same_output,
            "modes": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
