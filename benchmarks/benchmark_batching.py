"""Measure throughput when the same eight requests run in batches of different sizes.

    python benchmarks/benchmark_batching.py --output results/batching_cpu.json

"equal" gives every request the same output length. "mixed" gives them different lengths
with the same total, which shows how much a static batch wastes on finished requests.
"""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine

FILLER = "The river turned the mill, and the mill turned grain into flour for the village. "
OUTPUT_LENGTHS = {"equal": [8] * 8, "mixed": [2, 14, 4, 12, 6, 10, 2, 14]}


def run(engine, prompts, limits, batch_size):
    """Return the wall time, the share of row steps that produced a token, and the output."""
    params = [SamplingParams(temperature=0, max_new_tokens=n) for n in limits]
    outputs, row_steps = [], 0
    started = perf_counter()
    for i in range(0, len(prompts), batch_size):
        outputs += engine.generator.generate_batch(
            prompts[i : i + batch_size], params[i : i + batch_size]
        )
        row_steps += batch_size * max(limits[i : i + batch_size])
    return perf_counter() - started, sum(limits) / row_steps, [o.token_ids for o in outputs]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
    engine = InferenceEngine.from_config(config)
    # Fixed output lengths keep runs comparable, so end tokens are ignored.
    engine.generator.eos_token_ids = set()
    text_ids = engine.tokenizer.encode(FILLER * (args.prompt_tokens // 8 + 2))
    prompts = [text_ids[i : i + args.prompt_tokens] for i in range(8)]
    assert all(len(p) == args.prompt_tokens for p in prompts), "filler text is too short"
    run(engine, prompts[:2], [4, 4], 2)  # Warm up.

    # Go through every combination once per repeat, so a change in machine speed is shared.
    combinations = [(w, b) for w in OUTPUT_LENGTHS for b in args.batch_sizes]
    runs = {combination: [] for combination in combinations}
    for _ in range(args.repeats):
        for workload, batch_size in combinations:
            limits = OUTPUT_LENGTHS[workload]
            runs[workload, batch_size].append(run(engine, prompts, limits, batch_size))

    print("| Output lengths | Batch size | Tokens/s | Speedup | Useful row steps |")
    print("|---|---:|---:|---:|---:|")
    rows = []
    for workload, batch_size in combinations:
        results = runs[workload, batch_size]
        rate = sum(OUTPUT_LENGTHS[workload]) / median(r[0] for r in results)
        if batch_size == args.batch_sizes[0]:
            base_rate, base_output = rate, results[0][2]
        rows.append(
            {
                "output_lengths": workload,
                "batch_size": batch_size,
                "tokens_per_s": rate,
                "speedup": rate / base_rate,
                "useful_row_steps": results[0][1],
                "seconds": [r[0] for r in results],
                "same_output": results[0][2] == base_output,
            }
        )
        print(
            f"| {workload} | {batch_size} | {rate:.1f} | {rate / base_rate:.1f}x "
            f"| {results[0][1]:.0%} |"
        )
        if results[0][2] != base_output:
            print(f"WARNING: output at batch size {batch_size} differs from the first size")

    if args.output:
        report = {
            "model": config.model.name,
            "device": str(engine.model.device),
            "dtype": str(engine.model.dtype),
            "processor": platform.processor(),
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
            "prompt_tokens": args.prompt_tokens,
            "repeats": args.repeats,
            "rows": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
