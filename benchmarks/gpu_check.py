"""Check and measure Kvern on an NVIDIA GPU, one model at a time. Takes a few minutes.

    python benchmarks/gpu_check.py

Writes results/gpu/check.json with, for each number format:

correctness  Largest difference to the CPU's FP32 scores, and how many greedy tokens agree.
sampling     Speed of whole steps when tokens are chosen on the GPU and on the CPU.
decode       Time per step for several batch and context sizes, and the share of the KV cache.
memory       Weights, KV cache and the peak, and what happens when the cache cannot fit.

FP16 and BF16 may pick another token when two are almost equally likely, so a disagreement is
reported and is not a failure. Scores that are not finite are. The script ends with 1 then.
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
from benchmark_precision import weight_bytes
from benchmark_step import measure_steps
from common import finish_work, greedy, make_batcher, make_prompts
from environment import describe
from statistics_tools import ratio, show, summarize

from kvern import EngineConfig, InferenceEngine, SamplingParams
from kvern.generation.generator import StaticGenerator

RANDOM = SamplingParams(temperature=0.7, top_k=50, top_p=0.9, seed=0, max_new_tokens=32)


def peak(device) -> int | None:
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def load(base: EngineConfig, device: str, dtype: str) -> InferenceEngine:
    model = base.model.model_copy(update={"device": device, "dtype": dtype})
    return InferenceEngine.from_config(base.model_copy(update={"model": model}))


def release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def answers(engine, prompts, new_tokens) -> tuple[torch.Tensor, list[list[int]]]:
    executor = engine.batcher.executor
    logits = torch.cat([executor.run([p]).float().cpu() for p in prompts])
    generator = StaticGenerator(executor)
    return logits, [generator.generate(p, greedy(new_tokens)).token_ids for p in prompts]


def agreement(tokens, reference) -> list[int]:
    """How many tokens agree before the first difference, for each prompt."""
    return [
        next((i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b), len(x))
        for x, y in zip(tokens, reference, strict=True)
    ]


def compare_sampling(engine, prompts, params, repeats) -> dict:
    seconds = {"host": [], "device": []}
    for number in range(repeats + 1):
        for place in ("host", "device") if number % 2 else ("device", "host"):
            batcher = make_batcher(engine, len(prompts), blocks=128, sampling=place)
            for prompt in prompts:
                batcher.submit(prompt, params)
            started = perf_counter()
            batcher.run()
            finish_work(engine)
            if number:  # The first round warms up.
                seconds[place].append(perf_counter() - started)
    tokens = len(prompts) * params.max_new_tokens
    return {
        "rows": len(prompts),
        "temperature": params.temperature,
        **{f"{k}_tokens_per_s": summarize([tokens / s for s in v]) for k, v in seconds.items()},
        "device_against_host": ratio(seconds["host"], seconds["device"]),
    }


def check_format(engine, args, prompts, reference) -> dict:
    device = engine.model.device
    logits, tokens = answers(engine, prompts, args.new_tokens)
    row = {
        **describe(engine),
        "finite": bool(torch.isfinite(logits).all()),
        "max_logit_difference": (logits - reference[0]).abs().max().item(),
        "agreeing_tokens": agreement(tokens, reference[1]),
        "of_tokens": args.new_tokens,
    }
    print(f"  finite: {row['finite']}, largest difference: {row['max_logit_difference']:.4f}")
    print(f"  greedy tokens agreeing with FP32 on the CPU: {row['agreeing_tokens']}")
    row["sampling"] = []
    for rows in args.rows:
        for params in (greedy(32), RANDOM):
            batch = (prompts * rows)[:rows]
            result = compare_sampling(engine, batch, params, args.repeats)
            row["sampling"].append(result)
            speeds = [show(result[f"{k}_tokens_per_s"]) for k in ("host", "device")]
            print(
                f"  {rows} rows, temperature {params.temperature}: {speeds[0]} tokens/s sampling "
                f"on the CPU, {speeds[1]} on the device",
                flush=True,
            )
    row["decode"] = []
    for rows in args.rows:
        for context in args.contexts:
            whole, exchange, _ = measure_steps(engine, rows, context, args.repeats + 1)
            result = {
                "rows": rows,
                "context": context,
                "step_ms": summarize([1000 * s for s in whole]),
                "cache_ms": summarize([1000 * s for s in exchange]),
            }
            row["decode"].append(result)
            print(
                f"  {rows} rows, context {context}: step {show(result['step_ms'])} ms, "
                f"KV cache {show(result['cache_ms'])} ms",
                flush=True,
            )
    row["memory"] = {
        "weight_bytes": weight_bytes(engine.model),
        "kv_cache_bytes": engine.cache.num_blocks * engine.cache.block_bytes,
        "peak_bytes": peak(device),
    }
    return row


def oversized_cache(base, device, dtype) -> str:
    """Ask for far more cache than fits. This must be refused with a clear message."""
    cache = base.cache.model_copy(update={"memory_budget_mb": 64 * 1024})
    try:
        load(base.model_copy(update={"cache": cache}), device, dtype)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return "accepted"


def main():
    options = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    options.add_argument("--config", default="configs/rtx2050.yaml")
    options.add_argument("--device", default="cuda", help="cpu only tests this script")
    options.add_argument("--dtypes", nargs="+", default=["float16", "bfloat16"])
    options.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8])
    options.add_argument("--contexts", type=int, nargs="+", default=[128, 1024])
    options.add_argument("--new-tokens", type=int, default=32)
    options.add_argument("--repeats", type=int, default=7)
    options.add_argument("--output", type=Path, default=Path("results/gpu/check.json"))
    args = options.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("PyTorch finds no usable GPU. See docs/gpu_setup.md, or run: tasks.py check")
    base = EngineConfig.from_yaml(args.config)
    print("Reference: FP32 on the CPU")
    engine = load(base, "cpu", "float32")
    prompts = make_prompts(engine, 3, 48)
    reference = answers(engine, prompts, args.new_tokens)
    del engine
    release()
    formats = []
    for dtype in args.dtypes:
        print(f"{dtype} on {args.device}", flush=True)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        engine = load(base, args.device, dtype)
        formats.append(check_format(engine, args, prompts, reference))
        del engine
        release()
    refusal = oversized_cache(base, args.device, args.dtypes[0])
    print("A cache of 64 GB:", refusal.splitlines()[0])
    release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"repeats": args.repeats, "formats": formats, "oversized_cache": refusal}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("Saved", args.output)
    if not all(row["finite"] for row in formats):
        sys.exit("Some scores are not finite. Try --dtypes bfloat16 and report this.")


if __name__ == "__main__":
    main()
