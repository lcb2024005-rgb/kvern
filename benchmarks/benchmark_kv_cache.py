"""Compare cached and uncached greedy decoding at several prompt lengths.

python benchmarks/benchmark_kv_cache.py --output results/kv_cache_cpu.json
"""

import argparse
import json
import platform
from pathlib import Path
from statistics import median

import torch

from kvern.config import EngineConfig, SamplingParams
from kvern.engine import InferenceEngine

FILLER = "The river turned the mill, and the mill turned grain into flour for the village. "


def summarize(runs):
    tpot = median(second for run in runs for second in run.decode_step_s)
    return {
        "ttft_ms": 1000 * median(run.ttft_s for run in runs),
        "tpot_ms": 1000 * tpot,
        "decode_tokens_per_s": 1 / tpot,
        "kv_cache_mib": runs[0].kv_cache_bytes / 2**20,
    }


def compare(engine, prompt_ids, new_tokens, repeats):
    """Alternate the two modes, so a change in machine speed affects both equally."""
    params = SamplingParams(temperature=0, max_new_tokens=new_tokens)
    runs = {False: [], True: []}
    for _ in range(repeats):
        for use_cache in (False, True):
            runs[use_cache].append(engine.generator.generate(prompt_ids, params, use_cache))
    same_output = runs[False][0].token_ids == runs[True][0].token_ids
    return summarize(runs[False]), summarize(runs[True]), same_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--new-tokens", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
    engine = InferenceEngine.from_config(config)
    # A fixed number of steps keeps runs comparable, so end tokens are ignored.
    engine.generator.eos_token_ids = set()
    text_ids = engine.tokenizer.encode(FILLER * (max(args.prompt_lengths) // 8))
    engine.generator.generate(text_ids[:32], SamplingParams(temperature=0, max_new_tokens=8))

    print("| Prompt | Cache | TTFT ms | TPOT ms | Decode tok/s | KV cache MiB | Decode speedup |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    rows = []
    for length in args.prompt_lengths:
        prompt_ids = text_ids[:length]
        assert len(prompt_ids) == length, "filler text is too short for this prompt length"
        off, on, same = compare(engine, prompt_ids, args.new_tokens, args.repeats)
        speedup = off["tpot_ms"] / on["tpot_ms"]
        rows.append(
            {
                "prompt_tokens": length,
                "uncached": off,
                "cached": on,
                "same_output": same,
                "decode_speedup": speedup,
            }
        )
        for name, row, gain in (("off", off, "1.0x"), ("on", on, f"{speedup:.1f}x")):
            print(
                f"| {length} | {name} | {row['ttft_ms']:.0f} | {row['tpot_ms']:.0f} | "
                f"{row['decode_tokens_per_s']:.1f} | {row['kv_cache_mib']:.1f} | {gain} |",
                flush=True,
            )
        if not same:
            print(f"WARNING: cached and uncached output differ at prompt length {length}")

    if args.output:
        report = {
            "model": config.model.name,
            "device": str(engine.model.device),
            "dtype": str(engine.model.dtype),
            "processor": platform.processor(),
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
            "new_tokens": args.new_tokens,
            "repeats": args.repeats,
            "rows": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
