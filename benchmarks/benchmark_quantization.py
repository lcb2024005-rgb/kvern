"""Compare FP32, INT8 and packed INT4 decoder weights during greedy CPU generation.

    python benchmarks/benchmark_quantization.py --checkpoint path/to/local/qwen --output run.json

Every projection multiplies in FP32. The timed runs include unpacking weights on demand.
"""

import argparse
import gc
import json
import platform
from pathlib import Path

import torch
from benchmark_precision import measure
from common import make_prompts

from kvern import EngineConfig, InferenceEngine
from kvern.experiments.packed_linear import model_storage, pack_decoder


def compare(config, prompt_tokens, new_tokens, repeats):
    """Start each format from the original weights, keeping one model at a time."""
    rows = []
    for name, bits in (("FP32", None), ("INT8", 8), ("INT4", 4)):
        engine = InferenceEngine.from_config(config)
        if bits is None:
            [prompt] = make_prompts(engine, 1, prompt_tokens)
        else:
            pack_decoder(engine.model, bits)
        row, logits, tokens = measure(engine, prompt, new_tokens, repeats)
        row.update(model_storage(engine.model))
        if bits is None:
            reference_logits, reference_tokens = logits, tokens
            baseline_bytes = row["model_bytes"]
        error = (logits - reference_logits).double()
        norm = reference_logits.double().norm().item()
        pairs = list(zip(tokens, reference_tokens, strict=True))
        row.update(
            weight_format=name,
            model_bytes_over_fp32=row["model_bytes"] / baseline_bytes,
            first_logit_max_abs_error=error.abs().max().item(),
            first_logit_relative_l2_error=error.norm().item() / norm if norm else None,
            token_ids=tokens,
            matching_prefix=next((i for i, (a, b) in enumerate(pairs) if a != b), len(tokens)),
            matching_positions=sum(a == b for a, b in pairs),
        )
        rows.append(row)
        del engine
        gc.collect()
        print(
            f"| {name} | {row['model_bytes']:,} | {row['first_logit_max_abs_error']:.5g} "
            f"| {row['matching_prefix']}/{new_tokens} | {row['output_tokens_per_s']:.2f} |",
            flush=True,
        )
    return {
        "model": Path(config.model.name).name,
        "device": "cpu",
        "compute_dtype": "torch.float32",
        "scope": "Decoder linear weights only, restored per call before FP32 multiplication",
        "torch": torch.__version__,
        "processor": platform.processor(),
        "threads": torch.get_num_threads(),
        "repeats": repeats,
        "prompt_tokens": prompt_tokens,
        "prompt_ids": prompt,
        "new_tokens": new_tokens,
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="local Qwen directory")
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.checkpoint.is_dir():
        parser.error("--checkpoint must be an existing local directory")
    if not 1 <= args.prompt_tokens <= 1024 or not 2 <= args.new_tokens <= 256:
        parser.error("use 1 to 1024 prompt tokens and 2 to 256 new tokens")
    if not 1 <= args.repeats <= 10:
        parser.error("use 1 to 10 repeats")
    config = EngineConfig(
        model={"name": str(args.checkpoint.resolve()), "device": "cpu", "dtype": "float32"},
        # The precision benchmark uses a fresh, right-sized static cache for each run.
        cache={"memory_budget_mb": 4, "block_size": 1, "prefix_caching": False},
    )
    print("| Weights | Model bytes | Max logit error | Matching prefix | Output tokens/s |")
    print("|---|---:|---:|---:|---:|")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = compare(config, args.prompt_tokens, args.new_tokens, args.repeats)
    finally:
        torch.set_num_threads(threads)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
