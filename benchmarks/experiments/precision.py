"""Compare storage and projection error on one CPU. --qwen requires cached weights."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from kvern.experiments.quantization import quantize_rows

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
KEY = "model.layers.0.self_attn.q_proj.weight"


def qwen_inputs():
    """Read only one projection, one RMSNorm vector and 32 embedding rows."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    path = hf_hub_download(MODEL, "model.safetensors", revision=REVISION, local_files_only=True)
    with safe_open(path, framework="pt", device="cpu") as weights:
        x = weights.get_slice("model.embed_tokens.weight")[:32].float()
        norm = weights.get_tensor("model.layers.0.input_layernorm.weight").float()
        x = F.rms_norm(x, (x.size(1),), norm, eps=1e-6)
        return weights.get_tensor(KEY).float(), x


def compare(weight, x):
    reference = F.linear(x, weight)
    rows = []

    def record(name, nbytes, restored):
        error = F.linear(x, restored) - reference
        rows.append(
            {
                "format": name,
                "stored_bytes": nbytes,
                "relative_l2_error": (error.norm() / reference.norm()).item(),
            }
        )

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        stored = weight.to(dtype)
        record(str(dtype), stored.nbytes, stored.float())

    for bits in (8, 4):
        packed = quantize_rows(weight, bits)
        record(f"int{bits}", packed.nbytes, packed.dequantize())
    return rows


def copy_bandwidth():
    """Count both a read and a write for each byte copied."""
    source = torch.ones(32 * 1024 * 1024, dtype=torch.uint8)
    dest = torch.empty_like(source)
    dest.copy_(source)  # Touch pages before timing.
    seconds = []
    for _ in range(9):
        start = perf_counter()
        dest.copy_(source)
        seconds.append(perf_counter() - start)
    return {
        "buffer_bytes": source.nbytes,
        "seconds": seconds,
        "median_effective_GB_per_s": 2 * source.nbytes / median(seconds) / 1e9,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.qwen:
        weight, x = qwen_inputs()
        source = {
            "model": MODEL,
            "revision": REVISION,
            "weight": KEY,
            "original_dtype": "bfloat16",
            "inputs": "layer 0 RMSNorm applied to token IDs 0 through 31",
        }
    else:
        rng = torch.Generator().manual_seed(42)
        weight = torch.randn(896, 896, generator=rng)
        x = torch.randn(32, 896, generator=rng)
        source = {"fixture": "standard normal FP32 weights and inputs", "seed": 42}

    report = {
        "source": source,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "weight_shape": list(weight.shape),
        "input_shape": list(x.shape),
        "operation": "FP32 linear projection without bias after restoring weights",
        "rows": compare(weight, x),
        "copy_bandwidth": copy_bandwidth(),
    }
    output = json.dumps(report, indent=2)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
