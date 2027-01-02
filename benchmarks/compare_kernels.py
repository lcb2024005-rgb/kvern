"""Compare two ways to store keys and values, and two ways to compute attention.

    python benchmarks/compare_kernels.py --output results/kernels_cpu.json

These are single-layer CPU experiments with random FP32 inputs and no model weights.
The cache experiment repeats the same final decode step. Both stores are preallocated.
The attention experiment reads the full prompt. PyTorch chooses its own SDPA backend.
"""

import argparse
import json
import platform
from functools import partial
from pathlib import Path
from statistics import median
from timeit import Timer

import torch
from torch.nn import functional as F

from kvern.cache.kv_cache import KVCache
from kvern.experiments.attention import causal_attention
from kvern.models.qwen import QwenConfig

ROWS, HEADS, DIM, BLOCK = 2, 2, 64, 16
SEED = 43
# Whole blocks leave no padding. The largest eager score matrix takes 16 MiB.
LENGTHS = (16, 32, 64, 128, 256, 512, 1024)


def cache_steps(q, k, v):
    """Make two calls that write the last token, check it and attend to the entire row."""
    rows, heads, length, dim = k.shape
    config = QwenConfig(
        vocab_size=2,
        hidden_size=heads * dim,
        intermediate_size=dim,
        num_layers=1,
        num_heads=heads,
        num_kv_heads=heads,
        max_context=length,
        rms_norm_eps=1e-6,
        rope_theta=10_000,
        tie_word_embeddings=False,
    )
    blocks = rows * (length // BLOCK)
    cache = KVCache(config, blocks, BLOCK, k.dtype, prefix_caching=False)
    # Hand out alternating blocks to the two rows. Neither prefix is one continuous run.
    pool = cache.allocator.allocate(blocks)
    order = [block for row in range(rows) for block in pool[row::rows]]
    cache.allocator.release(order[::-1])
    prefix = [1] * (length - 1)
    sequences = [cache.open(prefix, length) for _ in range(rows)]
    cache.view(sequences, [len(prefix)] * rows).update(0, k[:, :, :-1], v[:, :, :-1])
    for sequence in sequences:
        sequence.advance(prefix)
    # In Kvern the same block table is used by every layer of the step.
    view = cache.view(sequences, [1] * rows)
    query, new_k, new_v = (x[:, :, -1:] for x in (q, k, v))
    keys, values = k.clone(), v.clone()
    keys[:, :, -1:] = values[:, :, -1:] = torch.nan

    def contiguous():
        keys[:, :, -1:].copy_(new_k)
        values[:, :, -1:].copy_(new_v)
        good = new_k.isfinite().flatten(1).all(1) & new_v.isfinite().flatten(1).all(1)
        return keys, values, ~good

    def blocked():
        joined_k, joined_v = view.update(0, new_k, new_v)
        return joined_k, joined_v, view.damaged_rows()

    for update in (contiguous, blocked):
        expected = (k, v, torch.zeros(rows, dtype=torch.bool))
        torch.testing.assert_close(update(), expected, rtol=0, atol=0)

    def decode(update):
        past_k, past_v, _ = update()
        # The last query sees every key. A top-left causal mask would hide its prefix.
        return F.scaled_dot_product_attention(query, past_k, past_v)

    return partial(decode, contiguous), partial(decode, blocked)


def measure(first, second, repeats):
    """Check the answers, warm up and alternate which implementation goes first."""
    expected, actual = first(), second()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    error = (actual - expected).abs().max().item()
    timers = [Timer(first), Timer(second)]
    # Batch short calls so that clock resolution matters little. Aim for 10 ms per sample.
    counts = [max(1, min(512, round(0.01 / t.timeit(1)))) for t in timers]
    samples = [[], []]
    for index in range(repeats):
        for i in (0, 1) if index % 2 == 0 else (1, 0):
            elapsed = timers[i].timeit(counts[i])
            samples[i].append(1e6 * elapsed / counts[i])
    results = [
        {"median_us": median(times), "samples_us": times, "calls_per_sample": count}
        for times, count in zip(samples, counts, strict=True)
    ]
    return *results, error


@torch.inference_mode()
def compare(length, repeats):
    rng = torch.Generator().manual_seed(SEED)
    # Contiguous by token in memory, viewed as [rows, heads, tokens, head width].
    q, k, v = torch.randn(3, ROWS, length, HEADS, DIM, generator=rng).transpose(2, 3)
    direct, blocks, cache_error = measure(*cache_steps(q, k, v), repeats)
    eager, sdpa, attention_error = measure(
        partial(causal_attention, q, k, v, "manual"),
        partial(causal_attention, q, k, v, "sdpa"),
        repeats,
    )
    return {
        "tokens": length,
        "cache": {
            "contiguous": direct,
            "blocks": blocks,
            "max_abs_error": cache_error,
            "blocks_over_contiguous": blocks["median_us"] / direct["median_us"],
        },
        "attention": {
            "eager": eager,
            "sdpa": sdpa,
            "max_abs_error": attention_error,
            "eager_over_sdpa": eager["median_us"] / sdpa["median_us"],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--lengths", nargs="+", type=int, choices=LENGTHS, default=[32, 128, 512, 1024]
    )
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if len(args.lengths) != len(set(args.lengths)):
        parser.error("give each length once")
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats must be between 1 and 20")

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rows = [compare(length, args.repeats) for length in args.lengths]
    finally:
        torch.set_num_threads(threads)

    print(
        "| Tokens | Decode contiguous us | Decode blocks us | Prefill eager us | Prefill SDPA us |"
    )
    print("|---:|---:|---:|---:|---:|")
    for row in rows:
        cache, attention = row["cache"], row["attention"]
        print(
            f"| {row['tokens']} | {cache['contiguous']['median_us']:.1f} "
            f"| {cache['blocks']['median_us']:.1f} | {attention['eager']['median_us']:.1f} "
            f"| {attention['sdpa']['median_us']:.1f} |"
        )
    if args.output:
        report = {
            "device": "cpu",
            "dtype": "float32",
            "threads": 1,
            "torch": torch.__version__,
            "processor": platform.processor(),
            "seed": SEED,
            "repeats": args.repeats,
            "batch_size": ROWS,
            "heads": HEADS,
            "head_dim": DIM,
            "block_size": BLOCK,
            "cache_work": "One layer, last-token KV write, finite checks and full-row SDPA",
            "attention_work": "One layer, full causal prefill using the two lesson implementations",
            "rows": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
