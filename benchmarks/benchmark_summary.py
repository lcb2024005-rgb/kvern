"""Compare six greedy decoding paths on the same local Qwen checkpoint.

    python benchmarks/benchmark_summary.py --config configs/cpu.yaml --output results/summary.json

Each run generates 32 tokens for each of two 32-token prompts. The first two modes process
them one at a time. The others use one batch. TTFT starts at each request's submission.
TPOT averages its 31 subsequent intervals. Throughput includes prefill for both prompts.
Peak VRAM counts PyTorch tensor allocations, including the current model, on CUDA only.
"""

import gc
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from common import FILLER, greedy, parser
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

from kvern.cache.kv_cache import KVCache
from kvern.config import EngineConfig, SchedulerConfig
from kvern.generation.generator import StaticGenerator
from kvern.models.executor import ModelExecutor
from kvern.models.loader import load_model, load_tokenizer
from kvern.scheduler.batching import ContinuousBatcher

PROMPT = OUTPUT = 32
BLOCK = 16
COUNT = 2


def prompts_for(model_config):
    tokens = load_tokenizer(model_config).encode(FILLER * 4, add_special_tokens=False)
    prompts = [tokens[:BLOCK] + tokens[BLOCK + i : PROMPT + i] for i in range(COUNT)]
    if any(len(p) != PROMPT for p in prompts) or prompts[0] == prompts[1]:
        raise ValueError("need two distinct 32-token prompts")
    return prompts


def run_kvern(generate):
    results = generate()
    return (
        [r.token_ids for r in results],
        [r.ttft_s for r in results],
        [r.tpot_s for r in results],
        [r.cached_prompt_tokens for r in results],
    )


def run_hf(model, prompts):
    # All rows have equal length. Prefill once, then forward one token per row.
    times = [perf_counter()]
    ids = torch.tensor(prompts, device=model.device)
    cache, steps = None, []
    for _ in range(OUTPUT):
        result = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
        cache = result.cache
        if cache is None:
            raise RuntimeError("the reference did not return a KV cache")
        logits = result.logits[:, -1].float().cpu()  # Also waits for the GPU.
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite reference logits")
        next_ids = logits.argmax(dim=-1)
        steps.append(next_ids.tolist())
        times.append(perf_counter())
        ids = next_ids[:, None].to(model.device)
    outputs = list(map(list, zip(*steps, strict=True)))
    first, *decode = [end - start for start, end in pairwise(times)]
    return outputs, [first] * COUNT, [sum(decode) / len(decode)] * COUNT, [0] * COUNT


@torch.inference_mode()
def measure(name, generate, device, repeats, expected=None, *, hot=False):
    """Warm up once per mode. Verify every result before reporting any rate."""
    cuda = device.type == "cuda" and bool(torch.version.cuda) and not torch.version.hip
    runs = []
    for index in range(repeats + 1):
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        outputs, first, decode, reused = generate()
        if cuda:
            torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        if len(outputs) != COUNT or any(len(row) != OUTPUT for row in outputs):
            raise ValueError(f"{name} did not generate exactly {COUNT} x {OUTPUT} tokens")
        if expected is None:
            expected = [row.copy() for row in outputs]
        if outputs != expected:
            raise ValueError(f"{name} produced different greedy tokens in run {index}")
        if reused != [BLOCK if hot and index else 0] * COUNT:
            raise ValueError(f"{name} had unexpected prefix reuse in run {index}")
        if (
            len(first) != COUNT
            or len(decode) != COUNT
            or any(t is None or not math.isfinite(t) or t <= 0 for t in (seconds, *first, *decode))
        ):
            raise ValueError(f"{name} had invalid timings")
        if not index:
            continue
        runs.append(
            {
                "seconds": seconds,
                "ttft_ms": [t * 1000 for t in first],
                "tpot_ms": [t * 1000 for t in decode],
                "cached_prompt_tokens": reused,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            }
        )
    peak = max(r["peak_vram_bytes"] for r in runs) if cuda else None
    row = {
        "mode": name,
        "ttft_ms": median(t for r in runs for t in r["ttft_ms"]),
        "tpot_ms": median(t for r in runs for t in r["tpot_ms"]),
        "tokens_per_s": COUNT * OUTPUT * repeats / sum(r["seconds"] for r in runs),
        "peak_vram_bytes": peak,
        "runs": runs,
    }
    memory = "-" if peak is None else f"{peak / 2**20:.1f}"
    print(
        f"| {name} | {row['ttft_ms']:.2f} | {row['tpot_ms']:.2f} "
        f"| {row['tokens_per_s']:.2f} | {memory} |",
        flush=True,
    )
    return row, expected


def kvern_rows(config, prompts, repeats):
    # No server cache or full InferenceEngine. Allocate only four blocks per request.
    model = load_model(config.model)
    executor = ModelExecutor(model, config.scheduler.max_sequence_length)
    generator = StaticGenerator(executor)
    params = greedy(OUTPUT)
    rows, expected = [], None
    for name, cached, batch in [
        ("Uncached", False, False),
        ("KV-cached", True, False),
        ("Static batching", True, True),
    ]:

        def generate(batch=batch, cached=cached):
            if batch:
                return generator.generate_batch(prompts, [params] * COUNT)
            return [generator.generate(p, params, use_cache=cached) for p in prompts]

        row, expected = measure(
            name, lambda g=generate: run_kvern(g), model.device, repeats, expected
        )
        rows.append(row)

    for name, hot in [("Continuous batching", False), ("Optimized Kvern (hot prefix)", True)]:
        blocks = COUNT * ((PROMPT + OUTPUT + BLOCK - 1) // BLOCK)
        cache = KVCache(model.config, blocks, BLOCK, model.dtype, model.device, prefix_caching=hot)
        batcher = ContinuousBatcher(
            executor, cache, config=SchedulerConfig(max_active_requests=COUNT)
        )

        def continuous(batcher=batcher):
            requests = [batcher.submit(p, params) for p in prompts]
            batcher.run()
            return [r.result() for r in requests]

        row, _ = measure(
            name, lambda g=continuous: run_kvern(g), model.device, repeats, expected, hot=hot
        )
        rows.append(row)
    return rows, expected, model.device, model.dtype


def main(argv=None):
    options = parser(__doc__)
    args = options.parse_args(argv)
    if args.repeats < 1:
        options.error("--repeats must be positive")
    config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
    name = config.model.name
    folder = Path(name)
    if not folder.is_dir():
        folder = Path(
            snapshot_download(name, revision=config.model.revision, local_files_only=True)
        )
    # Resolve the checkpoint once, including when the configured revision is a moving branch.
    local = config.model.model_copy(update={"name": str(folder)})
    config = config.model_copy(update={"model": local})
    prompts = prompts_for(local)
    print("| Mode | TTFT ms | TPOT ms | Output tokens/s | Peak VRAM MiB |")
    print("|---|---:|---:|---:|---:|")
    rows, expected, device, dtype = kvern_rows(config, prompts, args.repeats)
    # Only ordinary numbers, token lists and device metadata leave kvern_rows().
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reference = (
        AutoModelForCausalLM.from_pretrained(
            folder, dtype=dtype, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    row, _ = measure(
        "Hugging Face (cached)", lambda: run_hf(reference, prompts), device, args.repeats, expected
    )
    rows.append(row)
    if args.output:
        report = {
            "model": name,
            "device": str(device),
            "dtype": str(dtype),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "prompt_tokens": PROMPT,
            "new_tokens": OUTPUT,
            "requests_per_run": COUNT,
            "warmups_per_mode": 1,
            "repeats": args.repeats,
            "greedy_tokens_match": True,
            "rows": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
