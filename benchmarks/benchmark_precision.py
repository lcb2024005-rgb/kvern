"""Compare actual greedy generation in FP32 and FP16, one model at a time.

    python benchmarks/benchmark_precision.py --output results/precision_cpu.json

Fixed token counts, including after EOS. Timings exclude model loading and tokenization.
Parameter and cache sizes do not include scratch tensors or allocator overhead.
"""

import gc
import json
import platform
from statistics import median
from time import perf_counter

import torch
from common import greedy, make_prompts, parser

from kvern import EngineConfig, InferenceEngine
from kvern.generation.generator import StaticGenerator
from kvern.runtime.memory import gpu_memory


def weight_bytes(model):
    """Tied embeddings and output heads can be separate parameters over one storage."""
    storages = {}
    for parameter in model.parameters():
        storage = parameter.untyped_storage()
        storages[parameter.device, storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def measure(engine, prompt, count, repeats):
    """Time fresh caches on the same prompt. Keep only CPU results between models."""
    executor = engine.batcher.executor
    generator = StaticGenerator(executor)
    device = engine.model.device
    params = greedy(count)
    generator.generate(prompt, greedy(2))
    logits = executor.run([prompt]).detach().float().cpu()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite first-token logits")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    durations, runs = [], []
    for _ in range(repeats):
        start = perf_counter()
        result = generator.generate(prompt, params)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        durations.append(perf_counter() - start)
        runs.append(result)
    tokens = runs[0].token_ids
    if len(tokens) != count or any(r.token_ids != tokens for r in runs):
        raise ValueError("Unexpected length or nonrepeatable greedy decoding")
    return (
        {
            "dtype": str(engine.model.dtype),
            "device": str(device),
            "parameter_bytes": weight_bytes(engine.model),
            "kv_cache_bytes": runs[0].kv_cache_bytes,
            "gpu_memory": gpu_memory(device),
            "ttft_ms": 1000 * median(r.ttft_s for r in runs),
            "decode_ms_per_token": 1000 * median(r.tpot_s for r in runs),
            "output_tokens_per_s": count / median(durations),
            "seconds": durations,
        },
        logits,
        tokens,
    )


def main():
    options = parser(__doc__)
    options.add_argument("--prompt-tokens", type=int, default=32)
    options.add_argument("--new-tokens", type=int, default=16)
    args = options.parse_args()
    if args.repeats < 1 or args.prompt_tokens < 1 or args.new_tokens < 2:
        options.error("use positive repeats and prompt length, and at least two new tokens")
    config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
    rows = []
    prompt = None
    for dtype in ("float32", "float16"):
        model = config.model.model_copy(update={"dtype": dtype})
        engine = InferenceEngine.from_config(config.model_copy(update={"model": model}))
        if prompt is None:
            [prompt] = make_prompts(engine, 1, args.prompt_tokens)
        row, logits, tokens = measure(engine, prompt, args.new_tokens, args.repeats)
        if not rows:
            reference_logits, reference_tokens = logits, tokens
        row["first_logit_max_abs_error"] = (logits - reference_logits).abs().max().item()
        row["matching_prefix"] = next(
            (i for i, (a, b) in enumerate(zip(tokens, reference_tokens, strict=True)) if a != b),
            len(tokens),
        )
        rows.append(row)
        print(dtype, row, flush=True)
        cuda = engine.model.device.type == "cuda"
        del engine
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    if args.output:
        data = dict(
            model=config.model.name,
            torch=torch.__version__,
            processor=platform.processor(),
            threads=torch.get_num_threads(),
            repeats=args.repeats,
            prompt_tokens=args.prompt_tokens,
            new_tokens=args.new_tokens,
            rows=rows,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
