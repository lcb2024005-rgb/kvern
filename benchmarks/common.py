"""What the benchmarks share: options, prompts of an exact length, and saved reports."""

import argparse
import json
from pathlib import Path

import torch
from environment import background_load, describe

from kvern import EngineConfig, InferenceEngine, SamplingParams
from kvern.cache.kv_cache import KVCache
from kvern.config import SchedulerConfig
from kvern.runtime.memory import gpu_memory
from kvern.scheduler.batching import ContinuousBatcher

FILLER = "The river turned the mill, and the mill turned grain into flour for the village. "


def parser(description: str) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    result.add_argument("--config", help="YAML file, for example configs/cpu.yaml")
    result.add_argument("--repeats", type=int, default=5)
    result.add_argument("--output", type=Path, help="save the numbers as JSON")
    return result


def load_engine(args) -> InferenceEngine:
    config = EngineConfig.from_yaml(args.config) if args.config else EngineConfig()
    engine = InferenceEngine.from_config(config)
    engine.generate("Warm up.", greedy(4))
    args.background_load_before = background_load()
    return engine


def greedy(max_new_tokens: int) -> SamplingParams:
    return SamplingParams(temperature=0, max_new_tokens=max_new_tokens)


def make_prompts(engine, count: int, tokens: int) -> list[list[int]]:
    """Different prompts of exactly this many tokens."""
    text = engine.tokenizer.encode(FILLER * (tokens // 8 + count // 8 + 2))
    prompts = [text[i : i + tokens] for i in range(count)]
    assert all(len(prompt) == tokens for prompt in prompts), "filler text is too short"
    return prompts


def make_batcher(
    engine, slots: int, prefix_caching: bool = False, blocks: int = 512, **scheduler
) -> ContinuousBatcher:
    """A batcher with an empty cache, and without end tokens, so output lengths are fixed."""
    model = engine.model
    cache = KVCache(model.config, blocks, 16, model.dtype, model.device, prefix_caching)
    return ContinuousBatcher(
        engine.batcher.executor,
        cache,
        config=SchedulerConfig(max_active_requests=slots, **scheduler),
    )


def finish_work(engine) -> None:
    """Wait until the GPU has done everything it was asked to. A CPU always has."""
    if engine.model.device.type == "cuda":
        torch.cuda.synchronize(engine.model.device)


def save(args, engine, **results) -> None:
    if not args.output:
        return
    # The model and versions stay at the top level, where older reports have them.
    report = {
        **describe(engine),
        "background_load_before": getattr(args, "background_load_before", None),
        "repeats": args.repeats,
        "gpu_memory": gpu_memory(engine.model.device),
        **results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
