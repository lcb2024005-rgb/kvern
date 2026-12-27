"""Take one decode step apart: the whole step, the KV cache, and the choice of tokens.

    python benchmarks/benchmark_step.py --output results/step_cpu.json

The context is filled with random numbers, because only its size matters for the time. To compare
two versions of Kvern, point PYTHONPATH at the `src` folder of each and run them in turns.
"""

from statistics import median
from time import perf_counter

import torch
from common import finish_work, load_engine, parser, save
from statistics_tools import show, summarize

from kvern.cache.kv_cache import CacheView, KVCache
from kvern.config import SamplingParams
from kvern.generation.sampler import Sampler

SAMPLING = {
    "greedy": SamplingParams(temperature=0),
    "top_k=50, top_p=0.9": SamplingParams(temperature=0.7, top_k=50, top_p=0.9, seed=0),
    "top_p=0.9": SamplingParams(temperature=0.7, top_k=0, top_p=0.9, seed=0),
}


def measure_steps(engine, rows, context, steps):
    """Return seconds of whole steps, and of storing and joining keys and values in them."""
    model, block = engine.model, 16
    blocks = rows * (-(-(context + steps + 1) // block))
    cache = KVCache(model.config, blocks, block, model.dtype, model.device, prefix_caching=False)
    sequences = [cache.open([0] * context, context + steps + 1) for _ in range(rows)]
    for sequence in sequences:
        sequence.token_ids = [0] * context
        used = sequence.blocks[: context // block]
        cache.keys[:, used] = torch.randn_like(cache.keys[:, used])
        cache.values[:, used] = torch.randn_like(cache.values[:, used])
    in_cache, original = 0.0, CacheView.update

    def timed_update(self, *arguments):
        nonlocal in_cache
        finish_work(engine)
        started = perf_counter()
        result = original(self, *arguments)
        finish_work(engine)
        in_cache += perf_counter() - started
        return result

    whole, exchange = [], []
    for step in range(2 * steps):
        # Timing every layer makes a GPU wait, so whole steps are timed without it, in turns.
        inside = step % 2 == 1
        if inside:
            in_cache, CacheView.update = 0.0, timed_update
        started = perf_counter()
        try:
            engine.batcher.executor.run([[1]] * rows, cache, sequences)
        finally:
            CacheView.update = original
        seconds = perf_counter() - started
        for sequence in sequences:  # Stay at the same context size.
            sequence.token_ids = sequence.token_ids[:context]
        (exchange if inside else whole).append(in_cache if inside else seconds)
    joined = rows * cache.blocks_for(context + 1) * cache.block_bytes // model.config.num_layers
    return whole[1:], exchange[1:], joined


def measure_sampling(engine, rows, params, repeats):
    """Return seconds to choose one token for each row, one by one and all at once."""
    vocab = engine.model.config.vocab_size
    generator = torch.Generator().manual_seed(0)
    # Real scores are peaked: a few tokens hold most of the probability.
    logits = torch.randn(rows, vocab, generator=generator) * 2
    logits[:, :50] += 12
    on_device, times = logits.to(engine.model.device), {"host": [], "device": []}
    samplers = [Sampler(params) for _ in range(rows)]
    history = torch.zeros(1, 1, dtype=torch.long)
    try:
        from kvern.generation.device_sampler import choose_tokens
    except ImportError:  # Versions up to 1.0 do not have it.
        choose_tokens = None
    for _ in range(repeats + 1):
        started = perf_counter()
        copied = on_device.cpu()
        for row, sampler in enumerate(samplers):
            int(sampler.sample(copied[row : row + 1], history))
        times["host"].append(perf_counter() - started)
        if choose_tokens:
            started = perf_counter()
            draws = [sampler.draw() for sampler in samplers]
            choose_tokens(on_device, [params] * rows, [[0]] * rows, draws).tolist()
            times["device"].append(perf_counter() - started)
    return {name: values[1:] for name, values in times.items() if values}


def main():
    options = parser(__doc__)
    options.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8])
    options.add_argument("--contexts", type=int, nargs="+", default=[128, 1024])
    args = options.parse_args()
    if min(args.repeats, *args.rows, *args.contexts) < 1:
        options.error("all numbers must be above 0")
    engine = load_engine(args)
    print("| Rows | Context | Step ms [95% CI] | KV cache ms | Share |")
    print("|---:|---:|---:|---:|---:|")
    steps = []
    for rows in args.rows:
        for context in args.contexts:
            whole, exchange, joined = measure_steps(engine, rows, context, args.repeats + 1)
            row = {
                "rows": rows,
                "context": context,
                "step_ms": summarize([1000 * s for s in whole]),
                "cache_ms": summarize([1000 * s for s in exchange]),
                "cache_share": median(exchange) / median(whole),
                "joined_bytes_per_layer": joined,
            }
            steps.append(row)
            print(
                f"| {rows} | {context} | {show(row['step_ms'])} | {show(row['cache_ms'])} "
                f"| {row['cache_share']:.0%} |",
                flush=True,
            )
    print("\n| Rows | Settings | One by one ms | Batched ms |\n|---:|---|---:|---:|")
    sampling = []
    for rows in args.rows:
        for name, params in SAMPLING.items():
            times = measure_sampling(engine, rows, params, args.repeats)
            row = {"rows": rows, "settings": name}
            row |= {f"{k}_ms": summarize([1000 * s for s in v]) for k, v in times.items()}
            sampling.append(row)
            batched = show(row["device_ms"]) if "device_ms" in row else "-"
            print(f"| {rows} | {name} | {show(row['host_ms'])} | {batched} |", flush=True)
    save(args, engine, steps=steps, sampling=sampling)


if __name__ == "__main__":
    main()
