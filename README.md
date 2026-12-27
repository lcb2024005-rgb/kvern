# Kvern

A small LLM inference engine, written to understand how systems like vLLM work.

A *kvern* is a Norse hand mill. This one grinds out tokens, and its name starts with KV, like the KV cache at its centre.

Kvern loads pretrained Qwen2.5 weights through Hugging Face and runs everything around the forward pass itself: the generation loop, sampling, stopping, streaming text and cache measurement. It does not use `model.generate()`, except in tests as the reference to match.

## Status

| Version | Feature | State |
|---|---|---|
| 0.1 | Load a real model | Done |
| 0.2 | Own generation loop and sampling | Done |
| 0.3 | KV-cached decoding | Done, using the Hugging Face cache object |
| 0.4 | Batched inference | Done, static batches |
| 0.5 | Continuous batching | Planned |
| 0.6 | Block-based cache memory and admission control | Planned |
| 0.7 | HTTP API with streaming and cancellation | Planned |
| 0.8 | Prometheus metrics and Grafana dashboards | Planned |

Kvern has only been run on a CPU so far. The CUDA code path and `configs/rtx2050.yaml` are untested on real hardware.

## Setup

Needs Python 3.12 or newer. The first run downloads about 1 GB of model weights.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

On an NVIDIA machine, install a CUDA build of PyTorch first. See the [PyTorch install page](https://pytorch.org/get-started/locally/).

## Use

```powershell
.venv\Scripts\kvern "Explain how Redis Streams work"
.venv\Scripts\kvern "Write a haiku about rivers" --temperature 0 --max-new-tokens 40
.venv\Scripts\kvern "Hello" --config configs/cpu.yaml
.venv\Scripts\kvern "What is DNS?" "What is TCP?"     # several prompts run as one batch
```

```python
from kvern import EngineConfig, InferenceEngine, SamplingParams

engine = InferenceEngine.from_config(EngineConfig())
for text in engine.stream("What is a KV cache?", SamplingParams(temperature=0)):
    print(text, end="", flush=True)

# One batch, with separate settings for each prompt.
answers = engine.generate_batch(
    ["What is DNS?", "Name three rivers."],
    [SamplingParams(max_new_tokens=100), SamplingParams(temperature=0, max_new_tokens=20)],
)
```

## How it works

```text
prompt -> tokenizer -> prefill -> sampler -> token -> text
                          |          ^         |
                          v          |         v
                       KV cache -> decode <----+   until an end token or the limit
```

| File | Job |
|---|---|
| `engine.py` | Text in, text out |
| `generation/generator.py` | The loop: prefill once, then decode one token at a time |
| `generation/padding.py` | Pads prompts on the left, with attention masks and positions |
| `generation/logits.py` | Repetition penalty, temperature, top-k, top-p |
| `generation/sampler.py` | Chooses a token, with a seed per request |
| `models/executor.py` | Runs the forward pass and passes the cache along |
| `cache/kv_cache.py` | Predicts and measures cache memory |
| `tokenizer/tokenizer.py` | Chat template, and streaming that never splits a character |

### Batching

Prompts of different lengths are padded on the left, and a mask hides the padding from attention. Each request keeps its own sampling settings, random state, token limit and end point.

Batches are static: they start together, and a finished request holds its slot and its cache memory until the longest one is done. Continuous batching (0.5) is meant to remove that waste.

## Tests

```powershell
.venv\Scripts\python -m pytest                  # fast, offline, uses a tiny random model
.venv\Scripts\python -m pytest -m real_model    # uses the real Qwen weights
```

The main checks are:

- Cached logits equal full recomputation at every position.
- Greedy output equals Hugging Face `generate()`, token for token, with and without the cache.
- Every request gives the same output in a batch as it does alone.
- The cache memory formula equals the bytes a real cache holds.

## Benchmarks

### KV cache

Greedy decoding with Qwen2.5-0.5B-Instruct, FP32, on an Intel i7-1260P laptop CPU:

| Prompt tokens | Uncached ms/token | Cached ms/token | Decode speedup | KV cache |
|---:|---:|---:|---:|---:|
| 32 | 208 | 98 | 2.1x | 0.9 MiB |
| 128 | 571 | 90 | 6.3x | 3.1 MiB |
| 512 | 2185 | 97 | 22.6x | 12.1 MiB |

Without a cache, each new token costs as much as reading the whole text again, so time grows with length. With a cache, the time per token stays about flat. Time to first token is the same either way, because prefill does the same work.

Each figure is the median of 10 decode steps from two runs, with cached and uncached runs alternating. The laptop was on battery with other programs open, so compare the ratios rather than the absolute times. Raw data is in [results/kv_cache_cpu.json](results/kv_cache_cpu.json).

```powershell
.venv\Scripts\python benchmarks/benchmark_kv_cache.py --output results/kv_cache_cpu.json
```

### Batch size

The same eight requests, each with a 32-token prompt, run in batches of different sizes on the same laptop. Both workloads generate 64 tokens in total. "Equal" requests all want 8 tokens. "Mixed" requests want between 2 and 14.

| Batch size | Equal: tokens/s | Speedup | Mixed: tokens/s | Speedup | Mixed: useful slots |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.2 | 1.0x | 10.4 | 1.0x | 100% |
| 2 | 16.2 | 1.6x | 11.5 | 1.1x | 64% |
| 4 | 26.2 | 2.6x | 17.5 | 1.7x | 57% |
| 8 | 34.9 | 3.4x | 26.4 | 2.5x | 57% |

Larger batches raise throughput, but less when output lengths differ. In the mixed workload up to 43% of the slots hold requests that have already finished.

Tokens/s includes prefill. Figures use the median of two runs. Raw data is in [results/batching_cpu.json](results/batching_cpu.json).

```powershell
.venv\Scripts\python benchmarks/benchmark_batching.py --output results/batching_cpu.json
```
