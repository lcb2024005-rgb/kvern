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
| 0.4 | Batched inference | Planned |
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
```

```python
from kvern import EngineConfig, InferenceEngine, SamplingParams

engine = InferenceEngine.from_config(EngineConfig())
for text in engine.stream("What is a KV cache?", SamplingParams(temperature=0)):
    print(text, end="", flush=True)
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
| `generation/logits.py` | Repetition penalty, temperature, top-k, top-p |
| `generation/sampler.py` | Chooses a token, with a seed per request |
| `models/executor.py` | Runs the forward pass and passes the cache along |
| `cache/kv_cache.py` | Predicts and measures cache memory |
| `tokenizer/tokenizer.py` | Chat template, and streaming that never splits a character |

## Tests

```powershell
.venv\Scripts\python -m pytest                  # fast, offline, uses a tiny random model
.venv\Scripts\python -m pytest -m real_model    # uses the real Qwen weights
```

The main checks are:

- Cached logits equal full recomputation at every position.
- Greedy output equals Hugging Face `generate()`, token for token, with and without the cache.
- The cache memory formula equals the bytes a real cache holds.

## Benchmark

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
