# Kvern

A small LLM inference engine, written to understand how systems like vLLM work.

A *kvern* is a Norse hand mill. This one grinds out tokens, and its name starts with KV, like the KV cache at its centre.

Kvern has its own Qwen2 forward pass, block-based KV cache with prefix reuse, continuous batching, sampling and text streaming. Hugging Face provides the weights and the tokenizer, and serves as the reference in tests.

[Watch the CPU demo](docs/demo.mp4) · [Read the CPU results](docs/benchmarks.md) · [Work through the lessons](docs/experiments.md) · [Check blueprint coverage](docs/blueprint-audit.md)

## Status

| Version | Feature | State |
|---|---|---|
| 0.1 | Load a real model | Done, with its own Qwen2 forward pass |
| 0.2 | Own generation loop and sampling | Done |
| 0.3 | KV-cached decoding | Done |
| 0.4 | Batched inference | Done |
| 0.5 | Continuous batching | Done |
| 0.6 | Block-based KV cache, prefix reuse and admission control | Done |
| 0.7 | HTTP API with streaming, cancellation and overload protection | Done |
| 0.8 | Prometheus metrics, Grafana dashboard and structured logs | Done |
| 1.0 | Docker image, automatic tests, load test and comparison with Hugging Face | Done |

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

### Server

```powershell
.venv\Scripts\kvern-server --config configs/cpu.yaml
```

Open http://127.0.0.1:8000 for a chat page that also shows what the server is doing. OpenAI clients work with the base URL `http://127.0.0.1:8000/v1`.

- [HTTP API](docs/api.md): endpoints, streaming, cancelling, errors and access
- [Observability](docs/observability.md): metrics, dashboard and logs

### Docker

```powershell
docker compose up --build                          # the server
docker compose --profile monitoring up --build     # also Prometheus and Grafana
```

The first start downloads the model into a volume, so later starts are quick. All ports are open to this computer only. [compose.yaml](compose.yaml) says what to change before opening them to others.

## How it works

[How Kvern works](docs/internals.md) follows a request through the engine and explains the main choices.

| File | Job |
|---|---|
| `engine.py` | Text in, text out |
| `models/qwen.py` | The forward pass |
| `models/executor.py` | Turns lists of tokens into one model call |
| `cache/kv_cache.py` | Cached keys and values, in blocks |
| `cache/block_allocator.py` | Which blocks are free, shared or reusable |
| `scheduler/scheduler.py` | Which waiting requests get a slot and memory |
| `scheduler/batching.py` | Continuous batching: one token per running request per step |
| `generation/sampler.py` | Chooses a token, with a seed per request |
| `tokenizer/text_stream.py` | Tokens to text, ending at stop texts |
| `api/worker.py` | The thread that owns the engine, and its link to the web server |
| `api/app.py` | HTTP endpoints |
| `generation/generator.py` | A plain loop with static batches, as the baseline for tests and benchmarks |

You can also drive the engine step by step:

```python
batcher = engine.batcher
first = batcher.submit(engine.encode("Describe a river"), SamplingParams(max_new_tokens=30))
batcher.step()
second = batcher.submit(engine.encode("Describe a mill"), SamplingParams(max_new_tokens=10))
batcher.run()  # The second request joined while the first was running.
```

## Tests

```powershell
.venv\Scripts\python -m pytest                  # fast, offline, uses a tiny random model
.venv\Scripts\python -m pytest -m real_model    # uses the real Qwen weights
```

The main checks are:

- Logits and greedy output equal those of Hugging Face, for the real weights too.
- Every request gives the same output in a batch as it does alone, under random arrivals, shared prefixes, cancellations and scarce memory.
- Bad input, model failures and NaN never reach the other requests, and never leak memory.

## Benchmarks

Qwen2.5-0.5B-Instruct in FP32 on an Intel i7-1260P laptop CPU. Compared modes take turns, so that changes in machine speed affect both. Other programs were running, so compare the ratios rather than the absolute numbers. The raw data is in [results](results). The scripts that compare modes check that all of them produce the same tokens.

**KV cache.** Without one, each new token costs as much as reading the whole text again.

| Prompt tokens | Uncached ms/token | Cached ms/token | Speedup |
|---:|---:|---:|---:|
| 32 | 292 | 126 | 2.3x |
| 128 | 925 | 127 | 7.3x |
| 512 | 2989 | 133 | 22.5x |

**Batching.** Eight requests that want between 4 and 28 tokens each. Continuous batching refills a slot as soon as its request finishes.

| Slots | Static: tokens/s | Continuous: tokens/s | Static: mean latency | Continuous: mean latency |
|---:|---:|---:|---:|---:|
| 1 | 5.5 | 5.5 | 10.3 s | 10.3 s |
| 2 | 6.1 | 8.0 | 9.7 s | 7.6 s |
| 4 | 6.3 | 9.1 | 8.1 s | 7.0 s |
| 8 | 8.8 | 13.0 | 6.3 s | 4.4 s |

With one slot the two modes do the same work, so it was measured once.

**Prefix reuse.** A 528-token prompt whose first 512 tokens were seen before:

| Prefix reuse | Prompt tokens computed | Time to first token |
|---|---:|---:|
| Off | 528 | 4486 ms |
| On | 16 | 283 ms |

**Hugging Face.** The same weights and prompts through `model.generate()`. Kvern is about as fast, not faster: on a CPU nearly all the time goes to the same matrix multiplications.

| Workload | Hugging Face tokens/s | Kvern tokens/s |
|---|---:|---:|
| One request | 6.0 | 6.0 |
| Four requests of 8 to 24 tokens | 9.0 | 8.8 |

**Load.** Chat requests with a shared system prompt and up to 24 output tokens arrive at random moments for 30 seconds. The server runs four at once and lets eight more wait.

| Requests/s | Sent | Refused | Tokens/s | TTFT p50 / p95 / p99 | Time per token p50 / p95 / p99 | Total p50 / p95 / p99 |
|---:|---:|---:|---:|---|---|---|
| 0.25 | 6 | 0 | 4.2 | 0.21 / 0.29 / 0.29 s | 111 / 136 / 136 ms | 1.4 / 2.9 / 2.9 s |
| 0.5 | 15 | 0 | 6.5 | 0.23 / 0.63 / 0.63 s | 149 / 192 / 192 ms | 1.6 / 4.2 / 4.2 s |
| 1 | 26 | 0 | 9.7 | 0.30 / 1.35 / 1.48 s | 157 / 255 / 261 ms | 1.8 / 4.3 / 4.4 s |
| 2 | 58 | 11 | 14.2 | 3.23 / 7.04 / 7.21 s | 239 / 475 / 501 ms | 6.3 / 9.3 / 10.1 s |

Up to 1 request/s the server keeps up. At 2 it is overloaded: the queue fills, waiting dominates, and further requests are refused at once with status 429. No request failed. With so few requests, p95 and p99 are close to the slowest one seen, so treat them as rough. An answer whose text arrives in one piece has no time per token and is left out of that column. Here there were none.

The queue of eight comes from [configs/cpu-short-queue.yaml](configs/cpu-short-queue.yaml). The normal `configs/cpu.yaml` lets 64 wait, so it would refuse nothing here and make requests wait longer instead. To repeat the test, use two terminals:

```powershell
.venv\Scripts\kvern-server --config configs/cpu-short-queue.yaml
.venv\Scripts\python benchmarks/load_test.py --rates 0.25 0.5 1 2 --output results/load_cpu.json
```

The other benchmarks need no server:

```powershell
.venv\Scripts\python benchmarks/benchmark_kv_cache.py
.venv\Scripts\python benchmarks/benchmark_batching.py
.venv\Scripts\python benchmarks/benchmark_prefix_cache.py
.venv\Scripts\python benchmarks/compare_huggingface.py
.venv\Scripts\python benchmarks/benchmark_policies.py     # no recorded results yet
.venv\Scripts\python benchmarks/profile_engine.py         # where the time goes
```

## What is missing

The [blueprint audit](docs/blueprint-audit.md) lists what was planned, what is done, and what is missing or has never been tried, above all on a GPU.

## Learn the internals

[Inference experiments](docs/experiments.md) is a guided set of small, separate examples: byte-pair encoding, rotary embeddings and attention, number formats and quantization, speculative decoding and tensor parallelism.
