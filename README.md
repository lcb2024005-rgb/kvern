# Kvern

An LLM inference engine and server, built to understand how systems like vLLM work. It runs Qwen2.5 with its own forward pass, a block-based KV cache with prefix reuse, continuous batching, and an OpenAI-compatible streaming API.

A *kvern* is a Norse hand mill. This one grinds out tokens, and its name starts with KV.

- **Exact.** Logits and greedy output match Hugging Face on the real weights, and a request gives the same text in a batch as alone.
- **Batching pays.** Eight requests at a time write 2.7 times as many tokens per second as one, and 1.5 times as many as a static batch of eight.
- **Prefixes are remembered.** When 97% of a prompt was seen before, the first token comes after 0.2 s instead of 3.6 s.

![Throughput by kind of batching](docs/assets/batching.svg)

**Not yet run on a GPU.** All numbers here come from a laptop CPU. The CUDA path is written and waits for its [first run](docs/gpu_setup.md).

[Watch the demo](docs/demo.mp4) · [Measurements](docs/performance.md) · [How it works](docs/internals.md) · [How correctness is checked](docs/correctness.md) · [Engineering audit](docs/engineering_audit.md)

## Architecture

```mermaid
flowchart LR
    C[Clients] -->|HTTP, server-sent events| A[FastAPI app]
    A -->|inbox| W[Worker thread]
    W --> S[Scheduler<br>slots, memory, order]
    S -->|takes and frees blocks| K[(KV cache<br>blocks of 16 tokens,<br>shared prefixes)]
    S --> B[Continuous batcher<br>one step per token]
    B --> E[Model executor]
    E --> Q[Qwen2 forward pass]
    Q <-->|keys and values| K
    E --> P[Sampling<br>on the CPU or the device]
    P -->|tokens| T[Text stream<br>stop texts]
    T -->|text| A
    W --> M[Prometheus metrics]
    M --> G[Grafana]
```

One thread owns the model. Web requests only talk to it through a queue, so a slow client never slows down the batch. [How Kvern works](docs/internals.md) follows a request through all of this.

| Written here | From PyTorch | From Hugging Face |
|---|---|---|
| Forward pass, rotary embeddings, KV cache, prefix reuse, scheduling, continuous batching, sampling, stop texts, streaming, server, metrics | Tensors, matrix multiplication, `scaled_dot_product_attention` | Weights, tokenizer, and the reference that tests compare with |

## Quick start

Needs Python 3.12 or newer. The second command downloads PyTorch, the last one about 1 GB of model weights.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python tasks.py download
```

On Linux and macOS use `.venv/bin` in place of `.venv\Scripts`. For an NVIDIA GPU, follow [GPU setup](docs/gpu_setup.md) instead.

```powershell
.venv\Scripts\kvern "Name three rivers." --temperature 0 --config configs/cpu.yaml
```

```text
Three rivers that I can name are the Yangtze River, the Yellow River, and the Pearl River.
```

### Server

```powershell
.venv\Scripts\python tasks.py serve
```

http://127.0.0.1:8000 has a chat page that also shows what the server is doing. OpenAI clients work with the base URL `http://127.0.0.1:8000/v1`. To see the stream itself:

```powershell
curl.exe -N http://127.0.0.1:8000/v1/generate -H "content-type: application/json" -d '{\"prompt\": \"Name three rivers.\", \"stream\": true, \"temperature\": 0}'
```

```text
data: {"id": "req_117438054f8440c5baa23ead328824a2", "text": "Three"}

data: {"id": "req_117438054f8440c5baa23ead328824a2", "text": " rivers"}

...

data: {"id": "req_117438054f8440c5baa23ead328824a2", "model": "Qwen/Qwen2.5-0.5B-Instruct", "text": "", "finish_reason": "stop", "usage": {"prompt_tokens": 33, "completion_tokens": 23, ...}, "timing": {...}}

data: [DONE]
```

The [API page](docs/api.md) covers endpoints, cancelling, errors and access.

### From Python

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

### Docker and monitoring

```powershell
docker compose up --build                          # the server
docker compose --profile monitoring up --build     # also Prometheus and Grafana
```

The dashboard at http://127.0.0.1:3000 shows queue, latency, KV cache and failures. [Observability](docs/observability.md) explains what to look for. All ports are open to this computer only.

## Measurements

Qwen2.5-0.5B-Instruct in FP32 on an Intel i7-1260P laptop, with other programs running. Compared modes took turns, so trust the ratios more than the absolute numbers. Brackets are 95% confidence intervals. [Performance](docs/performance.md) has the method, all results and the weak points.

| What | Baseline | Kvern | Ratio |
|---|---:|---:|---:|
| Time per token after a 512-token prompt | 5,692 ms without a KV cache | 203 ms | 28x |
| Continuous batching, 8 slots | 14.4 tokens/s static | 21.2 tokens/s | 1.48 [1.44, 1.54]x |
| The same against serial | 7.6 tokens/s | 21.2 tokens/s | 2.73 [2.37, 2.99]x |
| First token, 512 of 528 prompt tokens reused | 3,626 ms | 221 ms | 16x |
| Hugging Face `generate()`, four requests | 9.0 tokens/s | 8.8 tokens/s | a tie |

**Under load**, the server refuses what it cannot serve and fails nothing: of 268 requests at 0.5 to 3 per second, 151 completed and 117 were refused with status 429. [Details](docs/performance.md#load).

Repeat them with `python tasks.py bench`, and draw the charts from the recorded files with `python tasks.py charts`.

## Main tradeoffs

- **Blocks are copied before attention.** PyTorch wants keys and values in one piece. A GPU kernel that reads blocks in place, as in vLLM's PagedAttention, would avoid that. Kvern does not have one.
- **Memory is reserved for the longest possible output by default.** A request then never runs out half-way, but fewer run at once. `reservation: incremental` turns this around.
- **A large request is not overtaken by default.** That is fair and leaves memory idle. `max_overtakes` allows a limited number of exceptions.
- **One process, one model, one device.** Simple to reason about, and enough to study everything above.

## Limits

- Never run on a GPU, in production or with untrusted users.
- Only Qwen2 and Qwen2.5 models, text only.
- About as fast as Hugging Face on a CPU for the same batch, because the time goes to the same matrix multiplications.
- No tensor parallelism, quantization or speculative decoding in the engine. The [lessons](docs/experiments.md) have small examples of each.

The [blueprint audit](docs/blueprint-audit.md) lists what was planned, done and never tried.

## Development

`tasks.py` has the everyday commands. Run it without arguments for the list.

```powershell
.venv\Scripts\python tasks.py check         # is this machine ready?
.venv\Scripts\python tasks.py test          # lint and tests, offline, with a tiny random model
.venv\Scripts\python tasks.py test-model    # against Hugging Face, with the real weights
```

| File | Job |
|---|---|
| `engine.py` | Text in, text out |
| `models/qwen.py`, `models/executor.py` | The forward pass, and turning lists of tokens into one call of it |
| `cache/kv_cache.py`, `cache/block_allocator.py` | Keys and values in blocks, and which blocks are free, shared or reusable |
| `scheduler/scheduler.py`, `scheduler/policies.py` | Who gets a slot and memory, and in which order |
| `scheduler/batching.py` | Continuous batching: one token per running request per step |
| `generation/sampler.py`, `generation/device_sampler.py` | Choosing tokens, per request or for a whole batch on the device |
| `tokenizer/text_stream.py` | Tokens to text, ending at stop texts |
| `api/worker.py`, `api/app.py` | The thread that owns the engine, and the HTTP endpoints |

To learn the ideas from the ground up, work through the [inference experiments](docs/experiments.md): byte-pair encoding, rotary embeddings and attention, number formats and quantization, speculative decoding and tensor parallelism.
