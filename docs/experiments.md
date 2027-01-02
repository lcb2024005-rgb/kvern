# Inference experiments

These examples live in [`kvern.experiments`](../src/kvern/experiments/) and run independently of the engine. Start in the project root with the development environment installed.

```powershell
.venv\Scripts\python -m pytest -q tests/experiments
.venv\Scripts\python benchmarks/experiments/precision.py
```

Both commands run offline on a CPU. The benchmark defaults to seeded random weights and inputs. To reproduce the [recorded Qwen run](../results/experiments/qwen_cpu.json), use a local Hugging Face cache containing the revision pinned in [precision.py](../benchmarks/experiments/precision.py).

```powershell
.venv\Scripts\python benchmarks/experiments/precision.py --qwen --output results/experiments/qwen_cpu.json
```

## Lesson guide

| Topic | Exercise |
| --- | --- |
| B1 | [Compare character, byte-pair and Hugging Face tokenizers](experiments/tokenizers.md) |
| B2 and B13–B15 | [Measure tensor layout, memory traffic and matrix operations](experiments/tensors.md) |
| B3–B6 | [Trace attention](#2-trace-the-attention-calculation) and compare [Qwen logits](../tests/correctness/test_qwen.py) |
| B7–B12 and B18–B27 | Follow a [request through the engine](internals.md), [HTTP API](api.md) and [metrics](observability.md) |
| B16–B17 | [Measure quantization error](#3-measure-precision-and-bytes), [pack a real Qwen decoder](experiments/weight-only.md), run [FP32 and FP16 inference](../benchmarks/benchmark_precision.py) and [compare cache and attention operations](../benchmarks/compare_kernels.py) |
| B28 | [Follow a request through Kvern and vLLM](experiments/b28-vllm.md) |
| B29 | [Try prefix caching and speculative decoding](experiments/b29-optimizations.md) |
| B30 | [Route requests across replicas](experiments/b30-distributed.md) |
| B31 | [Watch a 40-second replay of a local CPU run](demo.mp4) and [review the blueprint](blueprint-audit.md) |

## 1. Learn a vocabulary

[`ByteBPE`](../src/kvern/experiments/bpe.py) starts with all 256 possible byte values. Training counts adjacent pairs and replaces the most frequent repeated pair from left to right. Encoding replays the learned merges in order. Decoding joins bytes before interpreting UTF-8, so unseen characters can span several tokens.

```python
from kvern.experiments.bpe import ByteBPE

bpe = ByteBPE.train("abababab", num_merges=2)
print(bpe.merges)  # ((97, 98), (256, 256))
print(bpe.encode("abab"))  # [257]
assert bpe.decode(bpe.encode("ab🌊")) == "ab🌊"
```

Here ID 257 means `abab`. Qwen's embeddings use a different vocabulary. Keep using the checkpoint tokenizer for inference. This teaching implementation scans the entire text for each merge and has no special tokens or word boundaries.

## 2. Trace the attention calculation

Start with [the tiny Qwen forward pass](../tests/experiments/test_attention.py). It builds queries, keys and values from the same normalized hidden states, applies our [rotary embeddings and attention](../src/kvern/experiments/attention.py), then runs the output projection, residual connections and feed-forward layers. The test checks every logit against the original random two-layer Qwen model.

- **RoPE** rotates pairs of query and key coordinates by an angle that depends on position. The rotation preserves vector length. Restarting positions at zero for a new suffix changes its attention to past tokens.
- **Grouped-query attention** lets multiple query heads share keys and values. Qwen2.5-0.5B has 14 query heads and 2 KV heads. At equal head width, this uses one seventh of the KV storage of 14 separate KV heads.
- **Prefix caching** reuses keys and values for a shared opening sequence. With 3 cached tokens and 2 new ones, the queries can see 4 and 5 keys respectively. The prefix test reuses the same rotated keys and values for two continuations and compares them with complete recomputation. It models one layer with identical prefix tokens and positions.
- **Scaled dot product attention** computes `softmax(QKᵀ / √d + mask) V`. The reference materializes the score matrix. PyTorch SDPA can choose an optimized implementation. FlashAttention tiles the work and accumulates softmax statistics so the full score matrix need not be stored in GPU memory.

To compare the reference with the CUDA FlashAttention kernel on a supported GPU, run this optional example. It explicitly requests the Flash backend so an unsupported configuration will fail visibly. Only the CPU reference and CPU SDPA were exercised here.

```python
import torch
from kvern.experiments.attention import causal_attention

q, k, v = torch.randn(3, 1, 4, 128, 64, device="cuda", dtype=torch.float16)
expected = causal_attention(q.float(), k.float(), v.float())
actual = causal_attention(q, k, v, "flash")
torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-3)
```

## 3. Measure precision and bytes

The CPU run used the 896 × 896 query projection in layer 0 of Qwen2.5-0.5B-Instruct. The inputs were embedding rows 0 through 31 after the first RMSNorm. All projections used reconstructed FP32 weights and omitted the bias to isolate storage error. Relative error is `‖output − reference‖₂ / ‖reference‖₂` across the full output.

| Stored format | Weight and scale bytes | Relative output error |
| --- | ---: | ---: |
| FP32 reference | 3,211,264 | 0% |
| BF16 | 1,605,632 | 0% |
| FP16 | 1,605,632 | < 0.000001% |
| INT8 | 806,400 | 0.309% |
| Packed INT4 | 404,992 | 6.149% |

The checkpoint already stores BF16 weights, so expanding them to FP32 and back to BF16 is exact. [Integer quantization](../src/kvern/experiments/quantization.py) uses the largest absolute value in each row to set a symmetric range. INT4 packs two codes per byte. Both integer formats include 896 FP32 scales, adding 3,584 bytes. The figures measure tensor payloads for one weight matrix. They exclude allocator overhead, temporary FP32 tensors and all other layers. They cannot predict model quality or inference speed.

**Bandwidth.** The one-thread CPU copy test copied a 32 MiB buffer nine times after a warm-up. Counting both reads and writes, the median gave 17.85 GB/s of effective copy bandwidth. Timing varies with system load and caching. To see why batching helps, consider one projection. A single token needs the whole weight matrix. A batch of eight can reuse each loaded weight across eight rows of input. Actual traffic depends on the kernel and memory hierarchy.

## 4. Verify parallel work

Run [the parallelism tests](../tests/experiments/test_parallelism.py) alongside [the two simulations](../src/kvern/experiments/parallelism.py).

- **Greedy speculative decoding.** One causal forward pass checks a proposed chunk. A matching prefix is accepted. The first mismatch uses the target token and discards later predictions. An entirely correct draft earns one extra token. The test uses a tiny Qwen target with deliberately chosen drafts and compares both paths with serial greedy decoding. It omits a trained draft model, sampling and cache rollback.
- **Tensor parallelism.** Split the up projection's output channels and the down projection's input channels at the same boundaries. Each worker applies SiLU locally. Summing the partial outputs gives the dense result. The test simulates four workers in one process, so it measures no communication cost.

## 5. Compare local streaming servers

[compare_servers.py](../benchmarks/experiments/compare_servers.py) sends the same ordered prompts to already-running servers on `127.0.0.1`. It requires an unauthenticated `/v1/chat/completions` SSE endpoint supporting `stream_options.include_usage`, `usage.completion_tokens` and `[DONE]`. Use matching model IDs, precision, chat templates and cache settings. [Kvern's own server](api.md) offers this endpoint when it runs without an API key. Substitute the local ports in these examples.

To measure Kvern alone, start it in one terminal and run the script in another:

```powershell
.venv\Scripts\kvern-server --config configs/cpu.yaml
.venv\Scripts\python benchmarks/experiments/compare_servers.py --server kvern=8000 --repeats 3 --max-tokens 16
```

To compare several servers:

```powershell
.venv\Scripts\python benchmarks/experiments/compare_servers.py --server kvern=8000 --server vllm=8001 --server sglang=8002 --model Qwen/Qwen2.5-0.5B-Instruct --prompt "Explain a KV cache." --prompt "Count from 1 to 20." --warmup 2 --repeats 50 --max-tokens 32 --output results/experiments/local_servers.json
```

Each request opens a fresh connection at concurrency one. TTFT ends at the first nonempty text delta. TPOT estimates the interval from first to last text divided by completion tokens minus one. It is unavailable for single-token or single-chunk output. Buffering and hidden tokens can skew this estimate. Latency runs through `[DONE]`. The JSON includes nearest-rank p50, p95 and p99, individual samples, requests/s and output tokens/s, excluding warm-ups. Throughput uses summed request durations. The report omits prompt and response text, so keep the command for reproducibility.

The script was tested with [mock loopback streams](../tests/experiments/test_compare_servers.py) and run against a live Kvern server. It has not been run against vLLM or SGLang, so no cross-engine numbers are available. To see how Kvern behaves with several clients at once, use the [load test](../README.md#measurements).
