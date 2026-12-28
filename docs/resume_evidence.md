# Evidence for claims about this project

What can be said about Kvern, and what proves it. If a claim is not here, do not make it.

## Verified features

| Feature | Evidence |
|---|---|
| Own Qwen2 forward pass that matches Hugging Face | `test_qwen.py`, and `test_real_model.py` with the real weights |
| KV cache in blocks, with reference counts, prefix reuse and eviction of the least recently used | `test_block_allocator.py`, `test_kv_cache.py` |
| Continuous batching that never changes the output of a request | `test_continuous_batching.py`, `test_memory_pressure.py` |
| Scheduling: three policies, limited overtaking, two ways to reserve memory, interruption with recomputation | `test_scheduler.py`, `test_memory_pressure.py` |
| OpenAI-compatible server with streaming, cancellation, overload refusal and time limits | `test_api.py`, over a real local port |
| Failure isolation, including NaN | `test_robustness.py` |
| Metrics and a dashboard | `test_observability.py` |

## Verified numbers

Qwen2.5-0.5B-Instruct, FP32, Intel i7-1260P laptop **CPU**. Method and spread are on the [performance page](performance.md).

| Claim | Baseline | Workload | Raw data |
|---|---|---|---|
| 1.48 [1.44, 1.54] times the throughput, 21.2 against 14.4 tokens/s | Static batching in Kvern | 12 requests, 32 prompt and 4 to 28 output tokens, 8 slots, 5 repeats | `results/engineering/batching_modes_cpu.json` |
| 2.73 [2.37, 2.99] times the throughput | One request at a time in Kvern | The same | The same |
| 16 times shorter time to first token, 221 against 3,626 ms | No prefix reuse | 528-token prompt, 512 reused, 7 repeats | `results/engineering/prefix_reuse_cpu.json` |
| 28 times less time per token | No KV cache | One request after a 512-token prompt, 5 repeats | `results/engineering/kv_cache_cpu.json` |
| About half the cost of storing and joining the KV cache (1.7 to 2.3 times less). **The whole step is not measurably faster** | Kvern at `80bfc94` | 1 to 8 requests, 128 and 1,024 tokens of context, 5 rounds | `results/engineering/step_*.json` |
| 3.8 [3.2, 4.3] times cheaper `top_p` sampling, 103 against 393 ms | Kvern at `80bfc94` | 8 requests, no `top_k` | The same |
| 5.4 requests at once instead of 3.2 in the same memory | Reserving the longest possible output | 12 requests that stop early, 32 blocks | `results/engineering/scheduling_cpu.json` |
| A tie with Hugging Face, 8.8 against 9.0 tokens/s | `generate()` with the same weights | 4 requests, 2 repeats, older version | `results/huggingface_cpu.json` |

The load test ran in BF16, which this processor only emulates. It shows behaviour, not speed: of 268 requests at up to 3 per second, 151 completed, 117 were refused with status 429, and none failed.

## Resume bullets

- Built an LLM inference engine and OpenAI-compatible streaming server in Python and PyTorch, with its own Qwen2 forward pass that matches Hugging Face logits, a block-based KV cache with prefix reuse, and continuous batching.
- Raised throughput 2.7x over serial and 1.5x over static batching on a laptop CPU (Qwen2.5-0.5B, 8 concurrent requests), and separated the gain of refilling slots from that of dropping finished rows in a benchmark with paired repeats and confidence intervals.
- Cut time to first token from 3.6 s to 0.2 s for prompts with a 97% shared prefix, using reference-counted cache blocks addressed by a hash chain.
- Verified scheduling, preemption and failure isolation with randomized traffic tests that compare every output with an isolated run and check the block allocator after every step.

Say "on a laptop CPU" when asked about hardware. Add GPU numbers only after the [first run](gpu_setup.md).

## Do not claim

- Anything about GPU speed, CUDA or VRAM. The code for it has never run on a GPU.
- "PagedAttention". Kvern has a block allocator and copies blocks together before attention. PagedAttention also means a kernel that reads them in place.
- "Faster than Hugging Face" or "faster than vLLM". The first is a tie on a CPU, the second was never measured.
- "Production-ready". It has never served real users.
- "Written from scratch" without saying what PyTorch and Hugging Face provide: tensors and the attention kernel, weights and tokenizer.

## The hardest problems

**NaN spreading between requests.** Masked positions still take part in attention as `0 x NaN`, which is `NaN`. One damaged request could therefore poison its neighbours, and through a reused block even later requests. The first fix overwrote unused positions in every layer. The current one makes sure they can never hold anything: blocks are cleared when they change hands, rows are padded with blocks of their own, and what a row writes is checked once per step. That is safer and cheaper.

**Interrupting a request without anybody noticing.** When memory runs out, the newest request gives its blocks back and later computes them again from its prompt and its own output. Its random numbers, stop text state and token times must survive, and the oldest request must never be the victim, or nothing would ever finish. 24 random mixes of requests compare every output with the request run alone, and check the block table after every step.

**Finding out what a benchmark measures.** The old comparison of static and continuous batching gave all requests a slot at once with eight slots, so no slot was ever refilled. Its gain came only from dropping finished rows. Four separate modes now show each effect on its own.

**A tie that looked like a bug.** One random test gave another token than the reference. The two best scores differed by 0.00000005, which is rounding, and rounding depends on the shape of the batch. The test now accepts another token only if its score is within 0.00001 of the best.

## Interview questions

1. Why does an LLM need a KV cache, and what does one token cost in memory? Work it out for Qwen2.5-0.5B.
2. What is the difference between prefill and decode? Which one is limited by computation and which by memory bandwidth?
3. How do static and continuous batching differ? Which part of the gain comes from refilling slots?
4. Why divide the cache into blocks? What is wasted, and how much at most?
5. What is PagedAttention, and which half of it is missing here? What would you have to write?
6. How does prefix reuse find matching blocks? Why a chain of SHA-256 hashes and not Python's `hash`?
7. Two requests share a block, and one is cancelled. What happens?
8. Memory runs out while eight requests are running. What are the options, and what does each cost?
9. How can a scheduler let small requests pass a large one without starving it?
10. Why can the same prompt give another token in another batch?
11. How do top-k and top-p work for a whole batch without a loop over requests? Why is a shortlist of 1,024 still exact?
12. Which work forces a GPU and CPU to wait for each other in a decode step, and how would you find it?
13. What is the difference between an open and a closed load test? Which one hides overload?
14. Why is p99 of 60 requests meaningless?
15. What happens in the server when a client stops reading its stream?
16. What would you measure first on a GPU, and which result would change the design?
