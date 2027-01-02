# B29. Which work can the engine skip?

Use the [serving metrics](../observability.md) to separate waiting for a slot, reading the prompt and producing the next token. These costs respond to different changes.

## Reuse a prompt prefix

Kvern can reuse a complete key/value block only when the preceding tokens match too. It still runs the final prompt token to get the logits for the first output. In [KVCache._find_prefix](../../src/kvern/cache/kv_cache.py), a block ending exactly at the end of the prompt is therefore ineligible.

With four tokens per block and an already cached sequence starting with IDs 0 through 11, predict the amount of work for each new request.

| New prompt | Reused | Computed | Reason |
| --- | ---: | ---: | --- |
| IDs 0 through 7 | 4 | 4 | The second block contains the final token. |
| IDs 0 through 8 | 8 | 1 | Both full blocks precede the final token. |
| Same nine IDs with the first ID changed | 0 | 9 | The remaining IDs now follow a different history. |

Check the predictions with the [routing exercise](b30-distributed.md) and [actual cache tests](../../tests/unit/test_kv_cache.py). The [prefix benchmark](../../benchmarks/benchmark_prefix_cache.py) checks that greedy output stays the same with reuse enabled. Expect the saved work during prefill. Every new output token still needs a prediction. [vLLM's prefix caching guide](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

## Verify a proposed continuation

For a greedy target model, the first disagreement tells you where to stop trusting a draft. Run the [existing verifier](../../src/kvern/experiments/parallelism.py) with two hypothetical sets of predictions.

```python
from kvern.experiments.parallelism import verify_greedy

draft = [20, 21, 22]
assert verify_greedy(draft, [20, 99, 22, 7]) == [20, 99]
assert verify_greedy(draft, [20, 21, 22, 7]) == [20, 21, 22, 7]
```

Why discard 22 in the first case even though it matches? The target predicted it after seeing 21. The accepted history ends in 99. A serving implementation would need to remove 21 and 22 from this request's cache and process 99 before extending that history. Reusing the rejected branch under the accepted prefix would give the next token the wrong context.

The [greedy test](../../tests/experiments/test_parallelism.py) checks token equality. For a performance study, count accepted draft tokens, time spent proposing, verifying and repairing cache state, then compare time per emitted token at several loads. Kvern has no speculative serving path. [vLLM's speculative decoding guide](https://docs.vllm.ai/en/stable/features/speculative_decoding/) describes where to investigate the latency trade-off.

## Pick a GPU experiment from a profile

| What dominates? | Change one thing | Keep this check |
| --- | --- | --- |
| Gathering cached keys and values | Compare a direct block-aware kernel with the current gather path. | Match logits across block boundaries, padding and shared prefixes. |
| Attention on a long prompt | Test an eligible fused attention backend against the explicit reference. [PyTorch SDPA](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html) | Fix tensor shapes, dtype and mask. Record the backend that actually ran. |
| CPU launch overhead during repeated decode steps | Try CUDA graph replay for a fixed batch shape and persistent buffers. [PyTorch CUDA graphs](https://docs.pytorch.org/docs/2.16/notes/cuda.html#cuda-graphs) | Include padding costs and a path for shapes outside the capture. |

Use [the profiler](../../benchmarks/profile_engine.py) to choose a hypothesis. The [kernel benchmark](../../benchmarks/compare_kernels.py) compares CPU operations on random tensors. It provides a correctness baseline for the first two questions. The GPU experiments above remain proposals.
