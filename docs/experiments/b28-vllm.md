# B28. Follow a request through Kvern and vLLM

Suppose one request is streaming and a second arrives with a long prompt. How much of the new prompt can the engine read before the first request gets another token?

## Trace a Kvern step

Run this existing CPU test from the project root. It uses a tiny randomly initialized model and records the lengths fed to the executor.

```powershell
.venv\Scripts\python -m pytest -q tests/correctness/test_continuous_batching.py::test_long_prompts_are_computed_in_pieces_while_others_continue
```

The short request starts with one input token. Once its first output is ready, a 25-token prompt arrives. The prefill limit is ten tokens. Predict the next three steps before looking at the [test assertions](../../tests/correctness/test_continuous_batching.py).

| Step after arrival | First executor call | Second executor call | Has the long request produced a token? |
| --- | --- | --- | --- |
| 1 | Decode one token | Read 10 prompt tokens | No |
| 2 | Decode one token | Read 10 prompt tokens | No |
| 3 | Decode one token | Read 5 prompt tokens | Yes |

The first two steps each process eleven input positions. Only ten count against Kvern's prompt budget. In a batch with multiple prompt rows, padding also consumes that budget. See [ContinuousBatcher.step and _prompt_chunks](../../src/kvern/scheduler/batching.py).

## Where the designs differ

The comparison uses vLLM's documented V1 architecture. The trace above describes Kvern only.

| Decision | Kvern | vLLM V1 |
| --- | --- | --- |
| Who owns the work? | The [HTTP application](../../src/kvern/api/app.py) queues jobs for one [engine thread](../../src/kvern/api/worker.py). | The API process passes work to an engine core that schedules requests and coordinates accelerator workers. [Architecture](https://docs.vllm.ai/en/stable/design/arch_overview/) |
| Which tokens fit? | Decode first, then apply a separate limit to prompt calls. | The scheduler budgets tokens across requests. With chunked prefill, pending decode work gets priority and prefills can use the remaining budget. [Scheduling](https://docs.vllm.ai/en/stable/configuration/optimization/) |
| What happens under cache pressure? | [Admission](../../src/kvern/scheduler/scheduler.py) waits until the cache can hold the longest allowed continuation. | The scheduler can preempt a running request, free its blocks and schedule recomputation later. [Preemption](https://docs.vllm.ai/en/stable/design/arch_overview/#preemption) |
| How does attention see the cache? | [CacheView](../../src/kvern/cache/kv_cache.py) gathers blocks into temporary tensors. | Paged attention backends use the block table to find data directly. [Paged attention](https://docs.vllm.ai/en/stable/design/paged_attention/) |

## Design a fair comparison

Start with the [local streaming comparison](../experiments.md#5-compare-local-streaming-servers). Match model revision, tokenizer, chat template, precision, output limit and device. Record engine versions and cache settings. Run unrelated prompts separately from prompts sharing the same opening tokens. A warm-up that uses a measured prompt can seed its cache.

The comparison script sends one request at a time. It can measure time to first visible text, but it cannot reproduce the scheduling question above. That needs overlapping clients. Hold the short stream open, inject the long prompt and compare gaps between visible chunks with a short-stream-only control. Record token counts separately because a chunk may carry several tokens.

This is a comparison plan. No vLLM timing was collected. Continue with [B29 on reducing inference work](b29-optimizations.md).
