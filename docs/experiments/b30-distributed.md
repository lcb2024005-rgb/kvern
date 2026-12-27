# B30. Choose a replica for the next request

Kvern runs one model on one device. To design a larger service, first decide which workers must cooperate on a single token and which can answer independently.

| Strategy | What each worker owns | What crosses the boundary |
| --- | --- | --- |
| Tensor parallelism | A slice of a layer | Partial results must be combined. The [sharded MLP](../../src/kvern/experiments/parallelism.py) sums its output contributions locally to simulate this. |
| Pipeline parallelism | A group of successive layers | Hidden states pass to the next stage. With only one request, later stages wait for earlier ones. |
| Data parallelism | A replica capable of completing a whole request, possibly using several workers | A router sends a request to a replica and returns the stream. Each replica has its own cache. |

For a dense model with two replicas, two pipeline stages per replica and two tensor shards per stage, the layout has eight GPU workers. It has two independent routing destinations. See [vLLM's process layout](https://docs.vllm.ai/en/stable/design/arch_overview/), [parallelism options](https://docs.vllm.ai/en/stable/configuration/optimization/) and [data parallel deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/).

## Try two routing decisions

Run the [simulation](../../src/kvern/experiments/replica_routing.py) and [tests](../../tests/experiments/test_replica_routing.py) from the project root. The first command uses only the Python standard library. The second checks the reuse estimates against Kvern's CPU cache with tiny synthetic tensors.

```powershell
.venv\Scripts\python src/kvern/experiments/replica_routing.py
.venv\Scripts\python -m pytest -q tests/experiments/test_replica_routing.py
```

Replica A has cached IDs 0 through 11 and seven ticks of work ahead of us. Replica B is idle with an empty cache. Both have enough space. Each uncached prompt token costs one imaginary tick. Blocks hold four tokens.

**First output tick = queued ticks + prompt length − reusable tokens.**

| Prompt | A | B | Route |
| --- | --- | --- | --- |
| IDs 0 through 7 | 7 + 4 = 11 | 0 + 8 = 8 | B |
| IDs 0 through 8 | 7 + 1 = 8 | 0 + 9 = 9 | A |

Adding one token lets A reuse a second whole block under [Kvern's last-token rule](b29-optimizations.md#reuse-a-prompt-prefix). Increase A's queue to eight ticks and the second case ties. The simulator breaks the tie by choosing less recomputation. At nine ticks B wins. These ticks are invented units for comparing decisions. The exercise omits batching, cache eviction, network time and differing device speeds.

## Turn the exercise into a service design

1. **Route only to ready replicas.** Use [readiness and stats](../api.md) to exclude draining workers and estimate load. A queue length counts requests, so calibrate waiting time from observed queue delays and prompt lengths. Kvern does not expose a directory of cached prefixes.
2. **Keep ownership explicit.** Store the request ID and selected replica together. Route stream reads, status checks and cancellation to that owner. A different replica cannot cancel a job in the first worker's [in-memory job table](../../src/kvern/api/worker.py).
3. **Test a failure after visible output.** Stop the serving replica mid-stream in a controlled test. The client should see an interrupted response. A transparent restart could duplicate text, so require an explicit retry and a new request ID. Verify that healthy replicas keep serving and that shutdown releases outstanding work.

For a deployment study, compare queue-only and prefix-aware routing on the same arrivals. Record first-token latency, queue time, cache reuse, refusal rate and cancellations per replica. The simulation makes a prediction to test. Kvern has no distributed router or multi-GPU execution path.
