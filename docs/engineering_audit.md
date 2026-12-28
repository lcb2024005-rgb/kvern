# Engineering audit

The state of Kvern at commit `80bfc94`, before the work on the branch `engineering-improvements`. Each finding was reproduced or measured first. The outcome is recorded at the end of each one.

Machine: Intel i7-1260P (12 cores), 16 GB, Windows 11, Python 3.13.1, PyTorch 2.16.0+cpu, Transformers 5.27.1. **It has no NVIDIA GPU**, so nothing here says how Kvern behaves on one. Other programs were running, so ratios are more reliable than absolute times.

## The path of a request

1. `api/app.py` validates the body. One thread tokenizes, and stops if the client leaves.
2. `EngineWorker.submit` checks that the request could ever run and that the queue has room, then puts a `Job` in the inbox.
3. The worker thread, which alone touches the engine, moves it to `ContinuousBatcher`.
4. `Scheduler.admit` gives it a slot and cache blocks. Blocks that already hold the start of its prompt are shared.
5. `ContinuousBatcher.step` runs one model call for all requests that are writing, then one for a piece of prompt.
6. `ModelExecutor.run` builds the tensors. In every layer `CacheView` stores the new keys and values and joins the blocks of each row.
7. The sampler picks a token. `Generation` turns it into text and looks for stop texts.
8. `Job.publish` wakes the event loop, and `EventStream` sends the text.
9. At the end, by whatever cause, `release_finished` returns the blocks.

What held up under review: ownership of blocks, failure isolation, disconnect handling, bounded history, the single model copy (one process, one engine thread) and logs without prompts.

## P0: correctness and reliability

### P0-1 A cut-off stream counted as a success

- **Where:** `benchmarks/load_test.py`, `ask`.
- **Behaviour:** a reply that ends without `[DONE]` was reported with status 200.
- **Why it matters:** the load test could hide exactly the failure it exists to find.
- **Evidence:** a mock server that sends text and usage, then closes. Result: `200`.
- **Change:** require a finish reason, usage and `[DONE]`. Otherwise report `incomplete`.
- **Tradeoff:** none.
- **Validation:** `tests/benchmarks/test_load_test.py`.
- **Outcome:** fixed. `test_a_reply_that_breaks_off_is_not_a_success` covers a missing finish reason, usage and `[DONE]`.

### P0-2 The CUDA image could not be built

- **Where:** `Dockerfile`, `TORCH_INDEX`.
- **Behaviour:** it pinned `torch==2.16.0` and suggested the index `cu128`, whose newest version is 2.11.0.
- **Evidence:** `pip index versions torch --index-url https://download.pytorch.org/whl/cu128`. The newest on `cu126` and `cu130` is 2.14.1.
- **Change:** a `TORCH_VERSION` argument, and a combination that exists: `cu126` with 2.14.1.
- **Tradeoff:** the GPU image uses another PyTorch version than the CPU image.
- **Validation:** the versions exist. The image itself has **not** been built.
- **Outcome:** fixed on paper. The version exists on that index for Windows and Linux. Building it is a step in [GPU setup](gpu_setup.md).

### P0-3 Nothing limited how long a request may take

- **Where:** `scheduler/scheduler.py`, `api/app.py`.
- **Behaviour:** the queue was limited in length but not in time. A request could wait or run without end while its client stayed connected.
- **Why it matters:** under overload, work is done for answers that come too late to be useful.
- **Change:** `max_queue_seconds` and `max_request_seconds`, both off by default. They answer with 503 and 504.
- **Tradeoff:** checked between steps, so a limit can be exceeded by the length of one step.
- **Validation:** scheduler, batcher and HTTP tests.
- **Outcome:** built, with new error types and the metric `kvern_requests_timed_out_total`.

### P0-4 A hanging engine looked healthy

- **Where:** `api/app.py`, `/health`.
- **Behaviour:** it only checked that the thread existed. A model call that never returns, for example because of a GPU driver, would have gone unnoticed.
- **Change:** `/health` fails when one step has run longer than `stall_timeout_s`.
- **Tradeoff:** the limit must exceed the longest honest step. The default is 300 s.
- **Validation:** an API test with an executor that blocks.
- **Outcome:** built. `kvern_step_running_seconds` shows the same on the dashboard.

## P1: performance and benchmarking

### P1-1 Sampling could cost more than the model

- **Where:** `generation/logits.py`, `candidates`.
- **Behaviour:** `top_k=0` with `top_p<1` sorted all 151,936 scores for every token of every request.
- **Evidence:** 664 ms for eight rows, while a decode step of eight rows took 403 ms. With `top_k=50` it was 71 ms, and 36 ms for greedy.
- **Change:** take the best 1,024 first. If they already hold `top_p` of the probability, the rest cannot be chosen.
- **Tradeoff:** very flat distributions do the extra work and then sort everything after all.
- **Validation:** the same draws as the full sort, for the same seeds.
- **Outcome:** done. Eight requests with `top_p=0.9` alone: 393 ms before, 103 ms now, 3.8 [3.2, 4.3] times less.

### P1-2 Every score was checked for NaN three times

- **Where:** `models/executor.py`, `scheduler/batching.py`, `generation/sampler.py`.
- **Behaviour:** each scanned the whole vocabulary. The executor already fills a damaged row with NaN.
- **Change:** the batcher looks at one value. The executor and the sampler, which can be used alone, keep their checks.
- **Tradeoff:** relies on a documented promise of the executor.
- **Validation:** the existing NaN isolation tests.
- **Outcome:** done, one check per step.

### P1-3 Joining cache blocks took 10 to 20% of a decode step

- **Where:** `cache/kv_cache.py`, `CacheView._exchange`.
- **Behaviour:** twice per layer: check the new numbers, store them, copy the blocks into new memory, then overwrite the unused positions with zero.
- **Evidence:** 21 of 199 ms with one short request, 79 of 403 ms with eight requests of 1,024 tokens.
- **Change:** set blocks to zero once, when they are handed out. Pad rows with a block that is always zero. Check all layers together at the end of the step. Reuse the two buffers.
- **Tradeoff:** starting a request writes its blocks once more.
- **Validation:** logits against full recomputation, and the NaN isolation tests.
- **Outcome:** done. Between 1.7 and 2.3 times less time for the exchange. This does **not** make a whole step measurably faster, because the exchange is a small part of it. [Numbers](performance.md#what-one-decode-step-costs).

### P1-4 On a GPU, all scores would travel to the CPU for every token

- **Where:** `models/executor.py`.
- **Behaviour:** `rows x 151,936 x 4` bytes per step, 4.9 MB for eight rows, and then one selection per row on the CPU.
- **Change:** choose tokens on the device, for all rows together, and bring back only token ids and damage marks in one transfer. The CPU path stays, as reference and default for CPUs.
- **Tradeoff:** random numbers are used differently, so a seed gives other text than on the CPU path. It always gives the same text within one path.
- **Validation:** greedy choices equal the CPU path, and sampled frequencies match the exact probabilities. **Speed on a GPU is unknown.**
- **Outcome:** built, and the default on a GPU. On a CPU, choosing for eight greedy requests at once takes 2.2 ms against 15.6 ms one by one. That says nothing about a GPU.

### P1-5 A short prompt waited for a whole long one

- **Where:** `scheduler/batching.py`, `_prompt_chunks`.
- **Behaviour:** the oldest prompt took the entire budget in every step until it was done.
- **Evidence:** a prompt of 2 tokens behind one of 160 (budget 16) got its first token after 11 steps.
- **Change:** prompts take turns.
- **Tradeoff:** the long prompt finishes a step later for each short one.
- **Validation:** a step-count test and a benchmark.
- **Outcome:** fixed. The same prompt now gets its first token in the second step.

### P1-6 The batching benchmark mixed up two effects

- **Where:** `benchmarks/benchmark_batching.py`.
- **Behaviour:** "static" kept computing finished rows. With eight slots all eight requests started at once, so nothing was ever refilled. The gain there came only from dropping finished rows. Two repetitions were used, and in one row they differed by 40%.
- **Change:** separate modes for padding, compaction, refill and staggered arrivals, more requests than slots, five or more repetitions, and paired ratios with confidence intervals.
- **Validation:** all modes must produce the same tokens.
- **Outcome:** done. Dropping finished rows gives 1.11 to 1.16 times the speed of static batching, and refilling slots another 1.20 to 1.27 times. [Numbers](performance.md#kinds-of-batching).

### P1-7 Results did not say how they were made

- **Where:** `benchmarks/common.py`.
- **Behaviour:** no commit, model revision, library versions, CPU name, or load from other programs.
- **Change:** record all of them in every report.
- **Outcome:** done in `benchmarks/environment.py`. Older files are unchanged and lack these facts.

### P1-8 Load test methodology

- **Where:** `benchmarks/load_test.py`.
- **Behaviour:** no warm-up period, latency counted from sending and not from the planned arrival, one workload, no goodput, percentiles without a warning about few samples.
- **Change:** as listed, with workloads for short, long, mixed, shared and unique prompts.
- **Outcome:** done. The first run on the new code: at 2 requests/s the throughput was the highest of all, and no request met the objectives. [Numbers](performance.md#load).

## P2: architecture and maintainability

### P2-1 One large request could block the queue

- **Where:** `scheduler/scheduler.py`, `admit`.
- **Behaviour:** when the next request does not fit, nobody else starts.
- **Evidence:** one of four slots in use and 8 of 20 blocks free, while three requests needing one block each waited.
- **Change:** `max_overtakes`: how many smaller requests may start before one that waits for memory. Off by default.
- **Tradeoff:** the large request waits longer, but for a limited number of requests.
- **Validation:** unit tests of the limit, random traffic, and a benchmark.
- **Outcome:** built. With at most three overtakes, the mean time to first token is 0.64 [0.59, 0.86] times as long, and the large request gets its own 1.17 [1.07, 1.64] times as late. [Numbers](performance.md#scheduling).

### P2-2 Memory was reserved for output that may never come

- **Where:** `cache/kv_cache.py`, `open`.
- **Evidence:** eight requests with a limit of 60 tokens, after eight steps: 60 blocks reserved for four of them, 8 blocks' worth in use, four waiting.
- **Change:** `reservation: incremental` takes blocks when they are needed. If none is left, the newest request gives its blocks back and later recomputes. `full` stays the default.
- **Tradeoff:** recomputing costs time. When outputs are as long as their limits, `full` is better.
- **Validation:** random traffic with scarce memory gives the same tokens and leaks nothing.
- **Outcome:** built. With early stops, 5.4 requests run at once against 3.2. The gain in speed is not certain: 1.40 [0.85, 2.52] times. With full-length outputs it is slightly slower, and interrupted requests pause for about 10 s. So `full` stays the default.

### P2-3 The state of the cache was barely visible

- **Where:** `api/metrics.py`.
- **Behaviour:** only used and total bytes. Shared and evicted blocks and wasted space could not be seen.
- **Change:** counters and gauges for them, and dashboard panels.
- **Outcome:** done: eight new metrics and five panels. The new panels have not been looked at in Grafana, only checked against the names of existing metrics.

### P2-4 Two documentation claims were too strong

- "Python 3.12 or newer": automatic tests ran on 3.13 only. **Change:** test both.
- The README compared modes measured with two repetitions. **Change:** new measurements, with the old raw files kept.

**Outcome:** both changed. The run on 3.12 happens in GitHub Actions and has not taken place yet, as nothing was pushed.

### Looked at and left alone

- **Number of CPU threads.** Old results suggested that fewer threads were faster. A direct sweep showed the opposite: 6 to 12 threads are best, so the default stays.
- **K and V in one tensor.** 20 to 35% less exchange time in isolation, but about 1% of a step, for a less readable layout.
- **Several small uploads per step.** Probably measurable only on a GPU. To be decided with a profile from one.
- **Eviction order.** Least recently used, with the ends of prefixes first. No workload here shows a problem with it.

## P3: research extensions

| Extension | Decision | Reason |
|---|---|---|
| Sampling on the device | Built | Removes the largest transfer, and can be tested on a CPU |
| Scheduler comparison | Built | Measurable here |
| True paged attention | Not built | Needs a CUDA or Triton kernel. Triton is not available on Windows, and an unverified kernel would be worth nothing. Kvern has a block allocator and joins blocks before attention. That is **not** PagedAttention |
| CUDA graphs, `torch.compile` | Not built | Batch and context sizes change at every step. No GPU to measure on |
| KV cache quantization | Not built | Memory for the cache is not the limit with this model: 12 KiB per token in FP16 |
| Speculative decoding | Not built | There is no much smaller Qwen2 model to draft with. A lesson simulates it |
| Comparison with vLLM | Not done | Needs Linux and a GPU |
