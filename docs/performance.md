# Performance

What the measurements say, how they were made, and where they are weak. Earlier measurements with other settings are on the [CPU measurements](benchmarks.md) page, and all raw files are in [results](../results).

## Kinds of batching

Twelve requests with prompts of 32 tokens and outputs of 4 to 28 tokens, 144 output tokens in total. All of them wait at the start.

![Throughput by kind of batching](assets/batching.svg)

| Slots | Kind | Tokens/s | Mean latency, s | Speed against one at a time |
|---:|---|---:|---:|---:|
| 1 | Serial | 7.6 [6.9, 8.0] | 10.65 | 1 |
| 2 | Static | 8.0 [7.6, 8.4] | 10.08 | 1.09 [1.01, 1.13]x |
| 2 | Compacting | 9.0 [8.5, 9.5] | 8.99 | 1.22 [1.13, 1.26]x |
| 2 | Continuous | 11.0 [9.4, 11.7] | 7.63 | 1.47 [1.26, 1.54]x |
| 4 | Static | 11.5 [9.9, 11.9] | 7.04 | 1.47 [1.33, 1.57]x |
| 4 | Compacting | 12.6 [11.1, 13.0] | 6.41 | 1.67 [1.49, 1.71]x |
| 4 | Continuous | 15.2 [12.7, 15.9] | 5.44 | 1.96 [1.70, 2.10]x |
| 8 | Static | 14.4 [11.9, 14.7] | 5.38 | 1.87 [1.60, 1.93]x |
| 8 | Compacting | 16.6 [13.8, 16.9] | 4.76 | 2.16 [1.85, 2.36]x |
| 8 | Continuous | 21.2 [17.7, 21.3] | 4.50 | 2.73 [2.37, 2.99]x |

- *Static* computes finished rows until the whole group is done. *Compacting* drops them but leaves their slots empty. *Continuous* gives the slots to waiting requests.
- Dropping finished rows makes a static batch 1.11 to 1.16 times as fast. Refilling the slots adds another 1.20 to 1.27 times. Together, continuous batching is 1.34 to 1.48 times as fast as static batching, and the mean latency is 15 to 24% lower.
- These gains depend on how much output lengths differ. With equal lengths there are none.

An earlier run under more background load gave the same picture: 1.32 to 1.49 times.

**Requests that arrive one after another.** The same requests at random moments, 1.2 per second on average, with four slots. Starting new ones at once, and not only when the batch is empty, is 1.29 [1.23, 1.37] times as fast. Mean latency falls from 9.9 to 6.8 s.

## Prefix reuse

A prompt of 528 tokens. The beginning of it was read before for another request.

![Time to first token when a prompt begins like an earlier one](assets/prefix-reuse.svg)

| Tokens found in the cache | Share | Time to first token, ms |
|---:|---:|---:|
| 0 | 0% | 3,626 [3,514, 3,694] |
| 128 | 24% | 2,856 [2,760, 2,891] |
| 256 | 48% | 1,953 [1,925, 2,005] |
| 384 | 73% | 1,106 [1,087, 1,213] |
| 512 | 97% | 221 [215, 289] |

The time falls in step with the tokens left to read. With 97% reused it is 16 times shorter.

## KV cache

One request, with and without a cache. Without one, every new token means reading the whole text again.

![Time per token with and without the KV cache](assets/decode-latency.svg)

| Prompt tokens | Time per token without, ms | With, ms | Ratio |
|---:|---:|---:|---:|
| 32 | 504 | 187 | 2.7x |
| 128 | 1,667 | 180 | 9.3x |
| 512 | 5,692 | 203 | 28x |

With the cache, the time per token hardly depends on the length of the text. The first token takes about equally long either way, 11 to 15 ms for every prompt token here.

![Time to first token by prompt length](assets/ttft-prompt.svg)

These are medians of five repeats, made while other programs were busy. An earlier run on a quieter machine measured 126 to 133 ms per token with the cache, and ratios of 2.3, 7.3 and 22.5 ([data](../results/kv_cache_cpu.json)).

**Memory.** One token takes 24 KiB in FP32 and 12 KiB in FP16. The 256 MiB cache of `configs/cpu.yaml` holds 10,912 tokens in FP32. The weights take 1,885 MiB in FP32 and 942 MiB in FP16. GPU memory in use has not been measured.

## What one decode step costs

One step of the version before this work (`80bfc94`) and of the new one, in five alternating rounds. The context is filled with random numbers, as only its size matters.

![Storing and joining the KV cache in one decode step](assets/cache-exchange.svg)

| Requests x context | Cache before, ms | Cache now, ms | Ratio | Whole step before, ms | Whole step now, ms |
|---|---:|---:|---:|---:|---:|
| 1 x 128 | 12.3 | 6.5 | 1.90 [1.83, 1.98] | 112 | 112 |
| 1 x 1,024 | 19.8 | 11.5 | 1.85 [1.54, 1.90] | 125 | 121 |
| 4 x 128 | 21.8 | 12.4 | 1.79 [1.37, 2.09] | 165 | 159 |
| 4 x 1,024 | 35.1 | 17.8 | 2.27 [1.27, 2.35] | 177 | 174 |
| 8 x 128 | 22.9 | 13.3 | 1.96 [1.73, 2.17] | 203 | 204 |
| 8 x 1,024 | 50.9 | 27.7 | 1.74 [1.32, 2.54] | 265 | 225 |

**Storing and joining the cache costs about half as much as before. The whole step is not measurably faster**: the saving is 5 to 10% of a step at most, and the differences between rounds are larger than that. The time goes to matrix multiplications.

Choosing tokens for eight requests:

| Settings | Before, ms | Now, one by one, ms | Now, all at once, ms |
|---|---:|---:|---:|
| Greedy | 15.3 | 15.6 | 2.2 |
| `top_k=50, top_p=0.9` | 26.6 | 25.5 | 8.8 |
| `top_p=0.9` alone | 393 | 103 | 79 |

- `top_p` without `top_k` used to sort all 151,936 scores for every token, which took longer than the model. It now costs 3.8 [3.2, 4.3] times less.
- Choosing for all rows at once is meant for GPUs, but for eight requests it also helps on a CPU. For a single request with random sampling it is slower. It stays off there by default, because it gives other text for the same seed.

## Scheduling

Every option helps some requests at the expense of others. These runs had more background load than the ones above, so the table shows ratios within each repeat. Below 1 is shorter than with the first setting.

| Scenario | Setting | Mean time to first token | Mean latency | Longest pause between tokens |
|---|---|---:|---:|---:|
| A large request waits for memory, small ones behind it | none may pass | 1 | 1 | 1 |
| | at most 3 may pass | 0.64 [0.59, 0.86] | 0.72 [0.68, 0.97] | 0.99 [0.81, 1.22] |
| | all may pass | 0.35 [0.29, 0.49] | 0.49 [0.42, 0.71] | 3.69 [3.16, 4.32] |
| Outputs end long before their limit | reserve everything | 1 | 1 | 1 |
| | reserve step by step | 0.59 [0.31, 0.98] | 0.82 [0.43, 1.36] | 1.19 [0.47, 2.22] |
| Outputs are as long as their limit | reserve everything | 1 | 1 | 1 |
| | reserve step by step | 0.55 [0.52, 0.57] | 1.01 [0.99, 1.04] | 24.6 [9.3, 28.6] |
| A prompt of 768 tokens joins three running requests | read 64 per step | 1 | 1 | 1 |
| | read 256 per step | 0.69 [0.62, 0.73] | 0.79 [0.73, 1.02] | 2.17 [1.87, 2.97] |
| | read 1,024 per step | 0.60 [0.56, 0.76] | 0.72 [0.69, 0.81] | 5.21 [4.15, 5.46] |

- **Overtaking** cuts the mean wait. The large request gets its first token later: 1.17 [1.07, 1.64] times as late with at most three. Here only six requests could pass it, so the run does not show what an endless stream would do without a limit.
- **Reserving step by step** runs more requests at once, 5.4 against 3.2 on average, when outputs end early. Whether that makes the whole run faster is open: 1.40 [0.85, 2.52] times. When every output reaches its limit, it is slightly slower (0.96 [0.87, 0.98] times), and the two interrupted requests pause for about 10 s. That is why it is not the default.
- **Larger prompt chunks** finish the long prompt sooner, and make everybody else wait. The longest pause grows from 2.0 to 9.9 s. `configs/cpu.yaml` uses 128.

An [older run](benchmarks.md#batch-size-and-scheduling) compared the policies `fcfs` and `shortest`: with one slot and a long request in front, `shortest` halved the mean latency.

## Load

Chat requests with a common system prompt and up to 24 output tokens arrive at random moments, for 45 seconds after a warm-up of 8. The server runs four at once and lets eight wait.

**These runs used BF16**, because the laptop had too little free memory for FP32 at the time. This processor only emulates BF16, so do not compare them with the numbers above.

![Time to first token by arrival rate](assets/load-ttft.svg)

| Requests/s | Sent | Refused | Failed | Good | Tokens/s | TTFT p50 / p95, s | TPOT p50 / p95, ms | Total p50 / p95, s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 17 | 0 | 0 | 82% | 4.2 | 0.55 / ~1.97 | 259 / ~416 | 2.6 / ~6.5 |
| 1 | 40 | 0 | 0 | 20% | 8.9 | 2.44 / 5.78 | 322 / 391 | 6.1 / 9.9 |
| 2 | 87 | 36 | 0 | 0% | 10.4 | 7.93 / 10.28 | 330 / 400 | 11.2 / 14.6 |
| 3 | 124 | 81 | 0 | 0% | 9.2 | 8.67 / 10.39 | 324 / 383 | 11.8 / 16.0 |

- The server can write about 10 tokens per second. Beyond 1 request/s more arrive than it can serve, and the rest is refused at once with status 429.
- **Throughput alone would mislead.** It is highest at 2 requests/s, where not one request met the objectives. At 1 request/s nothing is refused, but only 20% are good.
- A queue of eight is too long for these objectives: those who get in wait about 8 s. A shorter queue or `max_queue_seconds` would refuse earlier.
- The 99th percentile is left out, because no row has 100 completed requests.

Other kinds of prompts, at 0.5 requests/s for 40 seconds:

| Prompts | Sent | Prompt tokens reused | Good | TTFT p50, s | TPOT p50, ms |
|---|---:|---:|---:|---:|---:|
| Short | 17 | 77% | 76% | 0.58 | 231 |
| Unique beginnings | 16 | 0% | 0% | 8.53 | 812 |
| Four short for every long one | 18 | 50% | 67% | 0.45 | 219 |

Without reuse, reading prompts takes most of the time, and the same rate is already too much. These are single short runs with 16 to 18 requests each, so only the large differences mean something.

In a last run, 8 of 24 clients hung up in the middle of the answer. The other 16 completed. Afterwards nothing was running or waiting, and no block of the cache was in use.

[Rates](../results/engineering/load_open_cpu_bf16.json) · [prompts](../results/engineering/load_workloads_cpu_bf16.json) · [hanging up](../results/engineering/load_cancel_cpu_bf16.json) · [older FP32 run of version 1.0](../results/load_cpu.json)

## Method

**Fair comparison.** Compared modes get the same prompts, output lengths, limits and an empty cache, and must produce the same tokens. Otherwise the script stops. End tokens are ignored, so that output lengths are fixed.

**Turns.** Modes take turns within each repeat, in alternating order. When the laptop gets hot or another program wakes up, all of them suffer. Speedups are computed within each repeat and then summarized, which removes most of that drift.

**Spread.** Tables show the median of at least five repeats and a 95% bootstrap confidence interval of the median. With five repeats this interval is little more than the range of the results. It shows roughly how much to trust a number, not more. Fewer than five repeats get no interval.

**Load.** `load_test.py` sends requests at random moments that do not depend on the answers (open loop). Latency counts from the moment a request was due, and requests of a warm-up period are left out. A reply without a finish reason, usage and `[DONE]` counts as failed, and refusals are listed apart from failures. Percentiles are marked with `~` when they rest on too few requests: under 20 for p95, under 100 for p99. `benchmark_clients.py` is the closed-loop counterpart, where each client waits for its answer.

**Terms.**

| Term | Meaning |
|---|---|
| TTFT in engine benchmarks | From submitting a request until its first token was chosen |
| TTFT in load tests | From when the request was due until the client had its first text |
| TPOT | Time from first to last token, divided by the tokens after the first |
| Gap | Time between two pieces of text at the client. One piece may hold several tokens |
| Latency, E2E | Until the last token, or the end of the stream |
| Good requests | Completed within both objectives: TTFT up to 2 s and TPOT up to 0.3 s |

**Record.** Every new file from the engine benchmarks holds the commit, whether the source had uncommitted changes, model revision, library versions, processor, threads, configuration, the load from other programs before and after the run, and every single sample. Files from load tests hold their settings, the counts of every status, and the state of the server afterwards, but not its commit or number format.

**Settings.** Intel i7-1260P (12 cores, 16 threads), 16 GB, Windows 11, Python 3.13.1, PyTorch 2.16.0+cpu, Qwen2.5-0.5B-Instruct in FP32.

## Weak points

- **No GPU.** On one, copies between CPU and GPU, kernel launches and memory limits matter, and the shares below will be different.
- **A shared laptop.** Other test runs were active in the background, and the processor slows down when hot. Absolute times vary by tens of percent between runs.
- **A small model.** With 0.5 billion parameters the work around the model weighs more than with a large one.
- **Short outputs and few requests**, to keep runs short on a CPU.
- **Synthetic prompts.** They are shifted copies of one sentence, except in the load test. This does not matter for time, which depends on lengths only.

## Repeat it

```powershell
.venv\Scripts\python tasks.py bench
```

```powershell
.venv\Scripts\python tasks.py charts
```

For the load test, start `python tasks.py serve --config configs/cpu-short-queue.yaml` in one terminal and run this in another:

```powershell
.venv\Scripts\python benchmarks\load_test.py --rates 0.5 1 1.5 2 3 --seconds 60 --warmup 10 --output results/local/load.json
```
