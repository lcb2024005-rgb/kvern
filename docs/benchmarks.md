# CPU measurements

All six generation modes produced the same greedy tokens on Qwen/Qwen2.5-0.5B-Instruct. For a short prompt, first-token latency matters. For long output, the time between tokens dominates. The two measurements below separate those costs.

## Six generation modes

![Throughput in tokens per second by mode](experiments/six-modes.svg)

| Mode | TTFT (ms) | TPOT (ms) | Output tokens/s | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Uncached | 233.99 | 351.25 | 2.89 | N/A on CPU |
| KV-cached | 247.73 | 73.86 | 12.63 | N/A on CPU |
| Static batching | 416.42 | 126.64 | 14.74 | N/A on CPU |
| Continuous batching | 406.85 | 125.34 | 14.91 | N/A on CPU |
| Optimized Kvern (hot prefix) | 283.14 | 128.43 | 15.01 | N/A on CPU |
| Hugging Face (cached) | 476.52 | 126.90 | 14.51 | N/A on CPU |

TTFT measures time to the first token. TPOT measures time per later token. Both are medians across two requests in two measured runs after one warmup for each mode. Throughput divides all generated tokens by total measured time. Each request had 32 prompt tokens and 32 output tokens. Equal lengths leave no opportunity for continuous batching to refill a slot early. The hot-prefix run starts with previously computed prompt blocks. [Per-run timings](../results/summary_cpu.json)

## Prompt size and cache reuse

![Relative decode speed by input length](experiments/cache-gain.svg)

| Input tokens | Uncached TPOT (ms) | Cached TPOT (ms) | Decode speedup |
| --- | ---: | ---: | ---: |
| 32 | 458.65 | 109.08 | 4.20× |
| 128 | 1,502.26 | 114.11 | 13.16× |
| 512 | 5,774.50 | 103.51 | 55.79× |
| 1024 | 11,696.17 | 109.65 | 106.66× |

With the cache off, the model processes the growing sequence at every step. The cached run reuses the earlier keys and values. These ratios describe decoding after the first token. The two paths must produce the same tokens. [Context sweep](../results/context_cpu.json)

## Output length

| Generated tokens | TTFT (ms) | TPOT (ms) | KV cache (MiB) |
| --- | ---: | ---: | ---: |
| 32 | 263.03 | 72.94 | 1.500 |
| 64 | 257.77 | 72.54 | 2.250 |
| 128 | 265.48 | 78.15 | 3.750 |
| 256 | 263.93 | 76.09 | 6.750 |

Each trial starts with a 32-token prompt and a fresh cache. Every shorter output was checked against the start of the 256-token output. [Output sweep](../results/output_lengths_cpu.json)

A separate [single long comparison](../results/long_decode_cpu.json) produced identical output with the cache on and off for 256 tokens. Decode time per token fell from 1,778.09 ms to 112.06 ms in this run. This comparison used one repetition.

## Weight precision

| Precision | Weight storage (MiB) | TTFT (ms) | Output tokens/s | Greedy prefix matching FP32 |
| --- | ---: | ---: | ---: | ---: |
| float32 | 1,884.585 | 425.74 | 7.81 | 16/16 |
| float16 | 942.293 | 2,375.72 | 3.55 | 16/16 |

Weight storage counts shared tensor storage once. It excludes the KV cache, intermediate tensors and memory reserved by the allocator. The greedy prefix is a numerical check on one prompt. [Precision sweep](../results/precision_cpu.json)

The [weight-only experiment](experiments/weight-only.md#real-qwen-run-on-cpu) measures the cost of unpacking 168 decoder projections from INT8 and INT4 storage. It uses a different prompt and a single thread, so compare its rows only within that experiment.

## Batch size and scheduling

| Batching | Slots | Output tokens/s | Mean latency (s) |
| --- | ---: | ---: | ---: |
| continuous | 1 | 10.60 | 5.45 |
| static | 2 | 8.99 | 6.49 |
| continuous | 2 | 12.03 | 4.93 |
| static | 4 | 11.10 | 4.63 |
| continuous | 4 | 17.46 | 3.61 |
| static | 8 | 16.47 | 3.26 |
| continuous | 8 | 19.21 | 3.10 |

The mixed-length batch can admit another request as soon as one finishes. The one-slot case gives a serial baseline. [Batch measurements](../results/slot_sweep_cpu.json)

| Policy | Mean latency (s) | Longest latency (s) | Order of completion |
| --- | ---: | ---: | ---: |
| fcfs | 6.11 | 8.20 | 0, 1, 2, 3, 4, 5 |
| shortest | 3.14 | 8.18 | 1, 3, 2, 5, 4, 0 |

Six jobs shared one slot. Shortest-first can improve average latency while delaying the longest job. [Policy measurements](../results/policies_cpu.json)

## Local HTTP load

| Clients | Completed | Throughput A (tokens/s) | Throughput B (tokens/s) | p95 A (ms) | p95 B (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 32/32 | 12.37 | 12.14 | 1,520.74 | 1,502.62 |
| 2 | 32/32 | 13.96 | 14.17 | 2,439.60 | 2,318.18 |
| 4 | 32/32 | 24.56 | 22.50 | 2,682.83 | 2,905.85 |
| 8 | 32/32 | 24.23 | 23.09 | 5,522.13 | 5,826.97 |
| 16 | 32/32 | 23.16 | 23.45 | 11,049.27 | 10,914.49 |

Two sweeps against a single warmed loopback server each sent 16 requests per concurrency level with a 16-token cap. These are end-to-end percentiles for small samples. All 160 responses completed. The queue emptied and no active KV blocks remained. [Both HTTP sweeps](../results/clients_cpu.json)

## Reproduction

These Windows CPU runs used PyTorch 2.16.0+cpu, two threads and the cached model from the CPU configuration. Quill regression tests shared this laptop. Background work and thermal limits can affect timings. Each sweep varies one workload dimension. GPU memory is unavailable on this system. [Operator profile](../results/profile_cpu.json) · [Cache and attention microbenchmarks](../results/kernels_cpu.json)

From the project root, install the project and its test dependencies as described in the [README](../README.md). With the model cached, run these commands in PowerShell.

~~~powershell
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python benchmarks/benchmark_summary.py --repeats 2 --config configs/cpu.yaml
python benchmarks/benchmark_kv_cache.py --prompt-lengths 32 128 512 1024 --new-tokens 6 --repeats 2 --config configs/cpu.yaml
python benchmarks/benchmark_kv_cache.py --prompt-lengths 32 --new-tokens 6 --repeats 2 --output-lengths 32 64 128 256 --config configs/cpu.yaml
python benchmarks/benchmark_precision.py --prompt-tokens 32 --new-tokens 16 --repeats 2 --config configs/cpu.yaml
python benchmarks/benchmark_batching.py --slots 1 2 4 8 --repeats 2 --config configs/cpu.yaml
python benchmarks/benchmark_policies.py --slots 1 --repeats 3 --config configs/cpu.yaml
python benchmarks/profile_engine.py --prompt-tokens 128 --requests 2 --top 8 --repeats 1 --new-tokens 12 --config configs/cpu.yaml
~~~

For the HTTP sweep, start the CPU service as described in the README. In a second terminal run the following command twice against that service, using its actual loopback port.

~~~powershell
python benchmarks/benchmark_clients.py --url http://127.0.0.1:8000 --clients 1 2 4 8 16 --requests 16 --max-tokens 16
~~~
