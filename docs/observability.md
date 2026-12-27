# Observability

## Metrics

`GET /metrics` returns numbers in the Prometheus format.

| Metric | Meaning |
|---|---|
| `kvern_ready` | 1 if requests are accepted |
| `kvern_requests_running`, `kvern_requests_waiting` | Requests in the batch and in the queue |
| `kvern_requests_total{outcome}` | Requests that ended with `stop`, `length`, `cancelled` or `error` |
| `kvern_requests_rejected_total` | Requests refused because the queue was full |
| `kvern_queue_time_seconds` | Arrival until the request got a slot |
| `kvern_time_to_first_token_seconds` | Arrival until the first token, including the queue |
| `kvern_inter_token_latency_seconds` | Time between two tokens of a request |
| `kvern_request_duration_seconds` | Arrival until the request ended |
| `kvern_prompt_tokens_total` | Prompt tokens of requests that produced output |
| `kvern_cached_prompt_tokens_total` | How many of those were found in the KV cache |
| `kvern_generated_tokens_total` | Tokens produced |
| `kvern_kv_cache_used_bytes`, `kvern_kv_cache_total_bytes` | KV cache reserved by running requests, and its size |
| `kvern_gpu_memory_allocated_bytes`, `kvern_gpu_memory_reserved_bytes`, `kvern_gpu_memory_peak_bytes` | GPU memory used by tensors, held by PyTorch, and the most ever used. Zero without a GPU, and not yet tried on one |
| `kvern_gpu_utilization_percent` | Percentage of time the NVIDIA GPU ran kernels during its latest sampling interval. Covers all processes on the model's device. `NaN` when unavailable. |

`GET /stats` reports the same measurement as `gpu_utilization_percent`, with `null` for an unavailable reading. A measured zero means the GPU was idle. This optional reading needs a CUDA build of PyTorch with `torch.cuda.utilization`, NVIDIA's NVML driver library and the `nvidia-ml-py` Python bindings. Install the bindings in the server environment before starting Kvern. No additional dependency is needed for CPU operation or GPU memory reporting.

The server reads utilization on demand. Concurrent requests share an outstanding query. Each request allows 250 ms for the result, then reports it as unavailable. A completed reading is never reused on a later scrape. Only synthetic device readings have been tested so far.

What to look at:

- **Long time to first token, long queue time:** there are more requests than slots or memory. If `kvern_kv_cache_used_bytes` is near the total, memory is the limit. Otherwise raise `max_active_requests`.
- **Long time to first token, short queue time:** prompts are long. Raise `max_prefill_tokens`, or begin prompts with the same text so that it is reused.
- **Long time between tokens:** the batch is large, or long prompts are being read. Lower `max_active_requests` or `max_prefill_tokens`.

## Dashboard

```powershell
docker compose --profile monitoring up --build
```

This starts Kvern, Prometheus and Grafana. The dashboard is at http://127.0.0.1:3000 and needs no sign-in to view. Its definition is in [kvern.json](../deploy/grafana/dashboards/kvern.json).

## Profiling

`benchmarks/profile_engine.py` shows which operations take the time, separately for reading prompts and for writing tokens. It uses the PyTorch profiler.

```powershell
.venv\Scripts\python benchmarks/profile_engine.py --config configs/cpu.yaml
```

## Logs

Every request leaves one line when it ends, with its id, outcome, token counts and timing. Prompts and answers are never logged. `--log-format json` writes one JSON object per line for log collectors, and the Docker image uses it.
