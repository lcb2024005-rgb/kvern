"""What Prometheus collects. Names and meanings are listed in docs/observability.md."""

import logging
from time import perf_counter
from typing import TYPE_CHECKING

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily

from kvern.exceptions import QueueTimeoutError, RequestTimeoutError
from kvern.scheduler.request import Request

if TYPE_CHECKING:
    from kvern.api.worker import EngineWorker, Job, JobView

logger = logging.getLogger("kvern.requests")

# Wide enough for a GPU that answers in milliseconds and a laptop that needs many seconds.
TOKEN_BUCKETS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1, 2, 5)
REQUEST_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300)


class Metrics:
    """Counts and times everything. Each server has its own, so tests do not share numbers."""

    def __init__(self):
        self.registry = registry = CollectorRegistry()
        self.requests = Counter(
            "kvern_requests", "Requests that ended", ["outcome"], registry=registry
        )
        for outcome in ("stop", "length", "cancelled", "error"):
            self.requests.labels(outcome)  # Present from the start, so that rates work.
        self.rejected = Counter(
            "kvern_requests_rejected",
            "Requests refused because the queue was full",
            registry=registry,
        )
        self.timed_out = Counter(
            "kvern_requests_timed_out",
            "Requests that hit a time limit",
            ["limit"],
            registry=registry,
        )
        for limit in ("queue", "total"):
            self.timed_out.labels(limit)
        self.prompt_tokens = Counter(
            "kvern_prompt_tokens",
            "Prompt tokens of requests that produced output",
            registry=registry,
        )
        self.cached_tokens = Counter(
            "kvern_cached_prompt_tokens", "Prompt tokens found in the KV cache", registry=registry
        )
        self.generated_tokens = Counter(
            "kvern_generated_tokens", "Tokens produced", registry=registry
        )
        self.gpu_utilization = Gauge(
            "kvern_gpu_utilization_percent",
            "Percent of device time executing GPU kernels, NaN if unavailable",
            registry=registry,
        )

        def histogram(name: str, description: str, buckets: tuple) -> Histogram:
            return Histogram(name, description, buckets=buckets, registry=registry)

        self.queue_time = histogram(
            "kvern_queue_time_seconds", "Arrival until the request got a slot", REQUEST_BUCKETS
        )
        self.first_token = histogram(
            "kvern_time_to_first_token_seconds", "Arrival until the first token", REQUEST_BUCKETS
        )
        self.token_gap = histogram(
            "kvern_inter_token_latency_seconds", "Time between tokens", TOKEN_BUCKETS
        )
        self.duration = histogram(
            "kvern_request_duration_seconds", "Arrival until the request ended", REQUEST_BUCKETS
        )

    def watch(self, worker: "EngineWorker") -> None:
        """Add gauges that read the current state whenever Prometheus asks."""

        def gauge(name: str, description: str, read) -> None:
            Gauge(name, description, registry=self.registry).set_function(read)

        def value(group: str, name: str):
            return lambda: (worker.stats().get(group) or {}).get(name, 0)

        gauge("kvern_ready", "1 if requests are accepted", lambda: worker.state == "ready")
        gauge(
            "kvern_requests_running",
            "Requests in the batch",
            lambda: worker.stats().get("running_requests", 0),
        )
        gauge(
            "kvern_requests_waiting",
            "Requests in the queue",
            lambda: worker.stats().get("waiting_requests", 0),
        )
        gauge("kvern_kv_cache_used_bytes", "KV cache reserved", value("kv_cache", "used_bytes"))
        gauge("kvern_kv_cache_total_bytes", "KV cache size", value("kv_cache", "total_bytes"))
        gauge(
            "kvern_kv_cache_shared_blocks",
            "Blocks in use twice",
            value("kv_cache", "shared_blocks"),
        )
        gauge(
            "kvern_kv_cache_reusable_blocks",
            "Blocks without users that hold a known prefix",
            value("kv_cache", "reusable_blocks"),
        )
        gauge(
            "kvern_kv_cache_reserved_unused_bytes",
            "Whole blocks reserved for output that has not been written",
            value("kv_cache", "reserved_unused_bytes"),
        )
        gauge(
            "kvern_kv_cache_fragmented_bytes",
            "Unused ends of partly filled blocks",
            value("kv_cache", "fragmented_bytes"),
        )
        gauge("kvern_step_running_seconds", "Age of the current engine step", worker.step_seconds)
        self.registry.register(_Totals(worker))
        # All zero without a GPU.
        gauge(
            "kvern_gpu_memory_allocated_bytes",
            "GPU memory used by tensors",
            value("gpu_memory", "allocated_bytes"),
        )
        gauge(
            "kvern_gpu_memory_reserved_bytes",
            "GPU memory held by PyTorch",
            value("gpu_memory", "reserved_bytes"),
        )
        gauge(
            "kvern_gpu_memory_peak_bytes",
            "Most GPU memory ever used by tensors",
            value("gpu_memory", "peak_bytes"),
        )

    def step_done(self, stepped: list[Request]) -> None:
        """Record the tokens of this step. A request that failed may have got one or not."""
        for request in stepped:
            if len(request.token_ids) == request.tokens_counted:
                continue
            request.tokens_counted = len(request.token_ids)
            self.generated_tokens.inc()
            if len(request.token_times) > 1:
                self.token_gap.observe(request.token_times[-1] - request.token_times[-2])
                continue
            self.first_token.observe(request.token_times[0] - request.submitted_at)
            self.queue_time.observe(request.admitted_at - request.submitted_at)
            self.prompt_tokens.inc(len(request.prompt_ids))
            self.cached_tokens.inc(request.cached_prompt_tokens)

    def job_ended(self, job: "Job", final: "JobView") -> None:
        """Count the request, and write one line about it. The line never contains its text."""
        seconds = perf_counter() - job.created_at
        self.requests.labels(final.status).inc()
        if isinstance(job.error, QueueTimeoutError):
            self.timed_out.labels("queue").inc()
        elif isinstance(job.error, RequestTimeoutError):
            self.timed_out.labels("total").inc()
        self.duration.observe(seconds)
        fields = {
            "request_id": job.id,
            "outcome": final.status,
            "duration_ms": round(1000 * seconds, 1),
            "prompt_tokens": final.prompt_tokens,
            "completion_tokens": final.completion_tokens,
            "cached_prompt_tokens": final.cached_prompt_tokens,
        }
        if final.ttft_s is not None:
            fields["ttft_ms"] = round(1000 * final.ttft_s, 1)
        if job.error is not None:
            fields["error"] = f"{type(job.error).__name__}: {job.error}"
        logger.info("request ended", extra={"fields": fields})

    def render(self, utilization: int | None = None) -> bytes:
        self.gpu_utilization.set(float("nan") if utilization is None else utilization)
        return generate_latest(self.registry)


class _Totals:
    """Counters that the engine keeps itself, read when Prometheus asks."""

    def __init__(self, worker: "EngineWorker"):
        self._worker = worker

    def collect(self):
        stats = self._worker.stats()
        for name, description, total in (
            (
                "kvern_kv_cache_evicted_blocks",
                "Reusable blocks given up to make room",
                stats.get("kv_cache", {}).get("evicted_blocks", 0),
            ),
            (
                "kvern_preemptions",
                "Times a request gave its memory back and started over",
                stats.get("preemptions", 0),
            ),
        ):
            family = CounterMetricFamily(name, description)
            family.add_metric([], total)
            yield family
