"""What Prometheus collects. Names and meanings are listed in docs/observability.md."""

import logging
from time import perf_counter
from typing import TYPE_CHECKING

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from kvern.scheduler.request import Request

if TYPE_CHECKING:
    from kvern.api.worker import EngineWorker, Job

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

        def cache_value(name: str):
            return lambda: worker.stats().get("kv_cache", {}).get(name, 0)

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
        gauge("kvern_kv_cache_used_bytes", "KV cache reserved", cache_value("used_bytes"))
        gauge("kvern_kv_cache_total_bytes", "KV cache size", cache_value("total_bytes"))

    def step_done(self, stepped: list[Request]) -> None:
        """Record the requests that just got a token. Failed ones are among them, without one."""
        for request in stepped:
            if request.error is not None:
                continue
            self.generated_tokens.inc()
            if len(request.token_times) > 1:
                self.token_gap.observe(request.token_times[-1] - request.token_times[-2])
                continue
            self.first_token.observe(request.token_times[0] - request.submitted_at)
            self.queue_time.observe(request.admitted_at - request.submitted_at)
            self.prompt_tokens.inc(len(request.prompt_ids))
            self.cached_tokens.inc(request.cached_prompt_tokens)

    def job_ended(self, job: "Job") -> None:
        """Count the request, and write one line about it. The line never contains its text."""
        seconds = perf_counter() - job.created_at
        self.requests.labels(job.status).inc()
        self.duration.observe(seconds)
        fields = {
            "request_id": job.id,
            "outcome": job.status,
            "duration_ms": round(1000 * seconds, 1),
            "prompt_tokens": len(job.prompt_ids),
        }
        if job.generation is not None:
            request = job.generation.request
            fields["completion_tokens"] = len(request.token_ids)
            fields["cached_prompt_tokens"] = request.cached_prompt_tokens
            if request.token_times:
                wait = request.token_times[0] - request.submitted_at
                fields["ttft_ms"] = round(1000 * wait, 1)
        if job.error is not None:
            fields["error"] = f"{type(job.error).__name__}: {job.error}"
        logger.info("request ended", extra={"fields": fields})

    def render(self) -> bytes:
        return generate_latest(self.registry)
