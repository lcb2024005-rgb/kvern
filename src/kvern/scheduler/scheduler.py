from time import perf_counter

from kvern.cache.kv_cache import KVCache
from kvern.config import SchedulerConfig
from kvern.exceptions import QueueFullError
from kvern.scheduler.policies import POLICIES
from kvern.scheduler.request import Request


class Scheduler:
    """Decides which requests run.

    A request starts only when a slot is free and the cache has room for the longest output it
    may produce. Running requests can therefore never run out of memory. The price is that
    memory stays reserved for requests that end early.
    """

    def __init__(self, config: SchedulerConfig, cache: KVCache):
        self.config = config
        self.cache = cache
        self.waiting: list[Request] = []
        self.running: list[Request] = []

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    @property
    def queue_is_full(self) -> bool:
        return len(self.waiting) >= self.config.max_waiting_requests

    def submit(self, request: Request) -> None:
        if self.queue_is_full:
            raise QueueFullError(f"{len(self.waiting)} requests are already waiting")
        self.waiting.append(request)

    def admit(self) -> None:
        """Start waiting requests while slots and memory last."""
        score = POLICIES[self.config.policy]
        while self.waiting and len(self.running) < self.config.max_active_requests:
            now = perf_counter()
            request = min(self.waiting, key=lambda r: score(r, now))
            sequence = self.cache.open(request.prompt_ids, request.max_cached_tokens)
            if sequence is None:
                # Letting smaller requests overtake could keep this one waiting for ever.
                return
            request.sequence = sequence
            request.cached_prompt_tokens = sequence.length
            request.kv_cache_bytes = len(sequence.blocks) * self.cache.block_bytes
            request.admitted_at = now
            self.waiting.remove(request)
            self.running.append(request)

    def release_finished(self) -> None:
        for request in self.running:
            if request.finished:
                self.cache.close(request.sequence)
                request.sequence = None
        self.running = [r for r in self.running if not r.finished]
        self.waiting = [r for r in self.waiting if not r.finished]
