from time import perf_counter

from kvern.cache.kv_cache import KVCache
from kvern.config import SchedulerConfig
from kvern.exceptions import QueueFullError, QueueTimeoutError, RequestTimeoutError
from kvern.scheduler.policies import POLICIES
from kvern.scheduler.request import Request


class Scheduler:
    """Decides which requests run.

    With the reservation `full`, a request starts only when a slot is free and the cache has room
    for the longest output it may produce. Running requests can therefore never run out of
    memory. The price is that memory stays reserved for requests that end early.

    With `incremental`, a request starts when its prompt fits, and gets more blocks as it grows.
    When none are left, the request that started last gives all of its blocks back, returns to
    the front of the queue and later computes its tokens again. The oldest one is never
    interrupted, and every request fits into the cache alone, so there is always progress.
    """

    def __init__(self, config: SchedulerConfig, cache: KVCache):
        self.config = config
        self.cache = cache
        self.waiting: list[Request] = []
        self.running: list[Request] = []  # In the order they were started.
        self.preemptions = 0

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
        while self.waiting and len(self.running) < self.config.max_active_requests:
            if not self._start_one():
                return

    def _start_one(self) -> bool:
        """Start the first waiting request that fits.

        Letting smaller requests overtake could keep a large one waiting for ever. So each may
        be overtaken only `max_overtakes` times, and after that nobody passes it.
        """
        score, now = POLICIES[self.config.policy], perf_counter()
        overtaken = []
        for request in sorted(self.waiting, key=lambda r: score(r, now)):
            if self._start(request, now):
                for other in overtaken:
                    other.overtaken += 1
                return True
            if request.overtaken >= self.config.max_overtakes:
                return False
            overtaken.append(request)
        return False

    def _start(self, request: Request, now: float) -> bool:
        tokens = request.max_cached_tokens
        spare = 0
        if self.config.reservation == "incremental":
            tokens = len(request.prompt_ids) + len(request.token_ids)
            # Without a block to spare for each, someone would be interrupted almost at once.
            spare = len(self.running)
        # Reading the prompt may reveal that it is partly cached, but takes time. Skip it for
        # requests that would not fit even then.
        cacheable = len(request.prompt_ids) + len(request.token_ids)
        fresh = self.cache.blocks_for(tokens) - cacheable // self.cache.block_size
        if fresh + spare > self.cache.available_blocks:
            return False
        sequence = self.cache.open(request.prompt_ids + request.token_ids, tokens)
        if sequence is None:
            return False
        if self.cache.available_blocks < spare:
            self.cache.close(sequence)
            return False
        request.sequence = sequence
        if request.admitted_at is None:
            request.admitted_at = now
            request.cached_prompt_tokens = sequence.length
        self._note_size(request)
        self.waiting.remove(request)
        self.running.append(request)
        return True

    def make_room(self) -> None:
        """Give every request that writes a place for its next token, interrupting others."""
        if self.config.reservation == "full":
            return
        for request in list(self.running):
            while request.sequence is not None:  # Otherwise it was interrupted itself.
                needed = len(request.prompt_ids) + len(request.token_ids)
                if self.cache.grow(request.sequence, needed):
                    self._note_size(request)
                    break
                self._preempt(self.running[-1])

    def _preempt(self, request: Request) -> None:
        self.cache.close(request.sequence)
        request.sequence = None
        request.preemptions += 1
        self.preemptions += 1
        self.running.remove(request)
        self.waiting.insert(0, request)

    def _note_size(self, request: Request) -> None:
        size = len(request.sequence.blocks) * self.cache.block_bytes
        request.kv_cache_bytes = max(request.kv_cache_bytes, size)

    def expire(self) -> list[Request]:
        """End the requests that have waited or run for too long, and return them."""
        queue, total = self.config.max_queue_seconds, self.config.max_request_seconds
        if queue is None and total is None:
            return []
        now, expired = perf_counter(), []
        for request in self.waiting + self.running:
            age = now - request.submitted_at
            if total is not None and age > total:
                request.fail(RequestTimeoutError(f"the request took longer than {total:g} s"))
            elif queue is not None and request.admitted_at is None and age > queue:
                request.fail(QueueTimeoutError(f"the request waited longer than {queue:g} s"))
            else:
                continue
            expired.append(request)
        if expired:
            self.release_finished()
        return expired

    def release_finished(self) -> None:
        for request in self.running:
            if request.finished:
                self.cache.close(request.sequence)
                request.sequence = None
        self.running = [r for r in self.running if not r.finished]
        self.waiting = [r for r in self.waiting if not r.finished]
