"""The bridge between the asynchronous web server and the engine.

The engine blocks while it computes and is not thread-safe, so exactly one thread uses it.
Request handlers run in the event loop. They leave jobs in an inbox, and the thread sends back
text through each job.
"""

import asyncio
import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal
from uuid import uuid4

from kvern.api.metrics import Metrics
from kvern.config import SamplingParams
from kvern.engine import Generation, InferenceEngine
from kvern.exceptions import KvernError, QueueFullError, clear_tracebacks
from kvern.runtime.memory import gpu_memory

logger = logging.getLogger(__name__)

JobStatus = Literal["waiting", "running", "stop", "length", "cancelled", "error"]
REMEMBERED_JOBS = 1000  # How many finished jobs can still be looked up.


class NotReadyError(KvernError):
    """The model is still loading, failed to load, or the server is shutting down."""


@dataclass(frozen=True)
class JobView:
    """How a job is doing, in a few numbers."""

    status: JobStatus
    prompt_tokens: int
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    queue_s: float | None = None
    ttft_s: float | None = None
    tpot_s: float | None = None
    generation_s: float | None = None  # From getting a slot to the last token.


class Job:
    """One request on its way through the server.

    Finished jobs can be looked up for a while. They keep only a `JobView` and the text that
    their reader has not fetched yet. Prompt, settings, tokens and tensors are let go at the end.
    """

    def __init__(self, prompt_ids: list[int], params: SamplingParams, priority: int = 0):
        self.id = f"req_{uuid4().hex}"
        self.prompt_ids = prompt_ids
        self.params: SamplingParams | None = params
        self.priority = priority
        self.created_at = perf_counter()
        self.generation: Generation | None = None
        self.error: Exception | None = None
        self.cancelled = False
        self._prompt_tokens = len(prompt_ids)
        self._final: JobView | None = None
        self._loop = asyncio.get_running_loop()
        self._changed = asyncio.Event()
        self._lock = threading.Lock()  # Guards everything below, `_final` and `generation`.
        self._unread = ""
        self._ended = False
        self._abandoned = False

    @property
    def status(self) -> JobStatus:
        return self.view().status

    def view(self) -> JobView:
        """Describe the job. Safe to call from any thread, during its life and after."""
        with self._lock:
            return self._final or self._describe()

    def _describe(self) -> JobView:
        if self.generation is None:
            waiting = "cancelled" if self.cancelled else "waiting"
            return JobView("error" if self.error else waiting, self._prompt_tokens)
        request = self.generation.request
        if self.error is not None:
            status = "error"
        elif self.generation.finish_reason:
            status = self.generation.finish_reason
        else:
            status = "waiting" if request.admitted_at is None else "running"
        times, tpot_s = list(request.token_times), None
        if len(times) > 1:
            tpot_s = (times[-1] - times[0]) / (len(times) - 1)
        return JobView(
            status=status,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=len(request.token_ids),
            cached_prompt_tokens=request.cached_prompt_tokens,
            queue_s=request.admitted_at - request.submitted_at if request.admitted_at else None,
            ttft_s=times[0] - request.submitted_at if times else None,
            tpot_s=tpot_s,
            generation_s=times[-1] - request.admitted_at if times else None,
        )

    def finalize(self) -> JobView:
        """Called by the worker at the end. Keep the numbers, and let go of everything else."""
        with self._lock:
            self._final = self._describe()
            self.generation = None
            self.prompt_ids, self.params = [], None  # Stop texts are private too.
        if self.error is not None:
            clear_tracebacks(self.error)
        return self._final

    def abandon(self) -> None:
        """Say that nobody will read the text any more."""
        with self._lock:
            self._abandoned = True
            self._unread = ""

    def publish(self, text: str, ended: bool = False) -> None:
        """Called by the worker. Never waits for the reader.

        Unread text is joined into one string. A reader that falls behind gets larger pieces
        later, so it cannot slow the batch down, and what it leaves unread is limited by
        `max_new_tokens`.
        """
        with self._lock:
            if not self._abandoned:
                self._unread += text
            self._ended = self._ended or ended
        try:
            self._loop.call_soon_threadsafe(self._changed.set)
        except RuntimeError:
            pass  # The event loop has closed, so nobody is left to read.

    async def read(self) -> tuple[str, bool]:
        """Wait for news. Return new text, and whether it was the last."""
        while True:
            await self._changed.wait()
            self._changed.clear()
            with self._lock:
                text, self._unread, ended = self._unread, "", self._ended
            if text or ended:
                return text, ended


class EngineWorker:
    def __init__(
        self,
        load: Callable[[], InferenceEngine],
        max_waiting: int,
        metrics: Metrics | None = None,
        on_load_failure: Callable[[], None] = lambda: None,
    ):
        self.state: Literal["loading", "ready", "failed", "stopping", "stopped"]
        self.state = "loading"
        self.engine: InferenceEngine | None = None
        self._load = load
        self._max_waiting = max_waiting
        self.metrics = metrics or Metrics()
        self.metrics.watch(self)
        self._on_load_failure = on_load_failure
        self._news = threading.Condition()  # Guards everything below. Can be entered twice.
        self._inbox: list[Job] = []
        self._cancelled: list[Job] = []
        self._stopping = False
        self._jobs: dict[str, Job] = {}  # Every live job, and the most recent finished ones.
        self._finished: deque[str] = deque()
        self._active: list[Job] = []  # Used only by the worker thread.
        self._step_began: float | None = None  # Set while the engine computes.
        self._thread = threading.Thread(target=self._main, name="kvern-engine", daemon=True)

    # --- Called from the event loop ---

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 30) -> None:
        """End all jobs and wait for the thread."""
        with self._news:
            self._stopping = True
            if self.state in ("loading", "ready"):
                self.state = "stopping"
            self._news.notify()
        if self._thread.is_alive():
            self._thread.join(timeout)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def step_seconds(self) -> float:
        """How long the current step of the engine has been running. 0 between steps."""
        began = self._step_began
        return 0.0 if began is None else perf_counter() - began

    def stats(self) -> dict:
        """Numbers for people. They may be a moment out of step with each other."""
        if self.engine is None:
            return {"state": self.state}
        batcher, cache = self.engine.batcher, self.engine.cache
        used = cache.num_blocks - cache.available_blocks
        # The worker thread may change these lists at any moment, so look at copies.
        sequences = [r.sequence for r in list(batcher.scheduler.running)]
        sizes = [(len(s.blocks), s.length) for s in sequences if s is not None]
        reserved = sum(blocks - cache.blocks_for(length) for blocks, length in sizes)
        partial = sum(cache.blocks_for(length) * cache.block_size - length for _, length in sizes)
        return {
            "state": self.state,
            "running_requests": len(batcher.scheduler.running),
            "waiting_requests": len(self._inbox) + len(batcher.scheduler.waiting),
            "max_active_requests": batcher.config.max_active_requests,
            "max_waiting_requests": self._max_waiting,
            "preemptions": batcher.scheduler.preemptions,
            "step_seconds": self.step_seconds(),
            "kv_cache": {
                "used_blocks": used,
                "total_blocks": cache.num_blocks,
                "used_bytes": used * cache.block_bytes,
                "total_bytes": cache.num_blocks * cache.block_bytes,
                "bytes_per_token": cache.bytes_per_token,
                "shared_blocks": cache.allocator.shared,
                "reusable_blocks": cache.allocator.idle,
                "evicted_blocks": cache.allocator.evictions,
                # Two kinds of waste: blocks kept for later output, and unused ends of blocks.
                "reserved_unused_bytes": max(0, reserved) * cache.block_bytes,
                "fragmented_bytes": max(0, partial) * cache.bytes_per_token,
            },
            "gpu_memory": gpu_memory(self.engine.model.device),
        }

    def ready_engine(self) -> InferenceEngine:
        if self.state != "ready":
            raise NotReadyError(f"the server is not ready: {self.state}")
        return self.engine

    def submit(self, prompt_ids: list[int], params: SamplingParams, priority: int = 0) -> Job:
        """Queue a job. Raises at once if it could never run or if too many are waiting."""
        engine = self.ready_engine()
        engine.validate(prompt_ids, params, priority)
        job = Job(prompt_ids, params, priority)
        with self._news:
            waiting = len(self._inbox) + len(engine.batcher.scheduler.waiting)
            if waiting >= self._max_waiting:
                self.metrics.rejected.inc()
                raise QueueFullError(f"{waiting} requests are already waiting")
            if self._stopping:
                raise NotReadyError("the server is shutting down")
            self._inbox.append(job)
            self._jobs[job.id] = job
            self._news.notify()
        return job

    def find(self, job_id: str) -> Job | None:
        with self._news:
            return self._jobs.get(job_id)

    def cancel(self, job: Job) -> None:
        """Ask for a job to end. Harmless if it already has."""
        with self._news:
            job.cancelled = True
            self._cancelled.append(job)
            self._news.notify()

    def release(self, job: Job) -> None:
        """Say that the client is gone or has everything. Ends the job if it still runs."""
        job.abandon()
        self.cancel(job)

    # --- The worker thread ---

    def _main(self) -> None:
        try:
            self.engine = self._load()
        except Exception:
            logger.exception("the model could not be loaded")
            self.state = "failed"
            self._on_load_failure()
            return
        with self._news:
            if not self._stopping:
                self.state = "ready"
                logger.info("ready")
        while self._collect_news():
            try:
                self._step()
            except Exception as error:
                # `step()` contains model failures itself, so this is a bug. Drop the current
                # work, whose state is now unknown, and keep serving.
                logger.exception("unexpected error in the engine loop")
                self._fail_started(error)
        self._fail_everything(NotReadyError("the server is shutting down"))
        self.state = "stopped"

    def _collect_news(self) -> bool:
        """Take in new and cancelled jobs, sleeping while there is nothing to do."""
        batcher = self.engine.batcher
        with self._news:
            while not (self._inbox or self._cancelled or self._stopping or batcher.has_work):
                self._news.wait()
            if self._stopping:
                return False
            # Start jobs while holding the lock, so that `submit` always counts them once.
            for job in self._inbox:
                if job.cancelled:
                    self._finish(job)
                    continue
                try:
                    job.generation = self.engine.start(job.prompt_ids, job.params, job.priority)
                    # Include the time it spent in the inbox.
                    job.generation.request.submitted_at = job.created_at
                    self._active.append(job)
                except Exception as error:
                    self._finish(job, error=error)
            self._inbox.clear()
            cancelled, self._cancelled = self._cancelled, []
        for job in cancelled:
            if job.generation is not None:
                batcher.end(job.generation.request)
        return True

    def _step(self) -> None:
        self._step_began = perf_counter()
        try:
            stepped = self.engine.batcher.step()
        finally:
            self._step_began = None
        self.metrics.step_done(stepped)
        for job in list(self._active):
            text = job.generation.read()
            if job.generation.done:
                job.error = job.generation.request.error
                self._active.remove(job)
                self._finish(job, text)
            elif text:
                job.publish(text)

    def _finish(self, job: Job, text: str = "", error: Exception | None = None) -> None:
        """Record the end of a job, and then tell its reader."""
        job.error = job.error or error
        self.metrics.job_ended(job, job.finalize())
        with self._news:
            self._finished.append(job.id)
            while len(self._finished) > REMEMBERED_JOBS:
                del self._jobs[self._finished.popleft()]
        job.publish(text, ended=True)

    def _fail_started(self, error: Exception) -> None:
        """End all jobs that the engine knows of. Those in the inbox still have their chance."""
        if self._active:
            self.engine.batcher.fail_all(error)
        jobs, self._active = self._active, []
        for job in jobs:
            self._finish(job, error=error)

    def _fail_everything(self, error: Exception) -> None:
        self._fail_started(error)
        with self._news:
            jobs, self._inbox = self._inbox, []
        for job in jobs:
            self._finish(job, error=error)
