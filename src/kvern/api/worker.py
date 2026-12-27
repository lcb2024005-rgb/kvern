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
from time import perf_counter
from typing import Literal
from uuid import uuid4

from kvern.api.metrics import Metrics
from kvern.config import SamplingParams
from kvern.engine import Completion, Generation, InferenceEngine
from kvern.exceptions import KvernError, QueueFullError

logger = logging.getLogger(__name__)

JobStatus = Literal["waiting", "running", "stop", "length", "cancelled", "error"]
REMEMBERED_JOBS = 1000  # How many finished jobs can still be looked up.


class NotReadyError(KvernError):
    """The model is still loading, failed to load, or the server is shutting down."""


class Job:
    """One request on its way through the server."""

    def __init__(self, prompt_ids: list[int], params: SamplingParams):
        self.id = f"req_{uuid4().hex}"
        self.prompt_ids = prompt_ids
        self.params = params
        self.created_at = perf_counter()
        self.generation: Generation | None = None
        self.error: Exception | None = None
        self.cancelled = False
        self._ended = False
        self._loop = asyncio.get_running_loop()
        self._changed = asyncio.Event()
        self._lock = threading.Lock()
        self._unread = ""

    @property
    def status(self) -> JobStatus:
        if self.error is not None:
            return "error"
        if self.generation is None:
            return "cancelled" if self.cancelled else "waiting"
        if reason := self.generation.finish_reason:
            return reason
        return "waiting" if self.generation.request.admitted_at is None else "running"

    @property
    def completion(self) -> Completion | None:
        """Text, token counts and timing, once the job has ended normally."""
        if self.generation is None or self.error is not None or not self._ended:
            return None
        return self.generation.completion()

    def publish(self, text: str, ended: bool = False) -> None:
        """Called by the worker. Never waits for the reader.

        Unread text is joined into one string. A reader that falls behind gets larger pieces
        later, so it cannot slow the batch down, and what it leaves unread is limited by
        `max_new_tokens`.
        """
        with self._lock:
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
        self.state: Literal["loading", "ready", "failed", "stopped"] = "loading"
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
        self._thread = threading.Thread(target=self._main, name="kvern-engine", daemon=True)

    # --- Called from the event loop ---

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 30) -> None:
        """End all jobs and wait for the thread."""
        with self._news:
            self._stopping = True
            self._news.notify()
        if self._thread.is_alive():
            self._thread.join(timeout)

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def stats(self) -> dict:
        """Numbers for people. They may be a moment out of step with each other."""
        if self.engine is None:
            return {"state": self.state}
        batcher, cache = self.engine.batcher, self.engine.cache
        used = cache.num_blocks - cache.available_blocks
        return {
            "state": self.state,
            "running_requests": len(batcher.scheduler.running),
            "waiting_requests": len(self._inbox) + len(batcher.scheduler.waiting),
            "max_active_requests": batcher.config.max_active_requests,
            "max_waiting_requests": self._max_waiting,
            "kv_cache": {
                "used_blocks": used,
                "total_blocks": cache.num_blocks,
                "used_bytes": used * cache.block_bytes,
                "total_bytes": cache.num_blocks * cache.block_bytes,
            },
        }

    def ready_engine(self) -> InferenceEngine:
        if self.state != "ready" or self._stopping:
            raise NotReadyError(f"the server is not ready: {self.state}")
        return self.engine

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> Job:
        """Queue a job. Raises at once if it could never run or if too many are waiting."""
        engine = self.ready_engine()
        engine.validate(prompt_ids, params)
        job = Job(prompt_ids, params)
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

    # --- The worker thread ---

    def _main(self) -> None:
        try:
            self.engine = self._load()
        except Exception:
            logger.exception("the model could not be loaded")
            self.state = "failed"
            self._on_load_failure()
            return
        self.state = "ready"
        logger.info("ready")
        while self._collect_news():
            try:
                self._step()
            except Exception as error:
                # `step()` contains model failures itself, so this is a bug. Drop the current
                # work, whose state is now unknown, and keep serving.
                logger.exception("unexpected error in the engine loop")
                self._end_everything(error)
        self._end_everything(NotReadyError("the server is shutting down"))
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
                    job.generation = self.engine.start(job.prompt_ids, job.params)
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
        self.metrics.step_done(self.engine.batcher.step())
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
        self.metrics.job_ended(job)
        with self._news:
            self._finished.append(job.id)
            while len(self._finished) > REMEMBERED_JOBS:
                del self._jobs[self._finished.popleft()]
        job.publish(text, ended=True)

    def _end_everything(self, error: Exception) -> None:
        self.engine.batcher.fail_all(error)
        with self._news:
            jobs = self._active + self._inbox
            self._active, self._inbox = [], []
        for job in jobs:
            self._finish(job, error=error)
