import logging
import traceback
from collections.abc import Set
from contextlib import contextmanager

from kvern.cache.kv_cache import KVCache
from kvern.config import SamplingParams, SchedulerConfig
from kvern.exceptions import NumericalError
from kvern.generation.stopping import FinishReason
from kvern.models.executor import ModelExecutor
from kvern.scheduler.request import Request
from kvern.scheduler.scheduler import Scheduler

logger = logging.getLogger(__name__)


class ContinuousBatcher:
    """Runs a batch whose members can change before every token.

    Call `submit()` at any time, and `step()` repeatedly while `has_work` is true. It is not
    thread-safe: one thread must make all the calls.
    """

    def __init__(
        self,
        executor: ModelExecutor,
        cache: KVCache,
        eos_token_ids: Set[int] = frozenset(),
        config: SchedulerConfig | None = None,
    ):
        self.executor = executor
        self.cache = cache
        self.eos_token_ids = eos_token_ids
        self.config = config or SchedulerConfig()
        self.scheduler = Scheduler(self.config, cache)

    @property
    def has_work(self) -> bool:
        return self.scheduler.has_work

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> Request:
        """Queue a request. Raises if it could never run, or if the queue is full.

        This level knows only tokens. For stop texts, use `InferenceEngine.start()`.
        """
        request = Request(prompt_ids, params)
        request.validate(self.executor, self.cache)
        self.scheduler.submit(request)
        return request

    def end(self, request: Request, reason: FinishReason = "cancelled") -> None:
        """End a waiting or running request early, and free its memory at once."""
        if not request.finished:
            request.finish_reason = reason
            self.scheduler.release_finished()

    def fail_all(self, error: Exception) -> list[Request]:
        """End everything after an error that `step()` could not contain."""
        requests = self.scheduler.running + self.scheduler.waiting
        for request in requests:
            request.fail(error)
        self.scheduler.release_finished()
        return requests

    def run(self) -> None:
        """Step until every submitted request has finished."""
        while self.has_work:
            self.step()

    def step(self) -> list[Request]:
        """Make one round of progress, and return the requests that got a token or ended.

        Every request that is already producing tokens gets one more. After that, prompts are
        computed, but only `max_prefill_tokens` of them, so that a long prompt slows the
        others down a little for a few steps and does not stop them.

        A failure does not raise. It ends the requests it affected, with `finish_reason`
        "error", and everything else carries on.
        """
        self.scheduler.admit()
        decoding = [r for r in self.scheduler.running if r.token_ids]
        prefilling = [r for r in self.scheduler.running if not r.token_ids]
        if decoding:
            self._advance(decoding, [r.token_ids[-1:] for r in decoding])
        if prefilling:
            chunks = self._prompt_chunks(prefilling)
            prefilling = prefilling[: len(chunks)]
            self._advance(prefilling, chunks)
        self.scheduler.release_finished()
        return decoding + [r for r in prefilling if r.token_ids or r.finished]

    def _prompt_chunks(self, requests: list[Request]) -> list[list[int]]:
        """Pick the next piece of prompt for as many requests, in order, as the budget allows.

        Rows are padded to the longest, and padding costs as much as real tokens do. So the
        budget limits rows x longest row.
        """
        budget = self.config.max_prefill_tokens
        chunks = [requests[0].prompt_ids[requests[0].sequence.length :][:budget]]
        for request in requests[1:]:
            rest = request.prompt_ids[request.sequence.length :]
            longest = max(len(rest), *map(len, chunks))
            if longest * (len(chunks) + 1) > budget:
                break
            chunks.append(rest)
        return chunks

    def _advance(self, requests: list[Request], token_ids: list[list[int]]) -> None:
        """Feed new tokens to the model, and give a next token to all that are ready for one."""
        with _failing(requests):
            logits = self.executor.run(token_ids, self.cache, [r.sequence for r in requests])
            for i, request in enumerate(requests):
                with _failing([request]):
                    # Checked for every piece of a prompt, not only the last, which is the one
                    # that is sampled from.
                    if not logits[i].isfinite().all():
                        raise NumericalError("the model produced NaN or infinite numbers")
                    everything = len(request.prompt_ids) + len(request.token_ids)
                    if request.sequence.length == everything:  # Otherwise more prompt is left.
                        request.accept(logits[i : i + 1], self.eos_token_ids)


@contextmanager
def _failing(requests: list[Request]):
    """Turn an exception into the failure of those of these requests that are unfinished."""
    try:
        yield
    except Exception as error:
        # As plain text: a log record with the exception itself would keep the tensors of the
        # failed call in memory for as long as some handler holds on to the record.
        logger.error("%d request(s) failed\n%s", len(requests), traceback.format_exc())
        for request in requests:
            if not request.finished:
                request.fail(error)
