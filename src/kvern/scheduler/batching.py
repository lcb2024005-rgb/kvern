import logging
import traceback
from collections.abc import Set
from contextlib import contextmanager

from kvern.cache.kv_cache import KVCache
from kvern.config import SamplingParams, SchedulerConfig
from kvern.exceptions import InvalidRequestError, NumericalError
from kvern.generation.device_sampler import choose_tokens
from kvern.generation.stopping import FinishReason
from kvern.models.executor import ModelExecutor
from kvern.scheduler.request import Request
from kvern.scheduler.scheduler import Scheduler

logger = logging.getLogger(__name__)

GREEDY = SamplingParams(temperature=0)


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
        where = self.config.sampling
        if where == "auto":
            where = "host" if cache.keys.device.type == "cpu" else "device"
        self.samples_on_device = where == "device"
        self._steps = 0

    @property
    def has_work(self) -> bool:
        return self.scheduler.has_work

    def submit(self, prompt_ids: list[int], params: SamplingParams, priority: int = 0) -> Request:
        """Queue a request. Raises if it could never run, or if the queue is full.

        This level knows only tokens. For stop texts, use `InferenceEngine.start()`.
        """
        request = self.validate(prompt_ids, params, priority)
        self.scheduler.submit(request)
        return request

    def validate(self, prompt_ids: list[int], params: SamplingParams, priority: int = 0) -> Request:
        """Make a request without queueing it. Raises `InvalidRequestError` if it can never run."""
        request = Request(prompt_ids, params, priority)
        request.validate(self.executor, self.cache)
        if priority and self.config.policy != "priority":
            raise InvalidRequestError("priority needs a server with the scheduling policy priority")
        return request

    def end(self, request: Request, reason: FinishReason = "cancelled") -> None:
        """End a waiting or running request early, and free its memory at once."""
        if not request.finished:
            request.end(reason)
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
        others down a little for a few steps and does not stop them. Prompts take turns, so that
        a short one does not have to wait for the whole of a long one.

        A failure does not raise. It ends the requests it affected, with `finish_reason`
        "error", and everything else carries on.
        """
        self._steps += 1
        expired = self.scheduler.expire()
        self.scheduler.make_room()  # Before others start, who might take what is needed.
        before = set(self.scheduler.running)
        self.scheduler.admit()
        decoding, prefilling = [], []
        for request in self.scheduler.running:
            if request not in before:
                request.turn = self._steps
            # After an interruption, a request that writes has more than one token to read.
            writes = request.token_ids and len(request.pending_ids) == 1
            (decoding if writes else prefilling).append(request)
        got_token = []
        if decoding:
            got_token += self._advance(decoding, [r.token_ids[-1:] for r in decoding])
        if prefilling:
            prefilling.sort(key=lambda r: r.turn)
            chunks = self._prompt_chunks(prefilling)
            prefilling = prefilling[: len(chunks)]
            for request in prefilling:
                request.turn = self._steps + 0.5  # After those that joined in this step.
            got_token += self._advance(prefilling, chunks)
        self.scheduler.release_finished()
        return expired + got_token

    def _prompt_chunks(self, requests: list[Request]) -> list[list[int]]:
        """Pick the next piece of prompt for as many requests, in order, as the budget allows.

        Rows are padded to the longest, and padding costs as much as real tokens do. So the
        budget limits rows x longest row.
        """
        budget = self.config.max_prefill_tokens
        chunks = [requests[0].pending_ids[:budget]]
        for request in requests[1:]:
            rest = request.pending_ids
            longest = max(len(rest), *map(len, chunks))
            if longest * (len(chunks) + 1) > budget:
                break
            chunks.append(rest)
        return chunks

    def _advance(self, requests: list[Request], token_ids: list[list[int]]) -> list[Request]:
        """Feed new tokens to the model, and give a next token to all that are ready for one.

        Returns the requests that got a token or ended.
        """
        before = [len(r.token_ids) for r in requests]
        ready = [len(new) == len(r.pending_ids) for r, new in zip(requests, token_ids, strict=True)]
        with _failing(requests):
            if self.samples_on_device:
                self._run_on_device(requests, token_ids, ready)
            else:
                self._run(requests, token_ids, ready)
        return [
            r for r, n in zip(requests, before, strict=True) if r.finished or len(r.token_ids) > n
        ]

    def _run(self, requests, token_ids, ready) -> None:
        logits = self.executor.run(token_ids, self.cache, [r.sequence for r in requests])
        for i, request in enumerate(requests):
            with _failing([request]):
                # The executor fills all of a damaged row with NaN, so one number is enough. This
                # is checked for every piece of a prompt, not only for the last.
                _check(bool(logits[i, 0].isfinite()))
                if ready[i]:
                    request.accept(logits[i : i + 1], self.eos_token_ids)

    def _run_on_device(self, requests, token_ids, ready) -> None:
        # Rows that have more prompt to read get a greedy choice, which nobody uses.
        params = [r.params if go else GREEDY for r, go in zip(requests, ready, strict=True)]
        histories = [r.prompt_ids + r.token_ids for r in requests]
        draws = [r.sampler.draw() if go else 0.0 for r, go in zip(requests, ready, strict=True)]
        chosen = self.executor.run_and_choose(
            token_ids,
            self.cache,
            [r.sequence for r in requests],
            lambda logits: choose_tokens(logits, params, histories, draws),
        )
        for request, token_id, go in zip(requests, chosen, ready, strict=True):
            with _failing([request]):
                _check(token_id is not None)
                if go:
                    request.add_token(token_id, self.eos_token_ids)


def _check(finite: bool) -> None:
    if not finite:
        raise NumericalError("the model produced NaN or infinite numbers")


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
