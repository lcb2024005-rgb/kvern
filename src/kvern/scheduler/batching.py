import logging
from collections.abc import Set
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from kvern.cache.batch_cache import append_rows, keep_rows
from kvern.cache.kv_cache import cache_size_bytes
from kvern.config import SamplingParams
from kvern.generation.padding import pad_left, position_ids
from kvern.models.executor import ModelExecutor
from kvern.scheduler.request import Request, validate
from kvern.scheduler.scheduler import Scheduler

logger = logging.getLogger(__name__)


class ContinuousBatcher:
    """Runs a batch whose members can change before every token.

    Call `submit()` at any time, and `step()` repeatedly while `has_work` is true. It is not
    thread-safe: one thread must make all the calls.
    """

    def __init__(self, executor: ModelExecutor, eos_token_ids: Set[int], max_active_requests: int):
        self.executor = executor
        self.eos_token_ids = eos_token_ids
        self.scheduler = Scheduler(max_active_requests)
        # One row for each request in `rows`, in the same order.
        self.rows: list[Request] = []
        self.cache = None
        self.mask: torch.Tensor | None = None  # 1 for real cached tokens, 0 for padding.

    @property
    def has_work(self) -> bool:
        return self.scheduler.has_work

    def submit(self, prompt_ids: list[int], params: SamplingParams) -> Request:
        prompt_ids = list(prompt_ids)
        validate(prompt_ids, params, self.executor)
        request = Request(prompt_ids, params)
        self.scheduler.submit(request)
        return request

    def run(self) -> None:
        """Step until every submitted request has finished."""
        while self.has_work:
            self.step()

    def step(self) -> list[Request]:
        """Give every running request one more token, and return those requests.

        Requests that were already running decode. Newly admitted ones get a prefill of their
        own, which produces their first token, and then join the batch.

        A failure does not raise. It ends the requests it affected, with `finish_reason`
        "error", and everything else carries on.
        """
        admitted = self.scheduler.admit()
        stepped = self.rows + admitted
        if self.rows:
            self._decode()
        if admitted:
            self._prefill(admitted)
        self.scheduler.release([request for request in stepped if request.finished])
        if self.rows:
            row_bytes = cache_size_bytes(self.cache) // len(self.rows)
            for request in self.rows:
                request.kv_cache_bytes = row_bytes
        return stepped

    def _decode(self) -> None:
        rows, cache, mask = self.rows, self.cache, self.mask
        # Let go of the batch first. If the model fails part-way through, some layers of the
        # cache have grown and others have not, so it must not be used again.
        self.rows, self.cache, self.mask = [], None, None
        with _failing(rows):
            tokens = torch.tensor([[request.token_ids[-1]] for request in rows])
            mask = F.pad(mask, (0, 1), value=1)
            cache = self._forward(rows, tokens, mask, cache)
            self.rows, self.cache, self.mask = _drop_finished(rows, cache, mask)

    def _prefill(self, requests: list[Request]) -> None:
        with _failing(requests):
            tokens, mask = pad_left([request.prompt_ids for request in requests])
            if mask is None:
                mask = torch.ones_like(tokens)
            cache = self._forward(requests, tokens, mask, None)
            rows, cache, mask = _drop_finished(requests, cache, mask)
        if rows := [request for request in requests if not request.finished]:
            self._join(rows, cache, mask)

    def _join(self, rows: list[Request], cache, mask: torch.Tensor) -> None:
        if not self.rows:
            self.rows, self.cache, self.mask = rows, cache, mask
            return
        everyone = self.rows + rows
        with _failing(everyone):
            append_rows(self.cache, cache)
            width = max(self.mask.shape[1], mask.shape[1])
            self.mask = torch.cat([F.pad(m, (width - m.shape[1], 0)) for m in (self.mask, mask)])
            self.rows = everyone
        if everyone[0].finished:
            self.rows, self.cache, self.mask = [], None, None

    def _forward(self, requests: list[Request], tokens, mask, cache):
        """Run the model, hand each request its next token, and return the updated cache."""
        logits, cache = self.executor.forward(
            tokens,
            cache,
            attention_mask=mask,
            position_ids=position_ids(mask)[:, -tokens.shape[1] :],
        )
        row_bytes = cache_size_bytes(cache) // len(requests)
        for i, request in enumerate(requests):
            request.kv_cache_bytes = row_bytes
            with _failing([request]):
                request.accept(logits[i : i + 1], self.eos_token_ids)
        return cache


@contextmanager
def _failing(requests: list[Request]):
    """Turn an exception into the failure of those of these requests that are unfinished."""
    try:
        yield
    except Exception as error:
        logger.exception("%d request(s) failed", len(requests))
        for request in requests:
            if not request.finished:
                request.fail(error)


def _drop_finished(requests: list[Request], cache, mask):
    """Remove finished rows, and any leading columns that are now padding in every row."""
    keep = [i for i, request in enumerate(requests) if not request.finished]
    if len(keep) == len(requests):
        return requests, cache, mask
    if not keep:
        return [], None, None
    mask = mask[keep]
    first_column = mask.shape[1] - int(mask.sum(dim=1).max())
    keep_rows(cache, keep, first_column)
    return [requests[i] for i in keep], cache, mask[:, first_column:]
