from collections.abc import Set
from itertools import pairwise
from time import perf_counter

import torch

from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.result import GenerationResult
from kvern.generation.sampler import Sampler
from kvern.generation.stopping import FinishReason, finish_reason
from kvern.models.executor import ModelExecutor


def validate(prompt_ids: list[int], params: SamplingParams, executor: ModelExecutor) -> None:
    if not prompt_ids:
        raise InvalidRequestError("the prompt is empty")
    for token_id in prompt_ids:
        if type(token_id) is not int or not 0 <= token_id < executor.vocab_size:
            raise InvalidRequestError(
                f"token id {token_id!r} is not an integer from 0 to {executor.vocab_size - 1}"
            )
    needed = len(prompt_ids) + params.max_new_tokens
    if needed > executor.max_context:
        raise InvalidRequestError(
            f"prompt ({len(prompt_ids)}) plus max_new_tokens ({params.max_new_tokens}) "
            f"is {needed} tokens, but the model's context length is {executor.max_context}"
        )


def validate_all(
    prompts: list[list[int]], params: list[SamplingParams], executor: ModelExecutor
) -> None:
    """Check a whole batch before any of it runs."""
    if len(prompts) != len(params):
        raise InvalidRequestError(f"got {len(prompts)} prompts but {len(params)} parameter sets")
    for number, (prompt_ids, row_params) in enumerate(zip(prompts, params, strict=True), 1):
        try:
            validate(prompt_ids, row_params, executor)
        except InvalidRequestError as error:
            raise InvalidRequestError(f"prompt {number} of {len(prompts)}: {error}") from None


class Request:
    """One request: its settings, the tokens so far, and when things happened to it."""

    def __init__(self, prompt_ids: list[int], params: SamplingParams):
        self.prompt_ids = list(prompt_ids)  # Our own copy: the caller may reuse theirs.
        self.params = params
        self.token_ids: list[int] = []
        self.finish_reason: FinishReason | None = None
        self.error: Exception | None = None  # Set when finish_reason is "error".
        self.kv_cache_bytes = 0  # Its share of the batch cache now, or when it finished.
        self.submitted_at = perf_counter()
        self.admitted_at: float | None = None
        self.token_times: list[float] = []
        self._sampler = Sampler(params)
        self._history = torch.tensor([prompt_ids])  # Prompt and output, without padding.

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    def accept(self, logits: torch.Tensor, eos_token_ids: Set[int]) -> None:
        """Choose the next token from logits [1, vocab] and update the state."""
        token_id = int(self._sampler.sample(logits, self._history))
        self._history = torch.cat([self._history, torch.tensor([[token_id]])], dim=1)
        self.token_ids.append(token_id)
        self.token_times.append(perf_counter())
        self.finish_reason = finish_reason(
            token_id, len(self.token_ids), self.params.max_new_tokens, eos_token_ids
        )

    def fail(self, error: Exception) -> None:
        self.error = error
        self.finish_reason = "error"

    def result(self) -> GenerationResult:
        """Summarise a finished request, or raise the error that ended it."""
        if self.error is not None:
            raise self.error
        return GenerationResult(
            token_ids=self.token_ids,
            finish_reason=self.finish_reason,
            ttft_s=self.token_times[0] - self.submitted_at,
            decode_step_s=[after - before for before, after in pairwise(self.token_times)],
            kv_cache_bytes=self.kv_cache_bytes,
            queue_s=self.admitted_at - self.submitted_at,
        )
