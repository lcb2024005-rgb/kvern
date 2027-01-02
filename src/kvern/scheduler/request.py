from collections.abc import Callable, Set
from itertools import count, pairwise
from time import perf_counter

import torch

from kvern.cache.kv_cache import KVCache, Sequence
from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError, clear_tracebacks
from kvern.generation.result import GenerationResult
from kvern.generation.sampler import Sampler
from kvern.generation.stopping import FinishReason, finish_reason
from kvern.models.executor import ModelExecutor

_numbers = count(1)


class Request:
    """One request: its settings, the tokens so far, and when things happened to it."""

    def __init__(self, prompt_ids: list[int], params: SamplingParams, priority: int = 0):
        self.number = next(_numbers)
        self.prompt_ids = list(prompt_ids)  # Our own copy: the caller may reuse theirs.
        self.params = params
        self.priority = priority  # Lower numbers go first, under the policy `priority`.
        self.token_ids: list[int] = []
        self.finish_reason: FinishReason | None = None
        self.error: Exception | None = None  # Set when finish_reason is "error".

        self.sequence: Sequence | None = None  # Its cached tokens, while it is running.
        self.cached_prompt_tokens = 0
        self.kv_cache_bytes = 0  # The most it ever held.
        self.overtaken = 0  # How many later requests started while this one lacked memory.
        self.preemptions = 0  # How often it had to give its memory back and start over.
        self.turn = 0.0  # When its prompt was last worked on. The lowest goes next.

        self.submitted_at = perf_counter()
        self.admitted_at: float | None = None
        self.token_times: list[float] = []
        # Called after each token. It may end the request, or fail it by raising.
        self.on_token: Callable[[], None] | None = None
        self.tokens_counted = 0  # How many of `token_ids` the metrics have seen.

        self.sampler = Sampler(params)

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None

    @property
    def pending_ids(self) -> list[int]:
        """The tokens that the model has to read before it can give the next one."""
        done, prompt = self.sequence.length, len(self.prompt_ids)
        if done >= prompt:
            return self.token_ids[done - prompt :]
        return self.prompt_ids[done:] + self.token_ids

    @property
    def max_cached_tokens(self) -> int:
        """The most tokens its cache can ever hold. The final token is never fed back."""
        return len(self.prompt_ids) + self.params.max_new_tokens - 1

    def validate(self, executor: ModelExecutor, cache: KVCache | None = None) -> None:
        """Raise if this request could never run, however long it waited."""
        if not self.prompt_ids:
            raise InvalidRequestError("the prompt is empty")
        for token_id in self.prompt_ids:
            if type(token_id) is not int or not 0 <= token_id < executor.vocab_size:
                raise InvalidRequestError(
                    f"token id {token_id!r} is not an integer from 0 to {executor.vocab_size - 1}"
                )
        described = (
            f"the prompt of {len(self.prompt_ids)} tokens "
            f"plus up to {self.params.max_new_tokens} new ones"
        )
        needed = len(self.prompt_ids) + self.params.max_new_tokens
        if needed > executor.max_context:
            raise InvalidRequestError(
                f"{described} is {needed} tokens, but the context length is {executor.max_context}"
            )
        if cache and cache.blocks_for(self.max_cached_tokens) > cache.num_blocks:
            raise InvalidRequestError(
                f"{described} is {needed} tokens, but the whole KV cache "
                f"holds only {cache.num_blocks * cache.block_size}"
            )

    def accept(self, logits: torch.Tensor, eos_token_ids: Set[int]) -> None:
        """Choose the next token from logits [1, vocab] and update the state."""
        history = None
        if self.params.repetition_penalty != 1:
            history = torch.tensor([self.prompt_ids + self.token_ids])
        self.add_token(int(self.sampler.sample(logits, history)), eos_token_ids)

    def add_token(self, token_id: int, eos_token_ids: Set[int]) -> None:
        """Take in the next token, and see whether it is the last."""
        self.token_ids.append(token_id)
        self.token_times.append(perf_counter())
        self.finish_reason = finish_reason(
            token_id, len(self.token_ids), self.params.max_new_tokens, eos_token_ids
        )
        if self.on_token is not None:
            try:
                self.on_token()
            except Exception:
                # Even if this was the last token: without its text, the request has failed.
                self.finish_reason = None
                raise

    def fail(self, error: Exception) -> None:
        clear_tracebacks(error)
        self.error = error
        self.end("error")

    def end(self, reason: FinishReason) -> None:
        self.finish_reason = reason
        self.on_token = None  # It refers back to this request, which would keep both in memory.

    def result(self) -> GenerationResult:
        """Summarise a finished request, or raise the error that ended it."""
        if self.error is not None:
            raise self.error
        if not self.finished:
            raise RuntimeError("the request has not finished yet")
        return GenerationResult(
            token_ids=list(self.token_ids),
            finish_reason=self.finish_reason,
            ttft_s=self.token_times[0] - self.submitted_at if self.token_times else None,
            decode_step_s=[after - before for before, after in pairwise(self.token_times)],
            queue_s=self.admitted_at - self.submitted_at if self.admitted_at else None,
            cached_prompt_tokens=self.cached_prompt_tokens,
            kv_cache_bytes=self.kv_cache_bytes,
        )
