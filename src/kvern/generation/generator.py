from collections.abc import Iterator, Set
from dataclasses import dataclass
from time import perf_counter

import torch

from kvern.cache.kv_cache import cache_size_bytes
from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.padding import FILLER_ID, pad_left, position_ids
from kvern.generation.sampler import Sampler
from kvern.generation.stopping import FinishReason, finish_reason
from kvern.models.executor import ModelExecutor
from kvern.runtime.device import synchronize


@dataclass(frozen=True)
class TokenStep:
    token_id: int
    seconds: float  # Forward pass plus sampling. For the first token this is the prefill.
    kv_cache_bytes: int  # This request's share of the batch cache, padding included.
    finish_reason: FinishReason | None


@dataclass(frozen=True)
class GenerationResult:
    token_ids: list[int]
    finish_reason: FinishReason
    ttft_s: float
    decode_step_s: list[float]
    kv_cache_bytes: int

    @property
    def tpot_s(self) -> float | None:
        """Mean time per token after the first. None when there was only one token."""
        if not self.decode_step_s:
            return None
        return sum(self.decode_step_s) / len(self.decode_step_s)


class _Row:
    """The state of one request inside a batch."""

    def __init__(self, prompt_ids: list[int], params: SamplingParams):
        self.params = params
        self.sampler = Sampler(params)
        self.history = torch.tensor([prompt_ids])  # Without padding.
        self.generated = 0
        self.finish_reason: FinishReason | None = None

    def accept(self, logits: torch.Tensor, eos_token_ids: Set[int]) -> int:
        """Choose this row's next token from logits [1, vocab] and update its state."""
        token_id = int(self.sampler.sample(logits, self.history))
        self.history = torch.cat([self.history, torch.tensor([[token_id]])], dim=1)
        self.generated += 1
        self.finish_reason = finish_reason(
            token_id, self.generated, self.params.max_new_tokens, eos_token_ids
        )
        return token_id


class Generator:
    """The autoregressive loop: run the model, choose a token, append it, repeat."""

    def __init__(self, executor: ModelExecutor, eos_token_ids: Set[int]):
        self.executor = executor
        self.eos_token_ids = eos_token_ids

    def _validate(self, prompt_ids: list[int], params: SamplingParams) -> None:
        if not prompt_ids:
            raise InvalidRequestError("the prompt is empty")
        needed, limit = len(prompt_ids) + params.max_new_tokens, self.executor.max_context
        if needed > limit:
            raise InvalidRequestError(
                f"prompt ({len(prompt_ids)}) plus max_new_tokens ({params.max_new_tokens}) "
                f"is {needed} tokens, but the model's context length is {limit}"
            )

    def stream(
        self, prompt_ids: list[int], params: SamplingParams, use_cache: bool = True
    ) -> Iterator[TokenStep]:
        # Validate here, not in the loop, so a bad request fails on the call itself.
        self._validate(prompt_ids, params)
        return (steps[0] for steps in self._run([prompt_ids], [params], use_cache))

    def generate(
        self, prompt_ids: list[int], params: SamplingParams, use_cache: bool = True
    ) -> GenerationResult:
        return _collect(list(self.stream(prompt_ids, params, use_cache)))

    def generate_batch(
        self, prompts: list[list[int]], params: list[SamplingParams], use_cache: bool = True
    ) -> list[GenerationResult]:
        """Run several requests together. Each has its own settings, limit and end point."""
        if len(prompts) != len(params):
            raise InvalidRequestError(
                f"got {len(prompts)} prompts but {len(params)} parameter sets"
            )
        for number, (prompt_ids, row_params) in enumerate(zip(prompts, params, strict=True), 1):
            try:
                self._validate(prompt_ids, row_params)
            except InvalidRequestError as error:
                raise InvalidRequestError(f"prompt {number} of {len(prompts)}: {error}") from None
        if not prompts:
            return []
        rows: list[list[TokenStep]] = [[] for _ in prompts]
        for steps in self._run(prompts, params, use_cache):
            for row, step in zip(rows, steps, strict=True):
                if step is not None:
                    row.append(step)
        return [_collect(row) for row in rows]

    def _run(self, prompts, params, use_cache) -> Iterator[list[TokenStep | None]]:
        """Yield one entry per row and step. A row that has already finished gives None.

        This is static batching: a finished row keeps its slot, and its cache, until the
        longest request in the batch is done.
        """
        rows = [_Row(p, s) for p, s in zip(prompts, params, strict=True)]
        tokens, mask = pad_left(prompts)
        model_input = tokens  # Prefill: whole prompts go through at once.
        cache = None

        while any(row.finish_reason is None for row in rows):
            started = perf_counter()
            positions = None if mask is None else position_ids(mask)[:, -model_input.shape[1] :]
            logits, cache = self.executor.forward(
                model_input, cache, use_cache, attention_mask=mask, position_ids=positions
            )
            active = [row.finish_reason is None for row in rows]
            next_ids = [
                row.accept(logits[i : i + 1], self.eos_token_ids) if active[i] else FILLER_ID
                for i, row in enumerate(rows)
            ]
            synchronize(self.executor.device)
            seconds = perf_counter() - started

            tokens = torch.cat([tokens, torch.tensor(next_ids).unsqueeze(1)], dim=1)
            if mask is not None:
                mask = torch.cat([mask, mask.new_ones(len(rows), 1)], dim=1)
            # Decode: with a cache only the new tokens are needed. Without one, start over.
            model_input = tokens[:, -1:] if use_cache else tokens
            row_bytes = cache_size_bytes(cache) // len(rows)
            yield [
                TokenStep(next_ids[i], seconds, row_bytes, row.finish_reason) if active[i] else None
                for i, row in enumerate(rows)
            ]


def _collect(steps: list[TokenStep]) -> GenerationResult:
    return GenerationResult(
        token_ids=[step.token_id for step in steps],
        finish_reason=steps[-1].finish_reason,
        ttft_s=steps[0].seconds,
        decode_step_s=[step.seconds for step in steps[1:]],
        kv_cache_bytes=steps[-1].kv_cache_bytes,
    )
