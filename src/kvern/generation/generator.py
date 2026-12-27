from collections.abc import Iterator, Set
from dataclasses import dataclass
from time import perf_counter

import torch

from kvern.cache.kv_cache import cache_size_bytes
from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.sampler import Sampler
from kvern.generation.stopping import FinishReason, finish_reason
from kvern.models.executor import ModelExecutor
from kvern.runtime.device import synchronize


@dataclass(frozen=True)
class TokenStep:
    token_id: int
    seconds: float  # Forward pass plus sampling. For the first token this is the prefill.
    kv_cache_bytes: int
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
        return self._run(prompt_ids, params, use_cache)

    def _run(self, prompt_ids, params, use_cache) -> Iterator[TokenStep]:
        sampler = Sampler(params)
        tokens = torch.tensor([prompt_ids])
        model_input = tokens  # Prefill: the whole prompt goes through at once.
        cache = None
        generated = 0
        reason = None

        while reason is None:
            started = perf_counter()
            logits, cache = self.executor.forward(model_input, cache, use_cache)
            next_id = int(sampler.sample(logits, tokens))
            synchronize(self.executor.device)
            seconds = perf_counter() - started

            generated += 1
            tokens = torch.cat([tokens, torch.tensor([[next_id]])], dim=1)
            # Decode: with a cache only the new token is needed. Without one, start over.
            model_input = tokens[:, -1:] if use_cache else tokens
            reason = finish_reason(next_id, generated, params.max_new_tokens, self.eos_token_ids)
            yield TokenStep(next_id, seconds, cache_size_bytes(cache), reason)

    def generate(
        self, prompt_ids: list[int], params: SamplingParams, use_cache: bool = True
    ) -> GenerationResult:
        steps = list(self.stream(prompt_ids, params, use_cache))
        return GenerationResult(
            token_ids=[step.token_id for step in steps],
            finish_reason=steps[-1].finish_reason,
            ttft_s=steps[0].seconds,
            decode_step_s=[step.seconds for step in steps[1:]],
            kv_cache_bytes=steps[-1].kv_cache_bytes,
        )
