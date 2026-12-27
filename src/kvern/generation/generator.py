from collections.abc import Iterator, Set

import torch

from kvern.cache.kv_cache import cache_size_bytes
from kvern.config import SamplingParams
from kvern.generation.padding import FILLER_ID, pad_left, position_ids
from kvern.generation.result import GenerationResult
from kvern.models.executor import ModelExecutor
from kvern.scheduler.request import Request, validate, validate_all


class Generator:
    """The autoregressive loop: run the model, choose a token, append it, repeat."""

    def __init__(self, executor: ModelExecutor, eos_token_ids: Set[int]):
        self.executor = executor
        self.eos_token_ids = eos_token_ids

    def stream(
        self, prompt_ids: list[int], params: SamplingParams, use_cache: bool = True
    ) -> Iterator[int]:
        """Yield the output token ids of one request as they are produced."""
        # Validate here, not in the loop, so a bad request fails on the call itself.
        validate(prompt_ids, params, self.executor)
        request = Request(prompt_ids, params)
        return (request.token_ids[-1] for _ in self._run([request], use_cache))

    def generate(
        self, prompt_ids: list[int], params: SamplingParams, use_cache: bool = True
    ) -> GenerationResult:
        return self.generate_batch([prompt_ids], [params], use_cache)[0]

    def generate_batch(
        self, prompts: list[list[int]], params: list[SamplingParams], use_cache: bool = True
    ) -> list[GenerationResult]:
        """Run requests as one static batch: they start together and share it until the end.

        `ContinuousBatcher` does the same work without holding slots for finished requests.
        This version stays as the simpler baseline to compare against.
        """
        validate_all(prompts, params, self.executor)
        if not prompts:
            return []
        requests = [Request(p, s) for p, s in zip(prompts, params, strict=True)]
        for _ in self._run(requests, use_cache):
            pass
        return [request.result() for request in requests]

    def _run(self, requests: list[Request], use_cache: bool) -> Iterator[None]:
        """Give every unfinished request one token per iteration, until all have finished."""
        for request in requests:
            request.admitted_at = request.submitted_at  # A static batch has no queue.
        tokens, mask = pad_left([request.prompt_ids for request in requests])
        model_input = tokens  # Prefill: whole prompts go through at once.
        cache = None

        while not all(request.finished for request in requests):
            positions = None if mask is None else position_ids(mask)[:, -model_input.shape[1] :]
            logits, cache = self.executor.forward(
                model_input, cache, use_cache, attention_mask=mask, position_ids=positions
            )
            row_bytes = cache_size_bytes(cache) // len(requests)
            next_ids = [FILLER_ID] * len(requests)
            for i, request in enumerate(requests):
                if not request.finished:
                    request.accept(logits[i : i + 1], self.eos_token_ids)
                    request.kv_cache_bytes = row_bytes
                    next_ids[i] = request.token_ids[-1]

            tokens = torch.cat([tokens, torch.tensor(next_ids).unsqueeze(1)], dim=1)
            if mask is not None:
                mask = torch.cat([mask, mask.new_ones(len(requests), 1)], dim=1)
            # Decode: with a cache only the new tokens are needed. Without one, start over.
            model_input = tokens[:, -1:] if use_cache else tokens
            yield
