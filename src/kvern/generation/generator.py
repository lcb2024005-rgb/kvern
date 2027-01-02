from collections.abc import Set
from time import perf_counter

from kvern.cache.kv_cache import KVCache
from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError, NumericalError
from kvern.generation.device_sampler import chooser
from kvern.generation.result import GenerationResult
from kvern.models.executor import ModelExecutor
from kvern.scheduler.request import Request


class StaticGenerator:
    """The plain way to generate: a fixed batch that starts together and ends together.

    Kvern itself serves requests with `ContinuousBatcher`. This is the simpler baseline that
    benchmarks and tests compare it with. It can also run without a cache, computing the whole
    text again for every token.
    """

    def __init__(
        self,
        executor: ModelExecutor,
        eos_token_ids: Set[int] = frozenset(),
        sampling: str = "auto",
    ):
        self.executor = executor
        self.eos_token_ids = eos_token_ids
        # The same rule as in `ContinuousBatcher`. Otherwise a comparison of the two on a GPU
        # would also compare two ways of choosing tokens.
        if sampling == "auto":
            sampling = "host" if executor.model.device.type == "cpu" else "device"
        self.samples_on_device = sampling == "device"

    def generate(
        self, prompt_ids: list[int], params: SamplingParams, use_cache: bool = True
    ) -> GenerationResult:
        return self.generate_batch([prompt_ids], [params], use_cache)[0]

    def generate_batch(
        self, prompts: list[list[int]], params: list[SamplingParams], use_cache: bool = True
    ) -> list[GenerationResult]:
        if len(prompts) != len(params):
            raise InvalidRequestError(
                f"got {len(prompts)} prompts but {len(params)} parameter sets"
            )
        if not prompts:
            return []
        requests = [Request(p, s) for p, s in zip(prompts, params, strict=True)]
        for request in requests:
            request.validate(self.executor)
            request.admitted_at = request.submitted_at = perf_counter()

        rows = [list(request.prompt_ids) for request in requests]
        cache, sequences = self._make_cache(requests) if use_cache else (None, None)
        new_tokens = rows  # Prefill: whole prompts go through at once.
        while not all(request.finished for request in requests):
            self._advance(requests, new_tokens, cache, sequences)
            for i, request in enumerate(requests):
                # A finished row keeps its place, so it goes on being computed for nothing.
                rows[i] = rows[i] + request.token_ids[-1:]
            # Decode: with a cache only the new tokens are needed. Without one, start over.
            new_tokens = [row[-1:] for row in rows] if use_cache else rows
        return [request.result() for request in requests]

    def _advance(self, requests, new_tokens, cache, sequences) -> None:
        """Run the model once, and give a token to every request that is not finished."""
        active = [not request.finished for request in requests]
        if self.samples_on_device:
            choose = chooser(requests, active)
            chosen = self.executor.run_and_choose(new_tokens, cache, sequences, choose)
            for request, token_id, go in zip(requests, chosen, active, strict=True):
                if go and token_id is None:
                    raise NumericalError("the model produced NaN or infinite numbers")
                if go:
                    request.add_token(token_id, self.eos_token_ids)
            return
        logits = self.executor.run(new_tokens, cache, sequences)
        for i, (request, go) in enumerate(zip(requests, active, strict=True)):
            if go:
                request.accept(logits[i : i + 1], self.eos_token_ids)

    def _make_cache(self, requests: list[Request]):
        steps = max(request.params.max_new_tokens for request in requests)
        lengths = [len(request.prompt_ids) + steps for request in requests]
        size = 16
        model = self.executor.model
        blocks = sum(-(-length // size) for length in lengths)
        cache = KVCache(model.config, blocks, size, model.dtype, model.device, prefix_caching=False)
        sequences = [
            cache.open(r.prompt_ids, length) for r, length in zip(requests, lengths, strict=True)
        ]
        for request, sequence in zip(requests, sequences, strict=True):
            request.kv_cache_bytes = len(sequence.blocks) * cache.block_bytes
        return cache, sequences
