from collections.abc import Iterator, Set
from dataclasses import dataclass

from kvern.config import EngineConfig, SamplingParams
from kvern.generation.generator import Generator
from kvern.generation.result import GenerationResult
from kvern.generation.stopping import FinishReason
from kvern.models.executor import ModelExecutor
from kvern.models.loader import eos_token_ids, load_model, load_tokenizer
from kvern.scheduler.batching import ContinuousBatcher
from kvern.scheduler.request import validate_all
from kvern.tokenizer.tokenizer import Tokenizer


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    tpot_s: float | None
    kv_cache_bytes: int
    queue_s: float


class InferenceEngine:
    """Text in, text out. Joins the tokenizer, the model and the generation loop."""

    def __init__(self, model, tokenizer: Tokenizer, eos_token_ids: Set[int], config: EngineConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.generator = Generator(ModelExecutor(model), eos_token_ids)

    @classmethod
    def from_config(cls, config: EngineConfig) -> "InferenceEngine":
        model = load_model(config.model)
        tokenizer = Tokenizer(load_tokenizer(config.model))
        return cls(model, tokenizer, eos_token_ids(model), config)

    def _encode(self, prompt: str, chat: bool) -> list[int]:
        if chat:
            return self.tokenizer.encode_chat([{"role": "user", "content": prompt}])
        return self.tokenizer.encode(prompt)

    def generate(
        self, prompt: str, params: SamplingParams | None = None, chat: bool = True
    ) -> Completion:
        prompt_ids = self._encode(prompt, chat)
        result = self.generator.generate(prompt_ids, params or self.config.generation)
        return self._completion(prompt_ids, result)

    def generate_batch(
        self,
        prompts: list[str],
        params: SamplingParams | list[SamplingParams] | None = None,
        chat: bool = True,
    ) -> list[Completion]:
        """Run prompts with continuous batching, and return results in the order given.

        `params` is one setting for all of them, or one for each. At most
        `scheduler.max_active_requests` run at once, and the rest wait their turn.
        """
        params = self.config.generation if params is None else params
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        prompt_ids = [self._encode(prompt, chat) for prompt in prompts]
        batcher = self.new_batcher()
        validate_all(prompt_ids, params, batcher.executor)
        requests = [batcher.submit(p, s) for p, s in zip(prompt_ids, params, strict=True)]
        batcher.run()
        return [self._completion(request.prompt_ids, request.result()) for request in requests]

    def new_batcher(self) -> ContinuousBatcher:
        """An empty running batch, for callers that submit requests over time."""
        return ContinuousBatcher(
            self.generator.executor,
            self.generator.eos_token_ids,
            self.config.scheduler.max_active_requests,
        )

    def _completion(self, prompt_ids: list[int], result: GenerationResult) -> Completion:
        return Completion(
            text=self.tokenizer.decode(result.token_ids),
            finish_reason=result.finish_reason,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(result.token_ids),
            ttft_s=result.ttft_s,
            tpot_s=result.tpot_s,
            kv_cache_bytes=result.kv_cache_bytes,
            queue_s=result.queue_s,
        )

    def stream(
        self, prompt: str, params: SamplingParams | None = None, chat: bool = True
    ) -> Iterator[str]:
        token_ids = self.generator.stream(
            self._encode(prompt, chat), params or self.config.generation
        )
        return self._stream_text(token_ids)

    def _stream_text(self, token_ids: Iterator[int]) -> Iterator[str]:
        detokenizer = self.tokenizer.detokenizer()
        for token_id in token_ids:
            if text := detokenizer.add(token_id):
                yield text
        if text := detokenizer.finish():
            yield text
