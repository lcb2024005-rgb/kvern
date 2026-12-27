from collections.abc import Iterator, Set
from dataclasses import dataclass

from kvern.config import EngineConfig, SamplingParams
from kvern.generation.generator import GenerationResult, Generator
from kvern.generation.stopping import FinishReason
from kvern.models.executor import ModelExecutor
from kvern.models.loader import eos_token_ids, load_model, load_tokenizer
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
        """Run prompts together. `params` is one setting for all of them, or one for each."""
        params = self.config.generation if params is None else params
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        prompt_ids = [self._encode(prompt, chat) for prompt in prompts]
        results = self.generator.generate_batch(prompt_ids, params)
        return [self._completion(p, r) for p, r in zip(prompt_ids, results, strict=True)]

    def _completion(self, prompt_ids: list[int], result: GenerationResult) -> Completion:
        return Completion(
            text=self.tokenizer.decode(result.token_ids),
            finish_reason=result.finish_reason,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(result.token_ids),
            ttft_s=result.ttft_s,
            tpot_s=result.tpot_s,
            kv_cache_bytes=result.kv_cache_bytes,
        )

    def stream(
        self, prompt: str, params: SamplingParams | None = None, chat: bool = True
    ) -> Iterator[str]:
        steps = self.generator.stream(self._encode(prompt, chat), params or self.config.generation)
        return self._stream_text(steps)

    def _stream_text(self, steps) -> Iterator[str]:
        detokenizer = self.tokenizer.detokenizer()
        for step in steps:
            if text := detokenizer.add(step.token_id):
                yield text
        if text := detokenizer.finish():
            yield text
