from collections.abc import Iterator
from dataclasses import dataclass

from kvern.cache.kv_cache import KVCache
from kvern.config import EngineConfig, SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.stopping import FinishReason
from kvern.models.executor import ModelExecutor
from kvern.models.loader import load_model, load_tokenizer
from kvern.models.qwen import QwenModel
from kvern.scheduler.batching import ContinuousBatcher
from kvern.scheduler.request import Request
from kvern.tokenizer.text_stream import TextStream
from kvern.tokenizer.tokenizer import Tokenizer


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: FinishReason
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int
    queue_s: float | None
    ttft_s: float | None
    tpot_s: float | None


class Generation:
    """A request together with the text it has produced so far.

    Every token is turned into text as soon as it is chosen, whether or not anybody reads. A
    stop text therefore always ends the work, and a failure here affects only this request.
    """

    def __init__(self, stream: TextStream, request: Request):
        self.request = request
        self.text = ""
        self._stream = stream
        self._decoded = 0  # How many tokens are part of `text` by now.
        self._returned = 0  # How much of `text` has been returned by `read()`.
        self._complete = False  # True once `text` can no longer grow.
        self.done = False  # True once `read()` has returned the last of the text.
        request.on_token = self._decode

    @property
    def finish_reason(self) -> FinishReason | None:
        return self.request.finish_reason

    def read(self) -> str:
        """Return the text of tokens that arrived since the last call. Never waits."""
        self._catch_up()
        new = self.text[self._returned :]
        self._returned = len(self.text)
        self.done = self._complete
        return new

    def _decode(self) -> None:
        """Bring `text` up to date with the tokens, and end the request at a stop text."""
        request = self.request
        if self._complete:
            return
        if request.error is None:
            while self._decoded < len(request.token_ids) and not self._stream.stopped:
                self.text += self._stream.add(request.token_ids[self._decoded])
                self._decoded += 1
            if request.finished:
                self.text += self._stream.finish()
            if self._stream.stopped:
                # Also when this token was the last one allowed.
                request.finish_reason = "stop"
        if request.finished:
            self._complete = True
            request.on_token = None

    def _catch_up(self) -> None:
        """Release the text that was held back, if the request ended without a new token."""
        try:
            self._decode()
        except Exception as error:
            self.request.fail(error)
            self._complete = True

    def completion(self) -> Completion:
        """Summarise a finished generation, or raise the error that ended it."""
        self._catch_up()
        result = self.request.result()
        return Completion(
            text=self.text,
            finish_reason=self.finish_reason,
            prompt_tokens=len(self.request.prompt_ids),
            completion_tokens=len(result.token_ids),
            cached_prompt_tokens=result.cached_prompt_tokens,
            queue_s=result.queue_s,
            ttft_s=result.ttft_s,
            tpot_s=result.tpot_s,
        )


class InferenceEngine:
    """Text in, text out. Owns the model, the KV cache and the running batch.

    Not thread-safe. The HTTP server gives it a thread of its own.
    """

    def __init__(self, model: QwenModel, tokenizer: Tokenizer, config: EngineConfig | None = None):
        self.config = config = config or EngineConfig()
        self.model = model
        self.tokenizer = tokenizer
        self.cache = KVCache.within_budget(
            model.config,
            config.cache.memory_budget_mb * 2**20,
            config.cache.block_size,
            model.dtype,
            device=model.device,
            prefix_caching=config.cache.prefix_caching,
        )
        self.batcher = ContinuousBatcher(
            ModelExecutor(model, config.scheduler.max_sequence_length),
            self.cache,
            model.config.eos_token_ids,
            config.scheduler,
        )

    @classmethod
    def from_config(cls, config: EngineConfig) -> "InferenceEngine":
        return cls(load_model(config.model), Tokenizer(load_tokenizer(config.model)), config)

    def encode(self, prompt: str, chat: bool = True) -> list[int]:
        if chat:
            return self.tokenizer.encode_chat([{"role": "user", "content": prompt}])
        return self.tokenizer.encode(prompt)

    def validate(self, prompt_ids: list[int], params: SamplingParams, priority: int = 0) -> None:
        """Raise `InvalidRequestError` if this request could never run."""
        self.batcher.validate(prompt_ids, params, priority)

    def start(
        self, prompt_ids: list[int], params: SamplingParams | None = None, priority: int = 0
    ) -> Generation:
        """Queue a request. Something must call `batcher.step()` for it to make progress."""
        params = params or self.config.generation
        # Made first: if it fails, no request may stay in the queue that nobody owns.
        stream = TextStream(self.tokenizer, params.stop)
        return Generation(stream, self.batcher.submit(prompt_ids, params, priority))

    def stream(
        self, prompt: str, params: SamplingParams | None = None, chat: bool = True
    ) -> Iterator[str]:
        """Yield text as it is produced. Leaving the loop early cancels the request.

        A bad request fails on the call itself. A good one is queued when reading starts, so
        a stream that is never read takes up nothing.
        """
        prompt_ids, params = self.encode(prompt, chat), params or self.config.generation
        self.validate(prompt_ids, params)
        return self._stream(prompt_ids, params)

    def _stream(self, prompt_ids: list[int], params: SamplingParams) -> Iterator[str]:
        generation = self.start(prompt_ids, params)
        try:
            while not generation.done:
                if text := generation.read():
                    yield text
                # While this was paused, another stream may have stepped it to its end.
                if not generation.request.finished:
                    self.batcher.step()
            if generation.request.error is not None:
                raise generation.request.error
        finally:
            self.batcher.end(generation.request)

    def generate(
        self, prompt: str, params: SamplingParams | None = None, chat: bool = True
    ) -> Completion:
        return self.generate_batch([prompt], params, chat)[0]

    def generate_batch(
        self,
        prompts: list[str],
        params: SamplingParams | list[SamplingParams] | None = None,
        chat: bool = True,
    ) -> list[Completion]:
        """Run any number of prompts, and return the results in the order given.

        `params` is one setting for all of them, or one for each. At most
        `scheduler.max_active_requests` run at once, and the rest wait their turn.
        """
        params = self.config.generation if params is None else params
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        if len(prompts) != len(params):
            raise InvalidRequestError(
                f"got {len(prompts)} prompts but {len(params)} parameter sets"
            )
        jobs = [(self.encode(p, chat), s) for p, s in zip(prompts, params, strict=True)]
        for number, (prompt_ids, job_params) in enumerate(jobs, 1):
            try:
                self.validate(prompt_ids, job_params)
            except InvalidRequestError as error:
                raise InvalidRequestError(f"prompt {number} of {len(jobs)}: {error}") from None

        generations: list[Generation] = []
        try:
            while len(generations) < len(jobs) or not all(g.done for g in generations):
                while len(generations) < len(jobs) and not self.batcher.scheduler.queue_is_full:
                    generations.append(self.start(*jobs[len(generations)]))
                self.batcher.step()
                for generation in generations:
                    generation.read()
            return [generation.completion() for generation in generations]
        finally:
            for generation in generations:
                self.batcher.end(generation.request)
