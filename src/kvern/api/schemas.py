"""Request and response bodies."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kvern.config import SamplingParams


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    chat_template: bool = Field(
        True, description="Present the prompt as a chat message. Turn off to continue raw text"
    )
    stream: bool = False
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float | None = None
    seed: int | None = None
    stop: list[str] | None = None

    def sampling(self, defaults: SamplingParams) -> SamplingParams:
        return _merge(defaults, {name: getattr(self, name) for name in SamplingParams.model_fields})


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[TextPart]

    def as_template_input(self) -> dict[str, str]:
        text = self.content
        if not isinstance(text, str):
            text = "".join(part.text for part in text)
        return {"role": self.role, "content": text}


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    """The parts of OpenAI's chat completion request that Kvern supports.

    Unknown fields are ignored, as clients often send some. Known fields that would change the
    answer in ways Kvern cannot provide are refused.
    """

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    # Not part of OpenAI's API, but common among open-source servers.
    top_k: int | None = None
    repetition_penalty: float | None = None

    @model_validator(mode="before")
    @classmethod
    def refuse_unsupported(cls, raw: Any) -> Any:
        if isinstance(raw, dict):
            neutral = {
                "n": (None, 1),
                "presence_penalty": (None, 0),
                "frequency_penalty": (None, 0),
                "logprobs": (None, False),
                "top_logprobs": (None, 0),
                "logit_bias": (None, {}),
                "tools": (None, []),
                "functions": (None, []),
                "response_format": (None, {"type": "text"}),
            }
            for name, accepted in neutral.items():
                if raw.get(name) not in accepted:
                    raise ValueError(f"{name} is not supported")
        return raw

    def sampling(self, defaults: SamplingParams) -> SamplingParams:
        limit = self.max_completion_tokens
        return _merge(
            defaults,
            {
                "max_new_tokens": self.max_tokens if limit is None else limit,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty,
                "seed": self.seed,
                "stop": [self.stop] if isinstance(self.stop, str) else self.stop,
            },
        )


class TokenizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    chat_template: bool = False


def _merge(defaults: SamplingParams, given: dict[str, Any]) -> SamplingParams:
    """Apply what the client set on top of the configured defaults, and check the result."""
    given = {name: value for name, value in given.items() if value is not None}
    return SamplingParams.model_validate({**defaults.model_dump(), **given})
