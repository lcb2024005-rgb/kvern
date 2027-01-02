"""Request and response bodies."""

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from kvern.config import Integer, Number, SamplingParams


def _check_text(text: str) -> str:
    try:
        text.encode()
    except UnicodeEncodeError:
        raise ValueError("Input contains half of a surrogate pair, so it is not text") from None
    return text


# JSON can carry strings that are not valid Unicode, and tokenizers fail on them.
Text = Annotated[str, AfterValidator(_check_text)]


Priority = Annotated[
    Integer,
    Field(ge=-100, le=100, description="Lower goes first. Needs the scheduling policy `priority`"),
]


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1)
    chat_template: bool = Field(
        True, description="Present the prompt as a chat message. Turn off to continue raw text"
    )
    stream: bool = False
    max_new_tokens: Integer | None = None
    temperature: Number | None = None
    top_k: Integer | None = None
    top_p: Number | None = None
    repetition_penalty: Number | None = None
    seed: Integer | None = None
    stop: list[str] | None = None
    priority: Priority = 0

    def sampling(self, defaults: SamplingParams) -> SamplingParams:
        return _merge(defaults, {name: getattr(self, name) for name in SamplingParams.model_fields})


class TextPart(BaseModel):
    type: Literal["text"]
    text: Text


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[TextPart]

    @field_validator("content")
    @classmethod
    def check_content(cls, content: str | list[TextPart]) -> str | list[TextPart]:
        return _check_text(content) if isinstance(content, str) else content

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
    # Checked here, although `SamplingParams` checks them too, so that errors use these names.
    max_tokens: Integer | None = Field(None, ge=1)
    max_completion_tokens: Integer | None = Field(None, ge=1)
    temperature: Number | None = None
    top_p: Number | None = None
    seed: Integer | None = None
    stop: str | list[str] | None = None
    stream: bool | None = False
    stream_options: StreamOptions | None = None
    # Not part of OpenAI's API, but common among open-source servers.
    top_k: Integer | None = None
    repetition_penalty: Number | None = None
    priority: Priority = 0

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

    text: Text
    chat_template: bool = False


def _merge(defaults: SamplingParams, given: dict[str, Any]) -> SamplingParams:
    """Apply what the client set on top of the configured defaults, and check the result."""
    given = {name: value for name, value in given.items() if value is not None}
    return SamplingParams.model_validate({**defaults.model_dump(), **given})
