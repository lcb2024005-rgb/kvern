from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    # A misspelled option should fail loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ModelConfig(_Strict):
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str | None = Field(None, description="Branch, tag or commit to download")
    device: str = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"


class SamplingParams(_Strict):
    max_new_tokens: int = Field(256, ge=1)
    temperature: float = Field(0.7, ge=0, description="0 means greedy decoding")
    top_k: int = Field(50, ge=0, description="0 disables the filter")
    top_p: float = Field(0.9, gt=0, le=1, description="1 disables the filter")
    repetition_penalty: float = Field(1.0, ge=0.1, le=10, description="1 disables the penalty")
    seed: int | None = Field(None, ge=0, lt=2**63)
    stop: tuple[Annotated[str, Field(min_length=1, max_length=200)], ...] = Field(
        (), max_length=8, description="Texts that end the output. They are not included in it"
    )


class CacheConfig(_Strict):
    memory_budget_mb: int = Field(256, ge=1, description="Allocated once, at start-up")
    block_size: int = Field(16, ge=1, description="Tokens per block")
    prefix_caching: bool = Field(True, description="Reuse blocks of prompts that start alike")


class SchedulerConfig(_Strict):
    policy: Literal["fcfs", "shortest"] = "fcfs"
    max_active_requests: int = Field(4, ge=1, strict=True, description="How many run at once")
    max_waiting_requests: int = Field(64, ge=1, description="Beyond this, requests are refused")
    max_prefill_tokens: int = Field(512, ge=1, description="Prompt tokens computed per step")


class ServerConfig(_Strict):
    host: str = Field("127.0.0.1", description="0.0.0.0 accepts connections from other machines")
    port: int = Field(8000, ge=0, le=65535)
    max_body_bytes: int = Field(1_000_000, ge=1, description="Larger requests are refused")
    send_timeout_s: float = Field(30, gt=0, description="Give up on a client that stops reading")
    log_format: Literal["text", "json"] = "text"
    shutdown_timeout_s: int = Field(10, ge=1, description="Time to finish requests when stopping")


class EngineConfig(_Strict):
    model: ModelConfig = ModelConfig()
    generation: SamplingParams = SamplingParams()
    cache: CacheConfig = CacheConfig()
    scheduler: SchedulerConfig = SchedulerConfig()
    server: ServerConfig = ServerConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EngineConfig":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
