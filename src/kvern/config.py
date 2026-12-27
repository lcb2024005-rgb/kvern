from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    # A misspelled option should fail loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ModelConfig(_Strict):
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"


class SamplingParams(_Strict):
    max_new_tokens: int = Field(256, ge=1)
    temperature: float = Field(0.7, ge=0, description="0 means greedy decoding")
    top_k: int = Field(50, ge=0, description="0 disables the filter")
    top_p: float = Field(0.9, gt=0, le=1, description="1 disables the filter")
    repetition_penalty: float = Field(1.0, ge=0.1, le=10, description="1 disables the penalty")
    seed: int | None = Field(None, ge=0, lt=2**63)


class SchedulerConfig(_Strict):
    max_active_requests: int = Field(4, ge=1, description="How many requests run at once")


class EngineConfig(_Strict):
    model: ModelConfig = ModelConfig()
    generation: SamplingParams = SamplingParams()
    scheduler: SchedulerConfig = SchedulerConfig()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EngineConfig":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
