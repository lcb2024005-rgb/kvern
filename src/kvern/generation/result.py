from dataclasses import dataclass

from kvern.generation.stopping import FinishReason


@dataclass(frozen=True)
class GenerationResult:
    token_ids: list[int]
    finish_reason: FinishReason
    # From submission to the first token, so it includes any queue time. None without a token.
    ttft_s: float | None
    decode_step_s: list[float]  # Time between one token and the next.
    queue_s: float | None  # None if it never started.
    cached_prompt_tokens: int
    kv_cache_bytes: int  # Memory reserved for this request, in whole blocks.

    @property
    def tpot_s(self) -> float | None:
        """Mean time per token after the first. None when there was only one token."""
        if not self.decode_step_s:
            return None
        return sum(self.decode_step_s) / len(self.decode_step_s)
