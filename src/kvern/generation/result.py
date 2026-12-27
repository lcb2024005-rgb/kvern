from dataclasses import dataclass

from kvern.generation.stopping import FinishReason


@dataclass(frozen=True)
class GenerationResult:
    token_ids: list[int]
    finish_reason: FinishReason
    ttft_s: float  # From submission to the first token, so it includes any queue time.
    decode_step_s: list[float]  # Time between one token and the next.
    kv_cache_bytes: int
    queue_s: float = 0.0

    @property
    def tpot_s(self) -> float | None:
        """Mean time per token after the first. None when there was only one token."""
        if not self.decode_step_s:
            return None
        return sum(self.decode_step_s) / len(self.decode_step_s)
