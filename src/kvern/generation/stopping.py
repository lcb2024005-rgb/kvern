from collections.abc import Set
from typing import Literal

FinishReason = Literal["stop", "length", "cancelled", "error"]


def finish_reason(
    token_id: int, generated: int, max_new_tokens: int, eos_token_ids: Set[int]
) -> FinishReason | None:
    """Return why generation ends after this token, or None if it continues."""
    if token_id in eos_token_ids:
        return "stop"
    if generated >= max_new_tokens:
        return "length"
    return None
