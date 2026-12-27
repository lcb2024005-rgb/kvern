"""Steps between the model's scores and the choice of a token.

All take [batch, vocab] logits, or [batch, candidates] once candidates have been picked, and
return new tensors.
"""

import torch

NEG_INF = float("-inf")


def apply_repetition_penalty(
    logits: torch.Tensor, previous_ids: torch.Tensor, penalty: float
) -> torch.Tensor:
    seen = logits.gather(1, previous_ids)
    # Dividing a negative score would raise it, so negative scores are multiplied instead.
    penalised = torch.where(seen < 0, seen * penalty, seen / penalty)
    return logits.scatter(1, previous_ids, penalised)


def candidates(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the best scores in descending order and their token ids. 0 means all of them.

    The vocabulary is large and most settings keep only a few tokens, so picking those first
    is much faster than sorting everything.
    """
    vocab = logits.shape[-1]
    return logits.topk(min(top_k or vocab, vocab), dim=-1)


def apply_top_p(ordered: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of most likely tokens whose probabilities add up to at least p."""
    if p >= 1:
        return ordered
    probabilities = ordered.softmax(dim=-1)
    probability_before = probabilities.cumsum(dim=-1) - probabilities
    removed = probability_before >= p
    # The best token always stays, even when p is so small that it rounds to zero.
    removed[:, 0] = False
    return ordered.masked_fill(removed, NEG_INF)
