"""Transformations of next-token logits. All take [batch, vocab] and return a new tensor."""

import torch

NEG_INF = float("-inf")


def apply_repetition_penalty(
    logits: torch.Tensor, previous_ids: torch.Tensor, penalty: float
) -> torch.Tensor:
    seen = logits.gather(1, previous_ids)
    # Dividing a negative score would raise it, so negative scores are multiplied instead.
    penalised = torch.where(seen < 0, seen * penalty, seen / penalty)
    return logits.scatter(1, previous_ids, penalised)


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return logits / temperature


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k == 0 or k >= logits.shape[-1]:
        return logits
    smallest_kept = logits.topk(k, dim=-1).values[:, -1:]
    return logits.masked_fill(logits < smallest_kept, NEG_INF)


def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of most likely tokens whose probabilities add up to at least p."""
    if p >= 1:
        return logits
    ordered, order = logits.sort(dim=-1, descending=True)
    probabilities = ordered.softmax(dim=-1)
    probability_before = probabilities.cumsum(dim=-1) - probabilities
    # The first token has nothing before it, so at least one token always survives.
    ordered = ordered.masked_fill(probability_before >= p, NEG_INF)
    return logits.scatter(1, order, ordered)
