"""Steps between the model's scores and the choice of a token.

All take [batch, vocab] logits, or [batch, candidates] once candidates have been picked, and
return new tensors.
"""

import torch
import torch.nn.functional as F

NEG_INF = float("-inf")


def apply_repetition_penalty(
    logits: torch.Tensor, previous_ids: torch.Tensor, penalty: float | torch.Tensor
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


def nucleus(
    logits: torch.Tensor, top_p: float, shortlist: int = 1024
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same as `candidates` without a limit and then `apply_top_p`, but faster.

    Sorting a whole vocabulary takes longer than running a small model. The best tokens usually
    hold `top_p` of the probability between them, and then the others need no sorting. Their
    places are filled with minus infinity, which keeps the draws of a seed the same.
    """
    vocab = logits.shape[-1]
    if vocab > shortlist:
        scores, token_ids = logits.topk(shortlist, dim=-1)
        # Shares of the whole vocabulary, not of the shortlist.
        probabilities = (scores - logits.logsumexp(dim=-1, keepdim=True)).exp()
        if (probabilities.sum(dim=-1) > top_p).all():
            padding = (0, vocab - shortlist)
            scores = _keep_first(scores, probabilities, top_p)
            return F.pad(scores, padding, value=NEG_INF), F.pad(token_ids, padding)
    scores, token_ids = candidates(logits, 0)
    return apply_top_p(scores, top_p), token_ids


def apply_top_p(ordered: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of most likely tokens whose probabilities add up to at least p."""
    return ordered if p >= 1 else _keep_first(ordered, ordered.softmax(dim=-1), p)


def _keep_first(ordered: torch.Tensor, probabilities: torch.Tensor, p: float) -> torch.Tensor:
    probability_before = probabilities.cumsum(dim=-1) - probabilities
    removed = probability_before >= p
    # The best token always stays, even when p is so small that it rounds to zero.
    removed[:, 0] = False
    return ordered.masked_fill(removed, NEG_INF)
