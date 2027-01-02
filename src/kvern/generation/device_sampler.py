"""Choose tokens for a whole batch at once, on the device that holds the scores.

`Sampler` works on the CPU, one request at a time. On a GPU that would mean copying the scores of
the whole vocabulary to the CPU for every token. Here only the chosen token ids have to travel.

Both give the same greedy choices and the same probabilities. They use random numbers in different
ways, so with the same seed they draw different tokens.
"""

from collections.abc import Callable

import torch

from kvern.config import SamplingParams
from kvern.generation.logits import NEG_INF, apply_repetition_penalty
from kvern.generation.sampler import MIN_TEMPERATURE

GREEDY = SamplingParams(temperature=0)


def chooser(requests: list, ready: list[bool]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return what `ModelExecutor.run_and_choose` needs to pick the next token of each request.

    Rows that are not ready, such as those with more prompt to read, get a greedy choice that
    nobody uses. They draw no random number, so their later choices stay the same.
    """
    params = [r.params if go else GREEDY for r, go in zip(requests, ready, strict=True)]
    histories = [r.prompt_ids + r.token_ids for r in requests]
    draws = [r.sampler.draw() if go else 0.0 for r, go in zip(requests, ready, strict=True)]
    return lambda logits: choose_tokens(logits, params, histories, draws)


def choose_tokens(
    logits: torch.Tensor,
    params: list[SamplingParams],
    histories: list[list[int]],
    draws: list[float],
) -> torch.Tensor:
    """Map finite logits [rows, vocab] to token ids [rows].

    Each row has its own settings, its earlier tokens, and a random number from [0, 1). That
    number comes from the request's own generator, so its neighbours have no influence on it.
    """

    def column(values, rows, dtype=torch.float64):
        return torch.tensor([values[i] for i in rows], dtype=dtype, device=logits.device)[:, None]

    penalised = [i for i, p in enumerate(params) if p.repetition_penalty != 1]
    if penalised:
        longest = max(len(histories[i]) for i in penalised)
        # Repeating a token changes nothing, because the penalty applies once.
        seen = [histories[i] + histories[i][:1] * (longest - len(histories[i])) for i in penalised]
        penalties = column([p.repetition_penalty for p in params], penalised, logits.dtype)
        logits = logits.clone()
        logits[penalised] = apply_repetition_penalty(
            logits[penalised], torch.tensor(seen, device=logits.device), penalties
        )
    chosen = logits.argmax(dim=-1)
    drawing = [i for i, p in enumerate(params) if p.temperature > MIN_TEMPERATURE]
    if drawing:
        vocab = logits.shape[-1]
        chosen[drawing] = _draw(
            logits[drawing],
            column([p.temperature for p in params], drawing),
            [min(params[i].top_k or vocab, vocab) for i in drawing],
            [params[i].top_p for i in drawing],
            column(draws, drawing),
        )
    return chosen


def _draw(logits, temperature, top_k: list[int], top_p: list[float], draw) -> torch.Tensor:
    """Pick the first token at which the summed probabilities exceed a random share of them."""
    vocab, widest = logits.shape[-1], max(top_k)
    filtered = widest < vocab or min(top_p) < 1
    if filtered:
        logits, token_ids = logits.topk(widest, dim=-1)
        ranks = torch.arange(widest, device=logits.device)
        beyond = ranks >= torch.tensor(top_k, device=logits.device)[:, None]
        logits = logits.masked_fill(beyond, NEG_INF)
    # Double precision, because small errors add up over a whole vocabulary.
    probabilities = (logits.double() / temperature).softmax(dim=-1)
    if min(top_p) < 1:
        # Rounding must not remove anything where the filter is off.
        limits = [p if p < 1 else 2.0 for p in top_p]
        limits = torch.tensor(limits, dtype=torch.float64, device=logits.device)[:, None]
        removed = probabilities.cumsum(dim=-1) - probabilities >= limits
        removed[:, 0] = False
        probabilities = probabilities.masked_fill(removed, 0)
    sums = probabilities.cumsum(dim=-1)
    total = sums[:, -1:].contiguous()
    choice = torch.searchsorted(sums, draw * total, right=True)
    # If `draw * total` rounds up to the total, take the last token that is possible at all.
    choice = torch.minimum(choice, torch.searchsorted(sums, total))
    return (token_ids.gather(1, choice) if filtered else choice).squeeze(1)
