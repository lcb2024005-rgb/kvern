"""Choosing tokens for a whole batch, compared with the one-by-one sampler and exact numbers."""

import random

import pytest
import torch

from kvern.config import SamplingParams
from kvern.generation.device_sampler import choose_tokens
from kvern.generation.logits import apply_top_p, candidates
from kvern.generation.sampler import Sampler


def exact_probabilities(logits, params):
    """What the filters leave, computed the plain way: sort everything, then filter."""
    scores, token_ids = candidates(logits[None].double(), params.top_k)
    kept = apply_top_p(scores / params.temperature, params.top_p).softmax(dim=-1)
    return torch.zeros(logits.shape[0], dtype=torch.float64).scatter(0, token_ids[0], kept[0])


SETTINGS = [
    SamplingParams(temperature=0.7, top_k=5, top_p=0.9),
    SamplingParams(temperature=1.0, top_k=0, top_p=1.0),
    SamplingParams(temperature=1.3, top_k=0, top_p=0.6),
    SamplingParams(temperature=0.5, top_k=3, top_p=1.0),
]


@pytest.mark.parametrize("together", [True, False])
def test_every_row_follows_its_own_exact_distribution(together):
    """Evenly spaced random numbers must hit each token as often as its probability says."""
    torch.manual_seed(3)
    logits, count = torch.randn(4, 40), 4000
    draws = [(i + 0.5) / count for i in range(count)]
    for row, params in enumerate(SETTINGS):
        rows = range(4) if together else [row]
        settings = [SETTINGS[r] for r in rows]
        counts = torch.zeros(40, dtype=torch.float64)
        for draw in draws[:: 10 if together else 1]:
            picks = choose_tokens(
                logits[list(rows)], settings, [[0]] * len(settings), [draw] * len(settings)
            )
            counts[picks[row if together else 0]] += 1
        expected = exact_probabilities(logits[row], params)
        # Each probability is off by at most one draw.
        error = (counts / counts.sum() - expected).abs().max()
        assert error <= 1.01 / counts.sum()
        assert not counts[expected == 0].any()


def test_greedy_rows_equal_the_one_by_one_sampler_with_penalties():
    rng = random.Random(0)
    torch.manual_seed(0)
    logits = torch.randn(6, 50)
    histories = [[rng.randrange(50) for _ in range(rng.randint(1, 60))] for _ in range(6)]
    params = [SamplingParams(temperature=0, repetition_penalty=p) for p in (1, 1.5, 3, 1, 0.5, 9)]
    before = logits.clone()
    chosen = choose_tokens(logits, params, histories, [0.0] * 6)
    expected = [
        int(Sampler(p).sample(logits[i : i + 1], torch.tensor([histories[i]])))
        for i, p in enumerate(params)
    ]
    assert chosen.tolist() == expected
    assert torch.equal(logits, before)


@pytest.mark.parametrize("draw", [0.0, 0.5, 1 - 2**-53])
def test_extreme_draws_never_leave_the_allowed_tokens(draw):
    logits = torch.tensor([[0.0, 5.0, 4.9, -50.0, -60.0]])
    for params, allowed in (
        (SamplingParams(temperature=1, top_k=2, top_p=1), {1, 2}),
        (SamplingParams(temperature=1, top_k=0, top_p=0.9), {1, 2}),
        (SamplingParams(temperature=1, top_k=0, top_p=1e-50), {1}),
        (SamplingParams(temperature=2e-5, top_k=0, top_p=1), {1}),
    ):
        assert choose_tokens(logits, [params], [[0]], [draw]).item() in allowed


def test_greedy_and_drawing_rows_share_a_batch():
    logits = torch.tensor([[0.0, 1.0, 9.0], [9.0, 0.0, 0.0], [0.0, 9.0, 1.0]])
    params = [SamplingParams(temperature=t, top_k=1) for t in (0, 1.0, 0)]
    assert choose_tokens(logits, params, [[0]] * 3, [0.3] * 3).tolist() == [2, 0, 1]


@pytest.mark.parametrize("top_p", [0.3, 0.9, 0.999])
@pytest.mark.parametrize("spread", [0.01, 3.0])
def test_the_shortlist_draws_the_same_tokens_as_sorting_everything(monkeypatch, top_p, spread):
    """Peaked scores use the shortlist. Flat ones do not fit into it and must fall back."""
    torch.manual_seed(1)
    logits = torch.randn(1, 5000) * spread
    params = SamplingParams(temperature=0.8, top_k=0, top_p=top_p, seed=5)
    sorting = []
    monkeypatch.setattr(
        "kvern.generation.logits.candidates", lambda *a: sorting.append(1) or candidates(*a)
    )
    fast = Sampler(params)
    drawn = [fast.sample(logits, None).item() for _ in range(50)]
    # At 0.999, even the peaked scores leave 1,777 tokens, more than the shortlist holds.
    assert bool(sorting) == (spread < 1 or top_p == 0.999)
    slow = torch.Generator().manual_seed(5)
    scores, token_ids = candidates(logits / 0.8, 0)
    probabilities = apply_top_p(scores, top_p).softmax(dim=-1)
    expected = [
        token_ids[0, torch.multinomial(probabilities, 1, generator=slow).item()].item()
        for _ in range(50)
    ]
    assert drawn == expected
