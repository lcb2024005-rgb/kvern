import pytest
import torch
from pydantic import ValidationError

from kvern.config import SamplingParams
from kvern.generation.sampler import Sampler

HISTORY = torch.tensor([[0]])


def test_zero_temperature_picks_the_largest_logit():
    sampler = Sampler(SamplingParams(temperature=0))
    assert sampler.sample(torch.tensor([[0.1, 3.0, 0.2]]), HISTORY).tolist() == [1]


def test_same_seed_gives_the_same_tokens():
    logits = torch.zeros(1, 100)

    def draw(seed):
        sampler = Sampler(SamplingParams(temperature=1.0, top_k=0, top_p=1.0, seed=seed))
        return [sampler.sample(logits, HISTORY).item() for _ in range(20)]

    assert draw(7) == draw(7)
    assert draw(7) != draw(8)


def test_sampling_follows_the_softmax_distribution():
    logits = torch.tensor([[0.7, 0.2, 0.1]]).log().expand(20_000, 3)
    sampler = Sampler(SamplingParams(temperature=1.0, top_k=0, top_p=1.0, seed=0))
    counts = torch.bincount(sampler.sample(logits, HISTORY.expand(20_000, 1)), minlength=3)
    assert torch.allclose(counts / 20_000, torch.tensor([0.7, 0.2, 0.1]), atol=0.02)


def test_top_k_limits_which_tokens_can_be_drawn():
    logits = torch.tensor([[1.0, 1.1, 1.2, 1.3]]).expand(500, 4)
    sampler = Sampler(SamplingParams(temperature=1.0, top_k=2, top_p=1.0, seed=0))
    assert set(sampler.sample(logits, HISTORY.expand(500, 1)).tolist()) == {2, 3}


def test_repetition_penalty_changes_the_greedy_choice():
    sampler = Sampler(SamplingParams(temperature=0, repetition_penalty=2.0))
    assert sampler.sample(torch.tensor([[3.0, 2.0]]), torch.tensor([[0]])).tolist() == [1]


@pytest.mark.parametrize(
    "bad",
    [
        {"temperature": -1},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_k": -1},
        {"max_new_tokens": 0},
        {"repetition_penalty": 0},
        {"unknown_option": 1},
    ],
)
def test_invalid_parameters_are_rejected(bad):
    with pytest.raises(ValidationError):
        SamplingParams(**bad)
