import pytest
import torch

from kvern.generation.logits import (
    apply_repetition_penalty,
    apply_top_p,
    candidates,
)

NEG_INF = float("-inf")


def logits_for(*probabilities):
    return torch.tensor([probabilities]).log()


def kept(logits):
    return [i for i, value in enumerate(logits[0].tolist()) if value != NEG_INF]


def test_candidates_are_the_k_largest_with_their_token_ids():
    scores, token_ids = candidates(torch.tensor([[1.0, 4.0, 3.0, 2.0]]), 2)
    assert (scores.tolist(), token_ids.tolist()) == ([[4.0, 3.0]], [[1, 2]])


@pytest.mark.parametrize("k", [0, 4, 50])
def test_no_limit_or_a_large_one_keeps_the_whole_vocabulary(k):
    _, token_ids = candidates(torch.tensor([[1.0, 4.0, 3.0, 2.0]]), k)
    assert token_ids.tolist() == [[1, 2, 3, 0]]


def test_top_p_keeps_the_token_that_crosses_the_threshold():
    # 0.5 alone is below 0.7, so 0.3 is needed as well. 0.15 and 0.05 are not.
    assert kept(apply_top_p(logits_for(0.5, 0.3, 0.15, 0.05), 0.7)) == [0, 1]


@pytest.mark.parametrize("p", [0.01, 1e-50])
def test_top_p_always_keeps_the_most_likely_token(p):
    assert kept(apply_top_p(logits_for(0.8, 0.2), p)) == [0]


def test_top_p_filters_each_row_separately():
    out = apply_top_p(torch.tensor([[0.9, 0.1], [0.5, 0.5]]).log(), 0.6)
    assert (out != NEG_INF).tolist() == [[True, False], [True, True]]


def test_repetition_penalty_lowers_positive_and_negative_scores_of_seen_tokens():
    out = apply_repetition_penalty(torch.tensor([[2.0, -2.0, 1.0]]), torch.tensor([[0, 1]]), 2.0)
    assert out.tolist() == [[1.0, -4.0, 1.0]]


def test_repetition_penalty_applies_once_for_a_token_seen_twice():
    out = apply_repetition_penalty(torch.tensor([[4.0, 1.0]]), torch.tensor([[0, 0]]), 2.0)
    assert out.tolist() == [[2.0, 1.0]]


def test_filters_do_not_modify_their_input():
    logits = torch.tensor([[1.0, 4.0, 3.0]])
    before = logits.clone()
    candidates(logits, 1)
    apply_top_p(logits, 0.1)
    apply_repetition_penalty(logits, torch.tensor([[1]]), 2.0)
    assert torch.equal(logits, before)
