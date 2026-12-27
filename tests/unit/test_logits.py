import torch

from kvern.generation.logits import (
    apply_repetition_penalty,
    apply_temperature,
    apply_top_k,
    apply_top_p,
)

NEG_INF = float("-inf")


def logits_for(*probabilities):
    return torch.tensor([probabilities]).log()


def kept(logits):
    return [i for i, value in enumerate(logits[0].tolist()) if value != NEG_INF]


def test_temperature_divides_logits():
    assert apply_temperature(torch.tensor([[2.0, 4.0]]), 0.5).tolist() == [[4.0, 8.0]]


def test_top_k_keeps_only_the_k_largest():
    assert kept(apply_top_k(torch.tensor([[1.0, 4.0, 3.0, 2.0]]), 2)) == [1, 2]


def test_top_k_larger_than_vocabulary_keeps_everything():
    assert kept(apply_top_k(torch.tensor([[1.0, 2.0]]), 50)) == [0, 1]


def test_top_k_zero_is_disabled():
    assert kept(apply_top_k(torch.tensor([[1.0, 2.0]]), 0)) == [0, 1]


def test_top_p_keeps_the_token_that_crosses_the_threshold():
    # 0.5 alone is below 0.7, so 0.3 is needed as well. 0.15 and 0.05 are not.
    assert kept(apply_top_p(logits_for(0.05, 0.5, 0.15, 0.3), 0.7)) == [1, 3]


def test_top_p_always_keeps_the_most_likely_token():
    assert kept(apply_top_p(logits_for(0.2, 0.8), 0.01)) == [1]


def test_top_p_filters_each_row_separately():
    out = apply_top_p(torch.tensor([[0.9, 0.1], [0.1, 0.9]]).log(), 0.5)
    assert (out != NEG_INF).tolist() == [[True, False], [False, True]]


def test_repetition_penalty_lowers_positive_and_negative_scores_of_seen_tokens():
    out = apply_repetition_penalty(torch.tensor([[2.0, -2.0, 1.0]]), torch.tensor([[0, 1]]), 2.0)
    assert out.tolist() == [[1.0, -4.0, 1.0]]


def test_repetition_penalty_applies_once_for_a_token_seen_twice():
    out = apply_repetition_penalty(torch.tensor([[4.0, 1.0]]), torch.tensor([[0, 0]]), 2.0)
    assert out.tolist() == [[2.0, 1.0]]


def test_filters_do_not_modify_their_input():
    logits = torch.tensor([[1.0, 4.0, 3.0]])
    before = logits.clone()
    apply_top_k(logits, 1)
    apply_top_p(logits, 0.1)
    apply_repetition_penalty(logits, torch.tensor([[1]]), 2.0)
    assert torch.equal(logits, before)
