"""A request must give the same output in a batch as it does alone."""

import pytest
import torch

from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.generator import Generator
from kvern.generation.padding import pad_left, position_ids
from kvern.models.executor import ModelExecutor

PROMPTS = [[5, 17, 200, 3, 42], [9], [100, 101, 102, 103, 104, 105, 106, 107, 108], [250, 1]]


def greedy(limit):
    return SamplingParams(temperature=0, max_new_tokens=limit)


@pytest.fixture
def generator(tiny_model):
    return Generator(ModelExecutor(tiny_model), eos_token_ids=set())


def test_padded_logits_match_unpadded_logits(tiny_model):
    executor = ModelExecutor(tiny_model)
    tokens, mask = pad_left(PROMPTS)
    batched, _ = executor.forward(tokens, attention_mask=mask, position_ids=position_ids(mask))
    for row, prompt in enumerate(PROMPTS):
        alone, _ = executor.forward(torch.tensor([prompt]))
        torch.testing.assert_close(batched[row : row + 1], alone, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("use_cache", [True, False])
def test_batched_output_matches_each_prompt_alone(generator, use_cache):
    params = [greedy(20)] * 4
    batched = generator.generate_batch(PROMPTS, params, use_cache=use_cache)
    alone = [generator.generate(p, greedy(20)) for p in PROMPTS]
    assert [r.token_ids for r in batched] == [r.token_ids for r in alone]


def test_each_request_keeps_its_own_sampling_settings(generator):
    params = [
        greedy(12),
        SamplingParams(temperature=1.0, seed=1, max_new_tokens=12),
        SamplingParams(temperature=1.5, seed=2, top_k=5, max_new_tokens=12),
        SamplingParams(temperature=0, repetition_penalty=1.5, max_new_tokens=12),
    ]
    batched = generator.generate_batch(PROMPTS, params)
    alone = [generator.generate(p, s) for p, s in zip(PROMPTS, params, strict=True)]
    assert [r.token_ids for r in batched] == [r.token_ids for r in alone]


def test_each_request_stops_at_its_own_limit(generator):
    limits = [3, 9, 1, 6]
    results = generator.generate_batch(PROMPTS, [greedy(n) for n in limits])
    assert [len(r.token_ids) for r in results] == limits
    assert [len(r.decode_step_s) for r in results] == [n - 1 for n in limits]


def test_an_end_token_finishes_only_its_own_request(tiny_model, generator):
    free = [generator.generate(p, greedy(15)).token_ids for p in PROMPTS]
    # A token that request 0 produces and at least one other request never does.
    end = next(t for t in free[0] if any(t not in other for other in free[1:]))
    results = Generator(ModelExecutor(tiny_model), {end}).generate_batch(PROMPTS, [greedy(15)] * 4)
    for result, tokens in zip(results, free, strict=True):
        if end in tokens:
            expected = (tokens[: tokens.index(end) + 1], "stop")
        else:
            expected = (tokens, "length")
        assert (result.token_ids, result.finish_reason) == expected
    assert {r.finish_reason for r in results} == {"stop", "length"}


def test_padding_does_not_use_up_the_context_length(generator):
    # The padded batch grows past the 128-token context, but no single request does.
    prompts, params = [list(range(100)), [7, 8]], [greedy(5), greedy(120)]
    batched = generator.generate_batch(prompts, params)
    alone = [generator.generate(p, s) for p, s in zip(prompts, params, strict=True)]
    assert [r.token_ids for r in batched] == [r.token_ids for r in alone]


def test_the_batch_ends_with_its_longest_request(tiny_model):
    class CountingExecutor(ModelExecutor):
        calls = 0

        def forward(self, *args, **kwargs):
            self.calls += 1
            return super().forward(*args, **kwargs)

    executor = CountingExecutor(tiny_model)
    Generator(executor, set()).generate_batch(PROMPTS, [greedy(n) for n in (2, 7, 1, 3)])
    assert executor.calls == 7


def test_the_model_receives_true_positions(tiny_model):
    # Rotary attention hides a shifted row, so output alone cannot catch a mistake here.
    class PositionRecorder(ModelExecutor):
        seen = []

        def forward(self, *args, position_ids=None, **kwargs):
            self.seen.append(position_ids.tolist())
            return super().forward(*args, position_ids=position_ids, **kwargs)

    executor = PositionRecorder(tiny_model)
    Generator(executor, set()).generate_batch([[1, 2, 3], [4]], [greedy(3)] * 2)
    assert executor.seen == [[[0, 1, 2], [0, 0, 0]], [[3], [1]], [[4], [2]]]


def test_cache_share_includes_padding(generator):
    results = generator.generate_batch([[1, 2, 3, 4, 5], [6]], [greedy(1), greedy(4)])
    # 256 bytes per token. Request 0 ends after the prefill; request 1 after 3 more tokens.
    # Request 1 has a one-token prompt but occupies a five-token row.
    assert [r.kv_cache_bytes for r in results] == [5 * 256, 8 * 256]


def test_empty_batch_gives_no_results(generator):
    assert generator.generate_batch([], []) == []


def test_error_names_the_bad_prompt(generator):
    with pytest.raises(InvalidRequestError, match="prompt 2 of 2.*empty"):
        generator.generate_batch([[1], []], [greedy(2)] * 2)


def test_prompts_and_parameters_must_pair_up(generator):
    with pytest.raises(InvalidRequestError, match="2 prompts but 1"):
        generator.generate_batch([[1], [2]], [greedy(2)])
