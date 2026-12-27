"""Correctness on a tiny random model: fast, offline, same architecture as the real one."""

import pytest
import torch

from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.generator import Generator
from kvern.models.executor import ModelExecutor

PROMPT = [5, 17, 200, 3, 42]
GREEDY = SamplingParams(temperature=0, max_new_tokens=30)


@pytest.fixture
def generator(tiny_model):
    return Generator(ModelExecutor(tiny_model), eos_token_ids=set())


def test_cached_logits_match_full_recomputation_at_every_position(tiny_model):
    executor = ModelExecutor(tiny_model)
    tokens = torch.randint(0, 260, (1, 40), generator=torch.Generator().manual_seed(1))
    logits, cache = executor.forward(tokens[:, :10], use_cache=True)
    for end in range(10, 40):
        full, _ = executor.forward(tokens[:, :end], use_cache=False)
        torch.testing.assert_close(logits, full, atol=1e-5, rtol=1e-4)
        logits, cache = executor.forward(tokens[:, end : end + 1], cache=cache, use_cache=True)


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("penalty", [1.0, 1.3])
def test_greedy_output_matches_hugging_face(tiny_model, generator, use_cache, penalty):
    expected = tiny_model.generate(
        torch.tensor([PROMPT]),
        attention_mask=torch.ones(1, len(PROMPT), dtype=torch.long),
        max_new_tokens=30,
        do_sample=False,
        repetition_penalty=penalty,
    )[0, len(PROMPT) :].tolist()
    params = GREEDY.model_copy(update={"repetition_penalty": penalty})
    assert generator.generate(PROMPT, params, use_cache=use_cache).token_ids == expected


def test_seeded_sampling_is_the_same_with_and_without_cache(generator):
    params = SamplingParams(temperature=1.0, max_new_tokens=30, seed=3)
    cached = generator.generate(PROMPT, params, use_cache=True)
    uncached = generator.generate(PROMPT, params, use_cache=False)
    assert cached.token_ids == uncached.token_ids


def test_stops_at_the_end_token(tiny_model, generator):
    free_run = generator.generate(PROMPT, GREEDY).token_ids
    end = free_run[4]
    stopped = Generator(ModelExecutor(tiny_model), eos_token_ids={end}).generate(PROMPT, GREEDY)
    assert stopped.token_ids == free_run[: free_run.index(end) + 1]
    assert stopped.finish_reason == "stop"


def test_respects_the_token_limit(generator):
    result = generator.generate(PROMPT, SamplingParams(temperature=0, max_new_tokens=4))
    assert (len(result.token_ids), result.finish_reason) == (4, "length")


def test_decode_steps_feed_one_token_with_cache_and_everything_without(tiny_model):
    class RecordingExecutor(ModelExecutor):
        def __init__(self, model):
            super().__init__(model)
            self.lengths = []

        def forward(self, input_ids, cache=None, use_cache=True):
            self.lengths.append(input_ids.shape[1])
            return super().forward(input_ids, cache, use_cache)

    params = SamplingParams(temperature=0, max_new_tokens=4)
    cached, uncached = RecordingExecutor(tiny_model), RecordingExecutor(tiny_model)
    Generator(cached, set()).generate(PROMPT, params, use_cache=True)
    Generator(uncached, set()).generate(PROMPT, params, use_cache=False)
    assert cached.lengths == [5, 1, 1, 1]
    assert uncached.lengths == [5, 6, 7, 8]


def test_reports_timing_and_cache_size(generator):
    result = generator.generate(PROMPT, SamplingParams(temperature=0, max_new_tokens=4))
    assert result.ttft_s > 0
    assert len(result.decode_step_s) == 3
    assert result.tpot_s == pytest.approx(sum(result.decode_step_s) / 3)
    # The last token is never fed back, so 5 prompt + 3 decoded tokens are cached.
    # 2 (K and V) * 2 layers * 2 KV heads * head size 8 * 4 bytes = 256 bytes per token.
    assert result.kv_cache_bytes == 8 * 256


def test_single_token_output_has_no_tpot(generator):
    result = generator.generate(PROMPT, SamplingParams(temperature=0, max_new_tokens=1))
    assert result.tpot_s is None


def test_empty_prompt_is_rejected(generator):
    with pytest.raises(InvalidRequestError, match="empty"):
        generator.generate([], GREEDY)


def test_request_longer_than_the_context_is_rejected(generator):
    with pytest.raises(InvalidRequestError, match="128"):
        generator.generate([1] * 100, GREEDY)
