"""Correctness on a tiny random model: fast, offline, same architecture as the real one."""

import pytest
import torch
from helpers import greedy

from kvern.cache.kv_cache import KVCache
from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.generator import StaticGenerator
from kvern.models.executor import ModelExecutor

PROMPT = [5, 17, 200, 3, 42]
PROMPTS = [PROMPT, [9], [100, 101, 102, 103, 104, 105, 106, 107, 108], [250, 1]]


@pytest.fixture
def generator(tiny_qwen):
    return StaticGenerator(ModelExecutor(tiny_qwen))


def test_cached_logits_match_full_recomputation_at_every_position(tiny_qwen):
    executor = ModelExecutor(tiny_qwen)
    tokens = torch.randint(0, 260, (40,), generator=torch.Generator().manual_seed(1)).tolist()
    cache = KVCache(tiny_qwen.config, 10, 4, torch.float32)
    sequence = cache.open(tokens[:10], 40)
    cached = executor.run([tokens[:10]], cache, [sequence])
    for end in range(10, 40):
        torch.testing.assert_close(cached, executor.run([tokens[:end]]), atol=1e-5, rtol=1e-4)
        cached = executor.run([[tokens[end]]], cache, [sequence])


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
    params = SamplingParams(temperature=0, max_new_tokens=30, repetition_penalty=penalty)
    assert generator.generate(PROMPT, params, use_cache=use_cache).token_ids == expected


def test_seeded_sampling_is_the_same_with_and_without_cache(generator):
    params = SamplingParams(temperature=1.0, max_new_tokens=30, seed=3)
    cached = generator.generate(PROMPT, params, use_cache=True)
    uncached = generator.generate(PROMPT, params, use_cache=False)
    assert cached.token_ids == uncached.token_ids


@pytest.mark.parametrize("use_cache", [True, False])
def test_static_batch_matches_each_prompt_alone(generator, use_cache):
    params = [greedy(n) for n in (3, 15, 1, 8)]
    batched = generator.generate_batch(PROMPTS, params, use_cache=use_cache)
    alone = [generator.generate(p, s) for p, s in zip(PROMPTS, params, strict=True)]
    assert [r.token_ids for r in batched] == [r.token_ids for r in alone]
    assert [len(r.token_ids) for r in batched] == [3, 15, 1, 8]


@pytest.mark.parametrize("use_cache", [True, False])
def test_choosing_on_the_device_gives_the_same_greedy_tokens(tiny_qwen, generator, use_cache):
    """On a GPU the static baseline chooses tokens where continuous batching does."""
    device = StaticGenerator(ModelExecutor(tiny_qwen), sampling="device")
    assert device.samples_on_device and not generator.samples_on_device
    params = [greedy(n) for n in (3, 15, 1, 8)]
    params[1] = params[1].model_copy(update={"repetition_penalty": 1.3})
    expected = generator.generate_batch(PROMPTS, params, use_cache)
    chosen = device.generate_batch(PROMPTS, params, use_cache)
    assert [r.token_ids for r in chosen] == [r.token_ids for r in expected]


def test_static_batch_may_grow_past_the_context_length(generator):
    # Row 0 is still computed after it has finished, beyond the last position there is.
    prompts, params = [list(range(100)), [7, 8]], [greedy(5), greedy(120)]
    batched = generator.generate_batch(prompts, params)
    assert batched[1].token_ids == generator.generate(prompts[1], params[1]).token_ids


def test_stops_at_the_end_token(tiny_qwen, generator):
    free_run = generator.generate(PROMPT, greedy(30)).token_ids
    end = free_run[4]
    stopped = StaticGenerator(ModelExecutor(tiny_qwen), {end}).generate(PROMPT, greedy(30))
    assert stopped.token_ids == free_run[: free_run.index(end) + 1]
    assert stopped.finish_reason == "stop"


def test_decode_steps_feed_one_token_with_cache_and_everything_without(tiny_qwen):
    class RecordingExecutor(ModelExecutor):
        def run(self, token_ids, *args):
            lengths.append(len(token_ids[0]))
            return super().run(token_ids, *args)

    generator = StaticGenerator(RecordingExecutor(tiny_qwen))
    lengths = []
    generator.generate(PROMPT, greedy(4), use_cache=True)
    assert lengths == [5, 1, 1, 1]
    lengths = []
    generator.generate(PROMPT, greedy(4), use_cache=False)
    assert lengths == [5, 6, 7, 8]


def test_reports_timing_and_reserved_memory(generator):
    result = generator.generate(PROMPT, greedy(4))
    assert result.ttft_s > 0
    assert len(result.decode_step_s) == 3
    assert result.tpot_s == pytest.approx(sum(result.decode_step_s) / 3)
    # 9 tokens fill one 16-token block.
    # 2 (K and V) * 2 layers * 2 KV heads * head size 8 * 4 bytes = 256 bytes per token.
    assert result.kv_cache_bytes == 16 * 256


def test_single_token_output_has_no_tpot(generator):
    assert generator.generate(PROMPT, greedy(1)).tpot_s is None


def test_empty_batch_gives_no_results(generator):
    assert generator.generate_batch([], []) == []


@pytest.mark.parametrize(
    "prompts, params, message",
    [
        ([[]], [greedy(1)], "empty"),
        ([[1] * 100], [greedy(30)], "128"),
        ([[1], [2]], [greedy(1)], "2 prompts but 1"),
    ],
)
def test_impossible_requests_are_rejected(generator, prompts, params, message):
    with pytest.raises(InvalidRequestError, match=message):
        generator.generate_batch(prompts, params)
