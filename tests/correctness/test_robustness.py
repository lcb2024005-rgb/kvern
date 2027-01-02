"""Bad input and failures must hurt only the request that caused them, and never hang."""

import gc
import weakref

import pytest
import torch
from helpers import drain, greedy
from pydantic import ValidationError

from kvern.cache.kv_cache import KVCache
from kvern.config import SamplingParams, SchedulerConfig
from kvern.exceptions import InvalidRequestError, NumericalError
from kvern.generation.generator import StaticGenerator
from kvern.models.executor import ModelExecutor
from kvern.models.qwen import QwenModel

GREEDY = greedy(4)


class FaultyExecutor(ModelExecutor):
    """Raises on the chosen model calls, counted from 1, or damages one row's logits."""

    def __init__(self, model, fail_on=(), nan_row=None):
        super().__init__(model)
        self.fail_on, self.nan_row, self.calls = fail_on, nan_row, 0
        self.lost = None

    def run(self, *args):
        self.calls += 1
        if self.calls in self.fail_on:
            large = torch.zeros(1000)  # Stands for the tensors of a real failed call.
            self.lost = weakref.ref(large)
            raise RuntimeError("out of memory")
        logits = super().run(*args)
        if self.nan_row is not None and logits.shape[0] > self.nan_row:
            logits = logits.clone()
            logits[self.nan_row] = float("nan")
        return logits


@pytest.mark.parametrize("bad", [[260], [-1], [1, 10**12], [2**70], [1.5], [True], ["bad"], [None]])
def test_token_ids_outside_the_vocabulary_are_rejected(tiny_qwen, make_batcher, alone, bad):
    batcher = make_batcher()
    good = batcher.submit([1], GREEDY)
    with pytest.raises(InvalidRequestError, match="token id"):
        batcher.submit(bad, GREEDY)
    drain(batcher)
    assert good.token_ids == alone([1], GREEDY)
    with pytest.raises(InvalidRequestError, match="token id"):
        StaticGenerator(ModelExecutor(tiny_qwen)).generate(bad, GREEDY)


def test_changing_the_prompt_list_after_submitting_has_no_effect(make_batcher, alone):
    batcher = make_batcher()
    prompt = [5, 17, 200]
    request = batcher.submit(prompt, GREEDY)
    prompt.clear()
    drain(batcher)
    assert request.token_ids == alone([5, 17, 200], GREEDY)


@pytest.mark.parametrize("slots", [0, -1, 1.5, True, "2"])
def test_slot_count_must_be_a_positive_integer(slots):
    with pytest.raises(ValidationError, match="max_active_requests"):
        SchedulerConfig(max_active_requests=slots)


@pytest.mark.parametrize("temperature", [1e-50, 1e-300, 1e-8, 1e-5, 1e-3])
@pytest.mark.parametrize("top_p", [1, 1e-50])
def test_tiny_settings_act_like_greedy(make_batcher, alone, temperature, top_p):
    batcher = make_batcher()
    params = SamplingParams(temperature=temperature, top_p=top_p, max_new_tokens=4, seed=0, top_k=0)
    request = batcher.submit([1, 2, 3], params)
    drain(batcher)
    assert request.finish_reason == "length"
    if temperature <= 1e-5 or top_p < 1:
        assert request.token_ids == alone([1, 2, 3], GREEDY)


@pytest.mark.parametrize(
    "bad",
    [
        {"seed": -1},
        {"seed": 2**64},
        {"temperature": float("inf")},
        {"temperature": float("nan")},
        {"repetition_penalty": 1e-50},
        {"repetition_penalty": 1e50},
        {"stop": [""]},
        {"stop": ["x"] * 9},
    ],
)
def test_values_that_would_break_generation_are_rejected(bad):
    with pytest.raises(ValidationError):
        SamplingParams(**bad)


def test_largest_seed_works(tiny_qwen):
    params = SamplingParams(seed=2**63 - 1, max_new_tokens=2)
    result = StaticGenerator(ModelExecutor(tiny_qwen)).generate([1], params)
    assert len(result.token_ids) == 2


def test_prefill_failure_fails_only_the_new_requests(tiny_qwen, make_batcher, alone):
    batcher = make_batcher(executor=FaultyExecutor(tiny_qwen, fail_on={3}))
    running = batcher.submit([1], GREEDY)
    batcher.step()  # Call 1: prefill.
    unlucky = batcher.submit([2], GREEDY)
    batcher.step()  # Call 2: decode. Call 3: the prefill that fails.
    assert (unlucky.finish_reason, str(unlucky.error)) == ("error", "out of memory")
    later = batcher.submit([3], GREEDY)
    drain(batcher)
    assert running.token_ids == alone([1], GREEDY)
    assert later.token_ids == alone([3], GREEDY)


def test_decode_failure_fails_the_running_requests_and_the_queue_continues(
    tiny_qwen, make_batcher, alone
):
    batcher = make_batcher(executor=FaultyExecutor(tiny_qwen, fail_on={2}))
    requests = [batcher.submit([n], GREEDY) for n in (1, 2, 3)]
    drain(batcher)
    assert [r.finish_reason for r in requests] == ["error", "error", "length"]
    assert requests[2].token_ids == alone([3], GREEDY)
    assert batcher.cache.available_blocks == batcher.cache.num_blocks


def test_a_model_that_always_fails_does_not_hang_or_leak(tiny_qwen, make_batcher):
    batcher = make_batcher(executor=FaultyExecutor(tiny_qwen, fail_on=range(1, 99)))
    requests = [batcher.submit([n], GREEDY) for n in range(5)]
    drain(batcher)
    assert all(r.finish_reason == "error" for r in requests)
    assert batcher.cache.available_blocks == batcher.cache.num_blocks


def test_a_recorded_error_does_not_keep_the_failed_call_in_memory(tiny_qwen, make_batcher):
    executor = FaultyExecutor(tiny_qwen, fail_on={1})
    batcher = make_batcher(executor=executor)
    request = batcher.submit([1], GREEDY)
    batcher.step()
    gc.collect()
    assert request.error is not None
    assert executor.lost() is None


def test_chained_errors_are_cleared_too(make_batcher):
    request = make_batcher().submit([1], GREEDY)
    try:
        try:
            raise ValueError("inner")
        except ValueError as inner:
            raise RuntimeError("outer") from inner
    except RuntimeError as error:
        request.fail(error)
    assert request.error.__traceback__ is None
    assert request.error.__cause__.__traceback__ is None


def test_damaged_logits_fail_only_their_own_request(tiny_qwen, make_batcher, alone):
    batcher = make_batcher(executor=FaultyExecutor(tiny_qwen, nan_row=1))
    good, bad = batcher.submit([1], GREEDY), batcher.submit([2], GREEDY)
    drain(batcher)
    assert good.token_ids == alone([1], GREEDY)
    assert bad.finish_reason == "error"
    assert "NaN" in str(bad.error)


@pytest.fixture
def poisoned(tiny_qwen):
    """The tiny model, except that token 77 turns everything after it into NaN."""
    weights = {name: w.clone() for name, w in tiny_qwen.state_dict().items()}
    weights["lm_head.weight"] = weights["lm_head.weight"].clone()
    weights["model.embed_tokens.weight"][77] = float("nan")
    return QwenModel.from_weights(tiny_qwen.config, weights)


def test_nan_left_in_a_reused_block_does_not_reach_the_next_request(poisoned):
    executor = ModelExecutor(poisoned)
    cache = KVCache(poisoned.config, 1, 4, torch.float32)
    first = cache.open([2, 77], 2)
    assert executor.run([[2, 77]], cache, [first]).isnan().all()
    cache.close(first)
    second = cache.open([3], 2)
    torch.testing.assert_close(executor.run([[3]], cache, [second]), executor.run([[3]]))


def test_nan_in_another_live_request_does_not_spread_through_padding(poisoned):
    executor = ModelExecutor(poisoned)
    cache = KVCache(poisoned.config, 4, 4, torch.float32)
    # The damaged row owns block 0, which shorter rows use as filler, and is the longest.
    damaged, healthy = cache.open([77] * 9, 12), cache.open([3], 4)
    assert damaged.blocks[0] == 0
    logits = executor.run([[77] * 9, [3]], cache, [damaged, healthy])
    assert logits[0].isnan().all()
    torch.testing.assert_close(logits[1:], executor.run([[3]]))
    logits = executor.run([[5], [4]], cache, [damaged, healthy])
    torch.testing.assert_close(logits[1:], executor.run([[3, 4]]), atol=1e-5, rtol=1e-4)


def test_a_damaged_request_does_not_poison_the_batch_or_later_requests(poisoned, make_batcher):
    executor = ModelExecutor(poisoned)
    reference = StaticGenerator(executor)
    batcher = make_batcher(slots=3, executor=executor, blocks=6)
    good, bad = batcher.submit([1, 2], GREEDY), batcher.submit([5, 77, 6], GREEDY)
    drain(batcher)
    later = [batcher.submit([n, 9], GREEDY) for n in range(6)]
    drain(batcher)
    assert bad.finish_reason == "error"
    assert good.token_ids == reference.generate([1, 2], GREEDY, use_cache=False).token_ids
    for n, request in enumerate(later):
        expected = reference.generate([n, 9], GREEDY, use_cache=False).token_ids
        assert request.token_ids == expected


@pytest.mark.parametrize("sampling", ["host", "device"])
def test_the_static_baseline_refuses_damaged_numbers(poisoned, sampling):
    generator = StaticGenerator(ModelExecutor(poisoned), sampling=sampling)
    with pytest.raises(NumericalError):
        generator.generate([5, 77, 6], GREEDY)


def test_results_are_refused_early_and_are_copies(make_batcher):
    batcher = make_batcher()
    request = batcher.submit([1], GREEDY)
    batcher.step()
    with pytest.raises(RuntimeError, match="not finished"):
        request.result()
    drain(batcher)
    request.result().token_ids.clear()
    assert len(request.result().token_ids) == 4


def test_failed_requests_are_reported_to_the_caller_of_step(tiny_qwen, make_batcher):
    batcher = make_batcher(executor=FaultyExecutor(tiny_qwen, fail_on={1}))
    request = batcher.submit([1], GREEDY)
    assert batcher.step() == [request]
    with pytest.raises(RuntimeError, match="out of memory"):
        request.result()


def test_fail_all_ends_running_and_waiting_requests(make_batcher):
    batcher = make_batcher(slots=1)
    requests = [batcher.submit([n], GREEDY) for n in (1, 2)]
    batcher.step()
    assert batcher.fail_all(RuntimeError("stop")) == requests
    assert not batcher.has_work
    assert batcher.cache.available_blocks == batcher.cache.num_blocks


# Token 77 makes every later token NaN. Within one model call it also reaches the tokens before
# it, from the second layer on, because attention computes 0 x NaN for the ones it hides.
PREFIX = [2, 3, 4, 5]


@pytest.mark.parametrize("budget", [4, 5, 8, 512])
@pytest.mark.parametrize("damaged_prompt", [[*PREFIX, 77], [*PREFIX, 6, 7, 77], [2, 77, 4, 5, 6]])
def test_a_damaged_request_leaves_nothing_to_reuse(poisoned, make_batcher, budget, damaged_prompt):
    executor = ModelExecutor(poisoned)
    batcher = make_batcher(executor=executor, max_prefill_tokens=budget)
    bad = batcher.submit(damaged_prompt, greedy(2))
    drain(batcher)
    assert bad.finish_reason == "error"
    # The same beginning, without the damage.
    prompt = [*damaged_prompt[: damaged_prompt.index(77)], 6, 8, 9, 10, 11]
    healthy = batcher.submit(prompt, greedy(2))
    drain(batcher)
    expected = StaticGenerator(executor).generate(prompt, greedy(2), use_cache=False)
    assert (healthy.error, healthy.token_ids) == (None, expected.token_ids)


def test_a_long_prompt_ends_at_its_first_damaged_piece(poisoned, make_batcher):
    batcher = make_batcher(executor=ModelExecutor(poisoned), max_prefill_tokens=8)
    request = batcher.submit([*PREFIX, 77, *range(10, 40)], greedy(2))
    assert batcher.step() == [request]
    assert request.finish_reason == "error"
    assert "NaN" in str(request.error)
    assert not batcher.has_work
    follower = batcher.submit([*PREFIX, 6], greedy(2))
    batcher.step()
    assert follower.cached_prompt_tokens == 0


def test_a_healthy_neighbour_survives_and_its_blocks_stay_reusable(poisoned, make_batcher):
    executor = ModelExecutor(poisoned)
    batcher = make_batcher(slots=3, executor=executor)
    prompts = [[*PREFIX, 77], [*PREFIX, 6], [9, 8, 7, 6, 5, 4]]
    bad, *healthy = [batcher.submit(prompt, greedy(6)) for prompt in prompts]
    drain(batcher)
    assert bad.finish_reason == "error"
    follower = batcher.submit([*PREFIX, 10], greedy(6))
    drain(batcher)
    assert follower.cached_prompt_tokens == 4
    reference = StaticGenerator(executor)
    for request in [*healthy, follower]:
        expected = reference.generate(request.prompt_ids, greedy(6), use_cache=False)
        assert (request.error, request.token_ids) == (None, expected.token_ids)
