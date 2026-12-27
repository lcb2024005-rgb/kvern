"""Bad input and failures must hurt only the request that caused them, and never hang."""

import pytest
import torch
from pydantic import ValidationError

from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.generator import Generator
from kvern.models.executor import ModelExecutor
from kvern.scheduler.batching import ContinuousBatcher

GREEDY = SamplingParams(temperature=0, max_new_tokens=4)


class FaultyExecutor(ModelExecutor):
    """Raises on the chosen forward passes, counted from 1, or damages one row's logits."""

    def __init__(self, model, fail_on=(), nan_row=None):
        super().__init__(model)
        self.fail_on, self.nan_row, self.calls = fail_on, nan_row, 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("out of memory")
        logits, cache = super().forward(*args, **kwargs)
        if self.nan_row is not None and logits.shape[0] > self.nan_row:
            logits = logits.clone()
            logits[self.nan_row] = float("nan")
        return logits, cache


def drain(batcher, limit=50):
    """Step until idle, but fail instead of hanging."""
    for _ in range(limit):
        if not batcher.has_work:
            return
        batcher.step()
    pytest.fail(f"still busy after {limit} steps")


@pytest.fixture
def alone(tiny_model):
    generator = Generator(ModelExecutor(tiny_model), eos_token_ids=set())
    return lambda prompt: generator.generate(prompt, GREEDY).token_ids


@pytest.mark.parametrize("bad", [[260], [-1], [1, 10**12], [1.5], [True], ["1"], [None]])
def test_token_ids_outside_the_vocabulary_are_rejected(tiny_model, alone, bad):
    batcher = ContinuousBatcher(ModelExecutor(tiny_model), set(), 2)
    good = batcher.submit([1], GREEDY)
    with pytest.raises(InvalidRequestError, match="token id"):
        batcher.submit(bad, GREEDY)
    drain(batcher)
    assert good.token_ids == alone([1])
    with pytest.raises(InvalidRequestError, match="token id"):
        Generator(ModelExecutor(tiny_model), set()).generate(bad, GREEDY)


def test_changing_the_prompt_list_after_submitting_has_no_effect(tiny_model, alone):
    batcher = ContinuousBatcher(ModelExecutor(tiny_model), set(), 2)
    prompt = [5, 17, 200]
    request = batcher.submit(prompt, GREEDY)
    prompt.clear()
    drain(batcher)
    assert request.token_ids == alone([5, 17, 200])


@pytest.mark.parametrize("slots", [0, -1, 1.5, True])
def test_slot_count_must_be_a_positive_integer(tiny_model, slots):
    with pytest.raises(ValueError, match="max_active_requests"):
        ContinuousBatcher(ModelExecutor(tiny_model), set(), slots)


@pytest.mark.parametrize("temperature", [1e-50, 1e-300, 1e-8, 1e-5, 1e-3])
def test_tiny_temperatures_act_like_greedy(tiny_model, alone, temperature):
    params = SamplingParams(temperature=temperature, max_new_tokens=4, seed=0, top_p=1, top_k=0)
    batcher = ContinuousBatcher(ModelExecutor(tiny_model), set(), 1)
    request = batcher.submit([1, 2, 3], params)
    drain(batcher)
    assert request.finish_reason == "length"
    if temperature <= 1e-5:
        assert request.token_ids == alone([1, 2, 3])


@pytest.mark.parametrize(
    "bad",
    [
        {"seed": -1},
        {"seed": 2**64},
        {"temperature": float("inf")},
        {"temperature": float("nan")},
        {"repetition_penalty": 1e-50},
        {"repetition_penalty": 1e50},
    ],
)
def test_values_that_would_break_sampling_are_rejected(bad):
    with pytest.raises(ValidationError):
        SamplingParams(**bad)


def test_largest_seed_works(tiny_model):
    params = SamplingParams(seed=2**63 - 1, max_new_tokens=2)
    result = Generator(ModelExecutor(tiny_model), set()).generate([1], params)
    assert len(result.token_ids) == 2


def test_prefill_failure_fails_only_the_new_requests(tiny_model, alone):
    batcher = ContinuousBatcher(FaultyExecutor(tiny_model, fail_on={3}), set(), 2)
    running = batcher.submit([1], GREEDY)
    batcher.step()  # Forward 1: prefill.
    unlucky = batcher.submit([2], GREEDY)
    batcher.step()  # Forward 2: decode. Forward 3: the prefill that fails.
    assert (unlucky.finish_reason, str(unlucky.error)) == ("error", "out of memory")
    later = batcher.submit([3], GREEDY)
    drain(batcher)
    assert running.token_ids == alone([1])
    assert later.token_ids == alone([3])


def test_decode_failure_fails_the_running_requests_and_the_queue_continues(tiny_model, alone):
    batcher = ContinuousBatcher(FaultyExecutor(tiny_model, fail_on={2}), set(), 2)
    requests = [batcher.submit([n], GREEDY) for n in (1, 2, 3)]
    drain(batcher)
    assert [r.finish_reason for r in requests] == ["error", "error", "length"]
    assert requests[2].token_ids == alone([3])
    assert batcher.cache is None


def test_a_model_that_always_fails_does_not_hang(tiny_model):
    batcher = ContinuousBatcher(FaultyExecutor(tiny_model, fail_on=range(1, 99)), set(), 2)
    requests = [batcher.submit([n], GREEDY) for n in range(5)]
    drain(batcher)
    assert all(r.finish_reason == "error" for r in requests)


def test_damaged_logits_fail_only_their_own_request(tiny_model, alone):
    batcher = ContinuousBatcher(FaultyExecutor(tiny_model, nan_row=1), set(), 2)
    good, bad = batcher.submit([1], GREEDY), batcher.submit([2], GREEDY)
    drain(batcher)
    assert good.token_ids == alone([1])
    assert bad.finish_reason == "error"
    assert "NaN" in str(bad.error)


def test_failed_requests_are_reported_to_the_caller_of_step(tiny_model):
    batcher = ContinuousBatcher(FaultyExecutor(tiny_model, fail_on={1}), set(), 1)
    request = batcher.submit([1], GREEDY)
    assert batcher.step() == [request]
    with pytest.raises(RuntimeError, match="out of memory"):
        request.result()


def test_live_cache_sizes_follow_joins_and_departures(tiny_model):
    batcher = ContinuousBatcher(ModelExecutor(tiny_model), set(), 2)
    params = SamplingParams(temperature=0, max_new_tokens=6)
    short = batcher.submit([1], params)
    batcher.step()
    assert short.kv_cache_bytes == 1 * 256
    long = batcher.submit(list(range(20)), SamplingParams(temperature=0, max_new_tokens=2))
    batcher.step()  # `long` joins, so the row of `short` is padded to 20 columns.
    assert (short.kv_cache_bytes, long.kv_cache_bytes) == (20 * 256, 20 * 256)
    batcher.step()  # `long` leaves, so `short` is cut back to its own three tokens.
    assert short.kv_cache_bytes == 3 * 256
    assert torch.is_tensor(batcher.mask) and batcher.mask.shape == (1, 3)
