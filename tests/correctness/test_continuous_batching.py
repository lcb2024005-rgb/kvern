"""Requests may join and leave a running batch without changing anyone's output."""

import random

import pytest

from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError
from kvern.generation.generator import Generator
from kvern.models.executor import ModelExecutor
from kvern.scheduler.batching import ContinuousBatcher

PROMPTS = [[5, 17, 200, 3, 42], [9], [100, 101, 102, 103, 104, 105, 106, 107, 108], [250, 1]]


def greedy(limit):
    return SamplingParams(temperature=0, max_new_tokens=limit)


class RecordingExecutor(ModelExecutor):
    """Notes the [rows, columns] shape of every forward pass and the cache width it used."""

    def __init__(self, model):
        super().__init__(model)
        self.shapes, self.cached = [], []

    def forward(self, input_ids, cache=None, *args, **kwargs):
        self.shapes.append(tuple(input_ids.shape))
        self.cached.append(0 if cache is None else cache.get_seq_length())
        return super().forward(input_ids, cache, *args, **kwargs)


@pytest.fixture
def alone(tiny_model):
    generator = Generator(ModelExecutor(tiny_model), eos_token_ids=set())
    return lambda prompt, params: generator.generate(prompt, params).token_ids


def batcher_for(model, slots, eos_token_ids=frozenset()):
    return ContinuousBatcher(ModelExecutor(model), eos_token_ids, max_active_requests=slots)


@pytest.mark.parametrize("slots", [1, 2, 3, 8])
def test_output_matches_each_request_alone(tiny_model, alone, slots):
    batcher = batcher_for(tiny_model, slots)
    params = [greedy(n) for n in (3, 15, 1, 8)]
    requests = [batcher.submit(p, s) for p, s in zip(PROMPTS, params, strict=True)]
    batcher.run()
    assert [r.token_ids for r in requests] == [
        alone(p, s) for p, s in zip(PROMPTS, params, strict=True)
    ]


@pytest.mark.parametrize("seed", range(5))
def test_random_arrivals_never_change_any_output(tiny_model, alone, seed):
    rng = random.Random(seed)
    batcher = batcher_for(tiny_model, slots=3)
    submitted, steps = [], 0
    arrivals = sorted(rng.randrange(40) for _ in range(20))
    while arrivals or batcher.has_work:
        while arrivals and arrivals[0] <= steps:
            arrivals.pop(0)
            prompt = [rng.randrange(260) for _ in range(rng.randint(1, 30))]
            params = SamplingParams(
                temperature=rng.choice([0, 1.0]),
                repetition_penalty=rng.choice([1.0, 1.3]),
                max_new_tokens=rng.randint(1, 12),
                seed=rng.randrange(1000),
            )
            submitted.append((batcher.submit(prompt, params), prompt, params))
        batcher.step()
        steps += 1
    assert len(submitted) == 20
    for request, prompt, params in submitted:
        assert request.token_ids == alone(prompt, params)


def test_a_new_request_takes_the_slot_as_soon_as_one_finishes(tiny_model):
    # The example from the project plan: A needs 3 tokens, B 5 and C 4. D arrives as A ends.
    batcher = batcher_for(tiny_model, slots=3)
    names = {
        batcher.submit([i + 1], greedy(n)): name
        for i, (name, n) in enumerate(zip("ABC", (3, 5, 4), strict=True))
    }
    trace = []
    while batcher.has_work:
        trace.append("".join(sorted(names[r] for r in batcher.step())))
        if len(trace) == 3:
            names[batcher.submit([4], greedy(3))] = "D"
    assert trace == ["ABC", "ABC", "ABC", "BCD", "BD", "D"]


def test_finished_requests_are_not_computed(tiny_model):
    executor = RecordingExecutor(tiny_model)
    batcher = ContinuousBatcher(executor, set(), max_active_requests=3)
    for prompt, limit in (([1], 1), ([2], 2), ([3], 4)):
        batcher.submit(prompt, greedy(limit))
    batcher.run()
    assert [rows for rows, _ in executor.shapes] == [3, 2, 1, 1]


def test_running_requests_do_not_repeat_their_prefill(tiny_model):
    executor = RecordingExecutor(tiny_model)
    batcher = ContinuousBatcher(executor, set(), max_active_requests=2)
    batcher.submit([1, 2, 3], greedy(4))
    batcher.step()
    batcher.submit([4, 5, 6, 7], greedy(2))
    batcher.run()
    # Prefill A | decode A, prefill B | decode both | decode A.
    assert executor.shapes == [(1, 3), (1, 1), (1, 4), (2, 1), (1, 1)]


def test_the_cache_shrinks_when_a_long_request_leaves(tiny_model):
    executor = RecordingExecutor(tiny_model)
    batcher = ContinuousBatcher(executor, set(), max_active_requests=2)
    batcher.submit(list(range(50)), greedy(2))
    batcher.submit([1, 2], greedy(4))
    batcher.run()
    # After the prefill both rows are 50 wide. Alone, the short one holds 2 + 1 tokens.
    assert executor.cached == [0, 50, 3, 4]


def test_no_cache_is_held_when_idle(tiny_model):
    batcher = batcher_for(tiny_model, slots=2)
    batcher.submit([1, 2], greedy(3))
    batcher.run()
    assert batcher.cache is None
    assert not batcher.has_work
    assert batcher.step() == []


def test_the_batcher_can_be_used_again_after_going_idle(tiny_model, alone):
    batcher = batcher_for(tiny_model, slots=2)
    batcher.submit(PROMPTS[0], greedy(3))
    batcher.run()
    later = batcher.submit(PROMPTS[2], greedy(5))
    batcher.run()
    assert later.token_ids == alone(PROMPTS[2], greedy(5))


def test_an_end_token_frees_the_slot(tiny_model, alone):
    free_run = alone(PROMPTS[0], greedy(15))
    end = free_run[4]
    batcher = batcher_for(tiny_model, slots=1, eos_token_ids={end})
    request = batcher.submit(PROMPTS[0], greedy(15))
    batcher.run()
    assert request.token_ids == free_run[: free_run.index(end) + 1]
    assert request.finish_reason == "stop"


def test_a_bad_request_is_rejected_without_entering_the_queue(tiny_model):
    batcher = batcher_for(tiny_model, slots=1)
    with pytest.raises(InvalidRequestError):
        batcher.submit([], greedy(1))
    with pytest.raises(InvalidRequestError, match="128"):
        batcher.submit([1] * 100, greedy(100))
    assert not batcher.has_work


def test_result_separates_queue_time_from_time_to_first_token(tiny_model):
    batcher = batcher_for(tiny_model, slots=1)
    first, second = batcher.submit([1], greedy(6)), batcher.submit([2], greedy(3))
    batcher.run()
    a, b = first.result(), second.result()
    assert (len(b.token_ids), len(b.decode_step_s), b.finish_reason) == (3, 2, "length")
    # The second request had to wait for all of the first one.
    assert b.queue_s >= sum(a.decode_step_s)
    assert b.ttft_s > b.queue_s
    # 3 cached tokens at 256 bytes each: the last token is never fed back.
    assert b.kv_cache_bytes == 3 * 256
