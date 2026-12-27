"""Requests may join and leave a running batch without changing anyone's output."""

import random

import pytest
from helpers import drain, greedy

from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError, QueueFullError
from kvern.models.executor import ModelExecutor

PROMPTS = [[5, 17, 200, 3, 42], [9], [100, 101, 102, 103, 104, 105, 106, 107, 108], [250, 1]]


class RecordingExecutor(ModelExecutor):
    """Notes how many new tokens every row brought to every model call."""

    def __init__(self, model):
        super().__init__(model)
        self.calls = []

    def run(self, token_ids, *args):
        self.calls.append([len(row) for row in token_ids])
        return super().run(token_ids, *args)


@pytest.fixture
def recording(tiny_qwen):
    return RecordingExecutor(tiny_qwen)


@pytest.mark.parametrize("slots", [1, 2, 3, 8])
def test_output_matches_each_request_alone(make_batcher, alone, slots):
    batcher = make_batcher(slots)
    params = [
        greedy(3),
        SamplingParams(temperature=1.0, seed=1, max_new_tokens=15),
        SamplingParams(temperature=1.5, seed=2, top_k=5, max_new_tokens=1),
        SamplingParams(temperature=0, repetition_penalty=1.5, max_new_tokens=8),
    ]
    requests = [batcher.submit(p, s) for p, s in zip(PROMPTS, params, strict=True)]
    drain(batcher)
    expected = [alone(p, s) for p, s in zip(PROMPTS, params, strict=True)]
    assert [r.token_ids for r in requests] == expected


@pytest.mark.parametrize("seed", range(8))
def test_random_traffic_never_changes_any_output_or_leaks_memory(make_batcher, alone, seed):
    """Random arrivals, shared prefixes, cancellations, scarce memory and small prefill chunks."""
    rng = random.Random(seed)
    batcher = make_batcher(
        slots=rng.randint(1, 5),
        blocks=rng.randint(12, 40),
        block_size=rng.choice([1, 3, 4, 16]),
        max_prefill_tokens=rng.choice([1, 7, 64]),
        policy=rng.choice(["fcfs", "shortest"]),
    )
    prefixes = [[rng.randrange(260) for _ in range(20)] for _ in range(2)]
    jobs, to_send, steps = [], 25, 0
    while to_send or batcher.has_work:
        if to_send and rng.random() < 0.5:
            to_send -= 1
            prompt = rng.choice([[], *prefixes])[: rng.randint(0, 20)]
            prompt = prompt + [rng.randrange(260) for _ in range(rng.randint(1, 10))]
            params = SamplingParams(
                temperature=rng.choice([0, 1.0]),
                repetition_penalty=rng.choice([1.0, 1.3]),
                max_new_tokens=rng.randint(1, 12),
                seed=rng.randrange(1000),
            )
            try:
                jobs.append((batcher.submit(prompt, params), prompt, params))
            except InvalidRequestError as error:
                assert "KV cache" in str(error)
        if jobs and rng.random() < 0.05:
            batcher.end(rng.choice(jobs)[0])
        batcher.step()
        steps += 1
        assert steps < 5000
    assert batcher.cache.available_blocks == batcher.cache.num_blocks
    assert any(r.finish_reason == "length" for r, _, _ in jobs)
    for request, prompt, params in jobs:
        expected = alone(prompt, params)
        if request.finish_reason == "cancelled":
            expected = expected[: len(request.token_ids)]
        assert request.token_ids == expected


def test_a_new_request_takes_the_slot_as_soon_as_one_finishes(make_batcher):
    # The example from the project plan: A needs 3 tokens, B 5 and C 4. D arrives as A ends.
    batcher = make_batcher(slots=3)
    lengths = zip("ABC", (3, 5, 4), strict=True)
    names = {batcher.submit([i + 1], greedy(n)): x for i, (x, n) in enumerate(lengths)}
    trace = []
    while batcher.has_work:
        trace.append("".join(sorted(names[r] for r in batcher.step())))
        if len(trace) == 3:
            names[batcher.submit([4], greedy(3))] = "D"
    assert trace == ["ABC", "ABC", "ABC", "BCD", "BD", "D"]


def test_finished_requests_are_not_computed(make_batcher, recording):
    batcher = make_batcher(slots=3, executor=recording)
    for prompt, limit in (([1], 1), ([2], 2), ([3], 4)):
        batcher.submit(prompt, greedy(limit))
    drain(batcher)
    assert recording.calls == [[1, 1, 1], [1, 1], [1], [1]]


def test_joining_does_not_repeat_or_disturb_running_requests(make_batcher, recording):
    batcher = make_batcher(executor=recording)
    batcher.submit([1, 2, 3], greedy(4))
    batcher.step()
    batcher.submit([4, 5, 6, 7], greedy(2))
    drain(batcher)
    # Prefill A | decode A, prefill B | decode both | decode A.
    assert recording.calls == [[3], [1], [4], [1, 1], [1]]


def test_long_prompts_are_computed_in_pieces_while_others_continue(make_batcher, recording, alone):
    batcher = make_batcher(executor=recording, max_prefill_tokens=10)
    short = batcher.submit([1], greedy(6))
    batcher.step()
    prompt = list(range(25))
    long = batcher.submit(prompt, greedy(2))
    assert batcher.step() == [short]
    assert batcher.step() == [short]
    assert (len(short.token_ids), len(long.token_ids)) == (3, 0)
    batcher.step()
    assert (len(short.token_ids), len(long.token_ids)) == (4, 1)
    drain(batcher)
    assert recording.calls[:7] == [[1], [1], [10], [1], [10], [1], [5]]
    assert long.token_ids == alone(prompt, greedy(2))


def test_prompts_share_a_call_only_within_the_budget_including_padding(make_batcher, recording):
    batcher = make_batcher(slots=4, executor=recording, max_prefill_tokens=12)
    for length in (4, 3, 5, 1):
        batcher.submit(list(range(10 * length, 11 * length)), greedy(1))
    drain(batcher)
    # 2 rows x 4 fit in 12. A third row would make it 3 x 5 = 15.
    assert recording.calls == [[4, 3], [5, 1]]


def test_a_repeated_prompt_is_mostly_reused(make_batcher, recording, alone):
    batcher = make_batcher(executor=recording)
    prompt = list(range(30))
    batcher.submit(prompt, greedy(3))
    drain(batcher)
    recording.calls.clear()
    again = batcher.submit([*prompt, 77], greedy(3))
    drain(batcher)
    assert again.cached_prompt_tokens == 28
    assert recording.calls[0] == [3]
    assert again.token_ids == alone([*prompt, 77], greedy(3))


def test_generated_text_can_be_reused_by_the_next_turn_of_a_chat(make_batcher, alone):
    batcher = make_batcher()
    first = batcher.submit(list(range(10)), greedy(10))
    drain(batcher)
    next_turn = [*range(10), *first.token_ids, 5, 6]
    second = batcher.submit(next_turn, greedy(4))
    drain(batcher)
    assert second.cached_prompt_tokens == 16
    assert second.token_ids == alone(next_turn, greedy(4))


def test_ending_a_running_request_frees_its_memory_at_once(make_batcher, alone):
    batcher = make_batcher(blocks=20)
    other, request = batcher.submit([1], greedy(8)), batcher.submit([2], greedy(8))
    batcher.step()
    before = batcher.cache.available_blocks
    batcher.end(request)
    assert batcher.cache.available_blocks == before + 2
    assert request.finish_reason == "cancelled"
    drain(batcher)
    assert len(request.token_ids) == 1
    assert other.token_ids == alone([1], greedy(8))


def test_ending_a_waiting_request_removes_it_from_the_queue(make_batcher):
    batcher = make_batcher(slots=1)
    first, waiting = batcher.submit([1], greedy(2)), batcher.submit([2], greedy(2))
    batcher.step()
    batcher.end(waiting)
    drain(batcher)
    assert (len(first.token_ids), waiting.token_ids) == (2, [])
    result = waiting.result()
    assert (result.finish_reason, result.ttft_s, result.queue_s) == ("cancelled", None, None)


def test_ending_a_finished_request_changes_nothing(make_batcher):
    batcher = make_batcher()
    request = batcher.submit([1], greedy(1))
    drain(batcher)
    batcher.end(request)
    assert request.finish_reason == "length"


def test_requests_that_can_never_fit_are_refused_at_once(make_batcher):
    batcher = make_batcher(blocks=5)  # 20 tokens.
    batcher.submit([1] * 10, greedy(11))  # The last token needs no space, so 20 are enough.
    with pytest.raises(InvalidRequestError, match="KV cache holds only 20"):
        batcher.submit([1] * 10, greedy(12))


def test_a_full_queue_refuses_new_requests_until_there_is_room(make_batcher):
    batcher = make_batcher(slots=1, max_waiting_requests=1)
    batcher.submit([1], greedy(2))
    with pytest.raises(QueueFullError):
        batcher.submit([2], greedy(1))
    batcher.step()
    batcher.submit([2], greedy(1))
    drain(batcher)


def test_an_end_token_frees_the_slot(make_batcher, alone):
    free_run = alone(PROMPTS[0], greedy(15))
    end = free_run[4]
    batcher = make_batcher(slots=1, eos={end})
    request = batcher.submit(PROMPTS[0], greedy(15))
    drain(batcher)
    assert request.token_ids == free_run[: free_run.index(end) + 1]
    assert request.finish_reason == "stop"


def test_result_separates_queue_time_from_time_to_first_token(make_batcher):
    batcher = make_batcher(slots=1)
    first, second = batcher.submit([1], greedy(6)), batcher.submit([2], greedy(3))
    drain(batcher)
    a, b = first.result(), second.result()
    assert (len(b.token_ids), len(b.decode_step_s), b.finish_reason) == (3, 2, "length")
    # The second request had to wait for all of the first one.
    assert b.queue_s >= sum(a.decode_step_s)
    assert b.ttft_s > b.queue_s
    assert b.kv_cache_bytes == 4 * 256  # One block of four tokens.
