"""Scheduling when memory is scarce: overtaking, interruptions, turns, priorities, time limits."""

import random

import pytest
import torch
from helpers import drain, greedy

from kvern.config import SamplingParams
from kvern.exceptions import InvalidRequestError, QueueTimeoutError, RequestTimeoutError
from kvern.generation.logits import apply_repetition_penalty
from kvern.models.executor import ModelExecutor
from kvern.models.qwen import QwenModel


def check_cache(cache, requests):
    """Every block is in exactly one state, and is counted for each of its users."""
    allocator = cache.allocator
    users = {}
    for request in requests:
        if request.sequence is not None:
            assert len(set(request.sequence.blocks)) == len(request.sequence.blocks)
            for block in request.sequence.blocks:
                users[block] = users.get(block, 0) + 1
    empty, idle = set(allocator._empty), set(allocator._idle)
    assert len(allocator._empty) == len(empty)
    assert not empty & idle and not (empty | idle) & set(users)
    assert len(empty) + len(idle) + len(users) == cache.num_blocks
    assert {b: n for b, n in allocator._users.items() if n} == users
    assert allocator.shared == sum(n > 1 for n in users.values())
    assert all(allocator._name_of[block] == name for name, block in allocator._block_of.items())
    assert idle <= set(allocator._name_of)
    # Shared content is final: the owners must have written all of it.
    for request in requests:
        if request.sequence is not None:
            for index, block in enumerate(request.sequence.blocks):
                if users[block] > 1:
                    assert (index + 1) * cache.block_size <= request.sequence.length


def assert_right(request, expected, model):
    """The output must be the expected one, or differ from it only at a tie.

    Rounding depends on which rows are computed together. When two scores are equal up to
    rounding, either is a correct greedy choice, and the texts part from there.
    """
    assert request.error is None
    if request.finish_reason == "cancelled":
        expected = expected[: len(request.token_ids)]
    if request.token_ids == expected:
        return
    assert request.params.temperature == 0 and len(request.token_ids) == len(expected)
    for index, token_id in enumerate(request.token_ids):
        before = request.prompt_ids + request.token_ids[:index]
        logits = apply_repetition_penalty(
            ModelExecutor(model).run([before]),
            torch.tensor([before]),
            request.params.repetition_penalty,
        )
        assert logits.max() - logits[0, token_id] < 1e-5


@pytest.mark.parametrize("seed", range(24))
def test_random_traffic_with_every_option_keeps_outputs_and_the_cache_right(
    make_batcher, alone, tiny_qwen, seed
):
    rng = random.Random(1000 + seed)
    policy = rng.choice(["fcfs", "shortest", "priority"])
    batcher = make_batcher(
        slots=rng.randint(1, 6),
        blocks=rng.randint(12, 40),
        block_size=rng.choice([1, 3, 4, 16]),
        prefix=rng.random() < 0.7,
        max_prefill_tokens=rng.choice([1, 7, 64]),
        policy=policy,
        max_overtakes=rng.choice([0, 1, 5]),
        reservation=rng.choice(["incremental", "incremental", "full"]),
        sampling=rng.choice(["host", "host", "device"]),
    )
    prefixes = [[rng.randrange(260) for _ in range(20)] for _ in range(2)]
    jobs, to_send, steps = [], 25, 0
    while to_send or batcher.has_work:
        if to_send and rng.random() < 0.6:
            to_send -= 1
            prompt = rng.choice([[], *prefixes])[: rng.randint(0, 20)]
            prompt = prompt + [rng.randrange(260) for _ in range(rng.randint(1, 10))]
            params = SamplingParams(
                temperature=0 if batcher.samples_on_device else rng.choice([0, 1.0]),
                repetition_penalty=rng.choice([1.0, 1.3]),
                max_new_tokens=rng.randint(1, 14),
                seed=rng.randrange(1000),
            )
            priority = rng.randint(-2, 2) if policy == "priority" else 0
            try:
                jobs.append((batcher.submit(prompt, params, priority), prompt, params))
            except InvalidRequestError as error:
                assert "KV cache" in str(error)
        if jobs and rng.random() < 0.05:
            batcher.end(rng.choice(jobs)[0])
        batcher.step()
        check_cache(batcher.cache, [job[0] for job in jobs])
        steps += 1
        assert steps < 5000
    assert batcher.cache.available_blocks == batcher.cache.num_blocks
    for request, prompt, params in jobs:
        assert_right(request, alone(prompt, params), tiny_qwen)


# --- Incremental reservation ---


def test_incremental_reservation_runs_more_requests_at_once(make_batcher):
    started = {}
    for reservation in ("full", "incremental"):
        batcher = make_batcher(slots=8, blocks=20, reservation=reservation)
        for n in range(8):
            batcher.submit([n + 1], greedy(24))  # Six blocks each, in the end.
        batcher.step()
        started[reservation] = len(batcher.scheduler.running)
    assert started == {"full": 3, "incremental": 8}


def test_an_interrupted_request_continues_where_it_was(make_batcher, alone):
    batcher = make_batcher(slots=2, blocks=6, reservation="incremental", prefix=False)
    params = [SamplingParams(temperature=1.0, seed=n, max_new_tokens=20) for n in range(2)]
    first, second = (batcher.submit([n + 1], p) for n, p in enumerate(params))
    drain(batcher)
    assert (first.preemptions, second.preemptions > 0) == (0, True)
    assert batcher.scheduler.preemptions == second.preemptions
    assert [first.token_ids, second.token_ids] == [alone([1], params[0]), alone([2], params[1])]
    result = second.result()
    assert result.queue_s < first.token_times[0]  # Waiting again is not counted as queue time.
    assert len(result.decode_step_s) == 19


def test_an_interrupted_request_can_be_cancelled(make_batcher):
    batcher = make_batcher(slots=2, blocks=6, reservation="incremental")
    first, second = batcher.submit([1], greedy(20)), batcher.submit([2], greedy(20))
    while not second.preemptions:
        batcher.step()
    written = list(second.token_ids)
    batcher.end(second)
    drain(batcher)
    assert (second.finish_reason, second.token_ids) == ("cancelled", written)
    assert len(first.token_ids) == 20
    assert batcher.cache.available_blocks == 6


# --- Overtaking ---


def test_small_requests_use_memory_that_a_large_one_cannot_but_only_so_often(make_batcher):
    batcher = make_batcher(slots=4, blocks=10, max_overtakes=2)
    batcher.submit([1], greedy(24))  # Six of ten blocks.
    large = batcher.submit([2], greedy(32))  # Eight.
    small = [batcher.submit([3 + n], greedy(4)) for n in range(4)]  # One each.
    batcher.step()
    assert [s.admitted_at is not None for s in small] == [True, True, False, False]
    assert large.overtaken == 2
    drain(batcher)
    assert large.admitted_at <= min(s.admitted_at for s in small[2:])


# --- Turns ---


def test_a_short_prompt_does_not_wait_for_all_of_a_long_one(make_batcher, alone):
    batcher = make_batcher(max_prefill_tokens=8)
    prompt = list(range(100))
    long, short = batcher.submit(prompt, greedy(2)), batcher.submit([1, 2], greedy(2))
    steps = 0
    while not short.token_ids:
        batcher.step()
        steps += 1
    assert steps == 2
    drain(batcher)
    assert long.token_ids == alone(prompt, greedy(2))


def test_a_stream_of_short_prompts_cannot_stop_a_long_one(make_batcher):
    batcher = make_batcher(slots=2, max_prefill_tokens=8)
    long, steps = batcher.submit(list(range(80)), greedy(1)), 0
    while not long.finished:
        if len(batcher.scheduler.running) + len(batcher.scheduler.waiting) < 3:
            batcher.submit([steps % 250], greedy(1))
        batcher.step()
        steps += 1
        assert steps <= 25  # Ten pieces, and at most one other prompt between two of them.


# --- Priorities and time limits ---


def test_urgent_requests_go_first_and_waiting_makes_up_for_it(make_batcher):
    batcher = make_batcher(slots=1, policy="priority")
    normal = batcher.submit([1], greedy(1))
    urgent = batcher.submit([2], greedy(1), priority=-1)
    patient = batcher.submit([3], greedy(1), priority=5)
    patient.submitted_at -= 65  # Worth more than six levels.
    order = [batcher.step()[0] for _ in range(3)]
    assert order == [patient, urgent, normal]


def test_a_priority_that_would_be_ignored_is_refused(make_batcher):
    with pytest.raises(InvalidRequestError, match="priority"):
        make_batcher().submit([1], greedy(1), priority=1)


def test_time_limits_end_only_the_requests_they_apply_to(make_batcher, alone):
    batcher = make_batcher(slots=1, max_queue_seconds=5, max_request_seconds=60)
    running, late, fresh = (batcher.submit([n], greedy(4)) for n in (1, 2, 3))
    batcher.step()
    running.submitted_at -= 10  # It has started, so the limit for waiting is irrelevant.
    late.submitted_at -= 10
    assert batcher.step() == [late, running]
    assert isinstance(late.error, QueueTimeoutError)
    running.submitted_at -= 60
    assert running in batcher.step()
    assert isinstance(running.error, RequestTimeoutError)
    assert len(running.token_ids) == 2
    drain(batcher)
    assert fresh.token_ids == alone([3], greedy(4))
    assert batcher.cache.available_blocks == batcher.cache.num_blocks


# --- Choosing on the device ---


def test_device_sampling_gives_the_same_greedy_output(make_batcher, alone):
    batcher = make_batcher(slots=3, sampling="device", max_prefill_tokens=4)
    prompts = [[1, 2, 3], list(range(30)), [9]]
    params = [
        SamplingParams(temperature=0, repetition_penalty=p, max_new_tokens=9) for p in (1, 2, 1)
    ]
    requests = [batcher.submit(p, s) for p, s in zip(prompts, params, strict=True)]
    drain(batcher)
    expected = [alone(p, s) for p, s in zip(prompts, params, strict=True)]
    assert [r.token_ids for r in requests] == expected


def test_device_sampling_does_not_depend_on_the_neighbours(make_batcher):
    params = SamplingParams(temperature=1.0, seed=4, max_new_tokens=12)
    outputs = []
    for neighbours in (0, 3):
        batcher = make_batcher(slots=4, sampling="device", max_prefill_tokens=7)
        for n in range(neighbours):
            batcher.submit([n] * 9, SamplingParams(temperature=1.5, seed=n, max_new_tokens=5 + n))
        request = batcher.submit([5, 6, 7, 8, 9, 10, 11, 12, 13], params)
        drain(batcher)
        outputs.append(request.token_ids)
    assert outputs[0] == outputs[1]


def test_device_sampling_contains_damage(tiny_qwen, make_batcher, alone):
    weights = {name: w.clone() for name, w in tiny_qwen.state_dict().items()}
    weights["model.embed_tokens.weight"][77] = float("nan")
    executor = ModelExecutor(QwenModel.from_weights(tiny_qwen.config, weights))
    batcher = make_batcher(slots=2, sampling="device", executor=executor)
    good, bad = batcher.submit([1, 2], greedy(6)), batcher.submit([3, 77], greedy(6))
    drain(batcher)
    assert (bad.finish_reason, "NaN" in str(bad.error)) == ("error", True)
    assert good.token_ids == alone([1, 2], greedy(6))


# --- Blocks are clean when handed out ---


def test_a_block_is_empty_when_it_changes_hands(tiny_qwen, make_batcher):
    cache = make_batcher(blocks=2).cache
    first = cache.open([1], 8)
    cache.keys.fill_(float("nan"))
    cache.values.fill_(float("inf"))
    cache.close(first)
    second = cache.open([2], 4)
    assert cache.grow(second, 8)
    assert not cache.keys[:, second.blocks].any() and not cache.values[:, second.blocks].any()
    assert torch.isfinite(cache.keys).all()
    assert not cache.grow(second, 9)
    assert len(second.blocks) == 2
