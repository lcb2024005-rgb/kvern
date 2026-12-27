import pytest
import torch

from kvern.cache.kv_cache import KVCache
from kvern.config import SamplingParams, SchedulerConfig
from kvern.exceptions import QueueFullError
from kvern.scheduler.policies import TOKENS_PER_SECOND_WAITED
from kvern.scheduler.request import Request
from kvern.scheduler.scheduler import Scheduler


@pytest.fixture
def make(tiny_qwen):
    def make(blocks=100, **config):
        cache = KVCache(tiny_qwen.config, blocks, 4, torch.float32)
        return Scheduler(SchedulerConfig(**config), cache)

    return make


def request(cached_tokens=4):
    """A request that needs room for this many cached tokens."""
    return Request([1], SamplingParams(max_new_tokens=cached_tokens))


def submit(scheduler, *requests):
    for r in requests:
        scheduler.submit(r)


def finish(scheduler, r):
    r.finish_reason = "length"
    scheduler.release_finished()


def test_starts_requests_in_arrival_order_up_to_the_slot_limit(make):
    scheduler = make(max_active_requests=2)
    a, b, c = request(), request(), request()
    submit(scheduler, a, b, c)
    scheduler.admit()
    assert (scheduler.running, scheduler.waiting) == ([a, b], [c])
    finish(scheduler, a)
    scheduler.admit()
    assert (scheduler.running, scheduler.waiting) == ([b, c], [])


def test_waits_until_there_is_memory_for_the_longest_possible_output(make):
    scheduler = make(blocks=3)
    a, b = request(8), request(8)  # Two blocks each.
    submit(scheduler, a, b)
    scheduler.admit()
    assert (scheduler.running, scheduler.waiting) == ([a], [b])
    finish(scheduler, a)
    scheduler.admit()
    assert scheduler.running == [b]


def test_a_small_request_does_not_overtake_one_that_waits_for_memory(make):
    scheduler = make(blocks=3)
    a, large, small = request(8), request(12), request(4)
    submit(scheduler, a, large, small)
    scheduler.admit()
    assert (scheduler.running, scheduler.waiting) == ([a], [large, small])


def test_finished_requests_return_their_memory(make):
    scheduler = make(blocks=3)
    a = request(12)
    submit(scheduler, a)
    scheduler.admit()
    assert scheduler.cache.available_blocks == 0
    finish(scheduler, a)
    assert scheduler.cache.available_blocks == 3
    assert not scheduler.has_work


def test_refuses_requests_when_the_queue_is_full(make):
    scheduler = make(max_waiting_requests=2)
    submit(scheduler, request(), request())
    with pytest.raises(QueueFullError, match="2 requests"):
        scheduler.submit(request())


def test_shortest_policy_runs_small_requests_first(make):
    scheduler = make(policy="shortest", max_active_requests=2)
    large, small, medium = request(90), request(10), request(50)
    submit(scheduler, large, small, medium)
    scheduler.admit()
    assert scheduler.running == [small, medium]


def test_shortest_policy_lets_a_large_request_through_after_a_while(make):
    scheduler = make(policy="shortest", max_active_requests=1)
    large, small = request(90), request(10)
    submit(scheduler, small, large)
    large.submitted_at -= 81 / TOKENS_PER_SECOND_WAITED
    scheduler.admit()
    assert scheduler.running == [large]
