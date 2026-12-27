from kvern.config import SamplingParams
from kvern.scheduler.request import Request
from kvern.scheduler.scheduler import Scheduler


def request():
    return Request([1], SamplingParams())


def test_admits_in_arrival_order_up_to_the_limit():
    scheduler = Scheduler(max_active_requests=2)
    a, b, c = request(), request(), request()
    for r in (a, b, c):
        scheduler.submit(r)
    assert scheduler.admit() == [a, b]
    assert scheduler.admit() == []
    assert (scheduler.running, list(scheduler.waiting)) == ([a, b], [c])


def test_a_released_slot_goes_to_the_next_request():
    scheduler = Scheduler(max_active_requests=2)
    a, b, c = request(), request(), request()
    for r in (a, b, c):
        scheduler.submit(r)
    scheduler.admit()
    scheduler.release([a])
    assert scheduler.admit() == [c]
    assert scheduler.running == [b, c]


def test_has_work_until_everything_is_released():
    scheduler = Scheduler(max_active_requests=1)
    assert not scheduler.has_work
    a = request()
    scheduler.submit(a)
    assert scheduler.has_work
    scheduler.admit()
    assert scheduler.has_work
    scheduler.release([a])
    assert not scheduler.has_work
