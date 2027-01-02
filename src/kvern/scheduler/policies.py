"""How to choose the next waiting request. The lowest score goes first, then the oldest."""

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kvern.scheduler.request import Request

# One second of waiting makes up for this much extra work. Without it, a steady stream of
# short requests could keep a long one waiting for ever.
TOKENS_PER_SECOND_WAITED = 50
# Waiting this long is worth one level of priority, for the same reason.
SECONDS_PER_PRIORITY_LEVEL = 10


def first_come_first_served(request: "Request", now: float) -> float:
    return 0


def shortest_first(request: "Request", now: float) -> float:
    return request.max_cached_tokens - TOKENS_PER_SECOND_WAITED * (now - request.submitted_at)


def lowest_priority_number_first(request: "Request", now: float) -> float:
    return request.priority - (now - request.submitted_at) / SECONDS_PER_PRIORITY_LEVEL


POLICIES: dict[str, Callable[["Request", float], float]] = {
    "fcfs": first_come_first_served,
    "shortest": shortest_first,
    "priority": lowest_priority_number_first,
}
