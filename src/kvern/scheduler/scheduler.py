from collections import deque
from time import perf_counter

from kvern.scheduler.request import Request


class Scheduler:
    """Decides which requests run. First come, first served, with a fixed number of slots."""

    def __init__(self, max_active_requests: int):
        if type(max_active_requests) is not int or max_active_requests < 1:
            raise ValueError(
                f"max_active_requests must be a positive integer, not {max_active_requests!r}"
            )
        self.max_active_requests = max_active_requests
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def submit(self, request: Request) -> None:
        self.waiting.append(request)

    def admit(self) -> list[Request]:
        """Move waiting requests into free slots, and return the ones that moved."""
        free = self.max_active_requests - len(self.running)
        admitted = [self.waiting.popleft() for _ in range(min(free, len(self.waiting)))]
        for request in admitted:
            request.admitted_at = perf_counter()
        self.running += admitted
        return admitted

    def release(self, requests: list[Request]) -> None:
        self.running = [r for r in self.running if r not in requests]
