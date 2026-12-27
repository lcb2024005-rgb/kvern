import time

import pytest

from kvern.config import SamplingParams


def greedy(limit):
    return SamplingParams(temperature=0, max_new_tokens=limit)


def drain(batcher, limit=2000):
    """Step until idle, but fail instead of hanging."""
    for _ in range(limit):
        if not batcher.has_work:
            return
        batcher.step()
    pytest.fail(f"still busy after {limit} steps")


def wait_for(condition, seconds=10):
    """Wait for something that another thread does."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited too long"
        time.sleep(0.01)
