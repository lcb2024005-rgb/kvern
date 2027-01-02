"""Estimate when waiting for a shared prefix beats an idle replica.

Each replica has one cached sequence and enough space for this request.
One uncached prompt token takes one imaginary tick. No inference runs here.
"""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Replica:
    name: str
    queue_ticks: int
    cached_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class Estimate:
    replica: str
    reused_tokens: int
    prefill_tokens: int
    first_tick: int


def rank_replicas(
    prompt: Sequence[int], replicas: Sequence[Replica], block_size: int
) -> list[Estimate]:
    """Rank by earliest first output, breaking ties in favor of less recomputation."""
    if not prompt or not replicas:
        raise ValueError("need a nonempty prompt and at least one replica")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")

    estimates = []
    for replica in replicas:
        if type(replica.queue_ticks) is not int or replica.queue_ticks < 0:
            raise ValueError("queue_ticks must be a nonnegative integer")
        # Like KVCache.open, leave the final input token to compute the logits.
        shared = 0
        for token, cached in zip(prompt[:-1], replica.cached_ids, strict=False):
            if token != cached:
                break
            shared += 1
        reused = shared // block_size * block_size
        prefill = len(prompt) - reused
        estimates.append(Estimate(replica.name, reused, prefill, replica.queue_ticks + prefill))
    return sorted(estimates, key=lambda item: (item.first_tick, item.prefill_tokens))


if __name__ == "__main__":
    replicas = [Replica("A", 7, tuple(range(12))), Replica("B", 0)]
    for length in (8, 9):
        print(f"Prompt length {length}")
        for choice in rank_replicas(range(length), replicas, block_size=4):
            print(choice)
