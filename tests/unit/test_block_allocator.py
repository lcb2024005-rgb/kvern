import random

import pytest

from kvern.cache.block_allocator import BlockAllocator


def test_hands_out_distinct_blocks_until_none_are_left():
    allocator = BlockAllocator(3)
    assert sorted(allocator.allocate(2) + allocator.allocate(1)) == [0, 1, 2]
    assert allocator.allocate(1) is None


def test_a_request_that_does_not_fit_takes_nothing():
    allocator = BlockAllocator(3)
    allocator.allocate(2)
    assert allocator.allocate(2) is None
    assert allocator.available == 1


def test_released_blocks_are_reused():
    allocator = BlockAllocator(2)
    blocks = allocator.allocate(2)
    allocator.release(blocks)
    assert allocator.available == 2
    assert sorted(allocator.allocate(2)) == [0, 1]


def test_releasing_twice_is_an_error():
    allocator = BlockAllocator(1)
    blocks = allocator.allocate(1)
    allocator.release(blocks)
    with pytest.raises(ValueError, match="not in use"):
        allocator.release(blocks)


def test_a_named_block_can_be_found_and_shared():
    allocator = BlockAllocator(2)
    [block] = allocator.allocate(1)
    allocator.name(block, "a")
    assert allocator.share("a") == block
    allocator.release([block])
    assert allocator.available == 1  # The second user still has it.
    allocator.release([block])
    assert allocator.available == 2


def test_an_unused_named_block_keeps_its_content_until_the_space_is_needed():
    allocator = BlockAllocator(2)
    [block] = allocator.allocate(1)
    allocator.name(block, "a")
    allocator.release([block])
    assert allocator.allocate(1) != [block]  # The empty block goes first.
    assert allocator.share("a") == block
    allocator.release([block])
    assert allocator.allocate(1) == [block]
    assert allocator.share("a") is None


def test_the_least_recently_used_name_is_forgotten_first():
    allocator = BlockAllocator(2)
    a, b = allocator.allocate(2)
    allocator.name(a, "a")
    allocator.name(b, "b")
    allocator.release([a])
    allocator.release([b])
    allocator.release([allocator.share("a")])  # Using "a" makes "b" the oldest.
    allocator.allocate(1)
    assert allocator.share("b") is None
    assert allocator.share("a") == a


def test_a_name_that_is_taken_stays_with_its_first_block():
    allocator = BlockAllocator(2)
    a, b = allocator.allocate(2)
    allocator.name(a, "x")
    allocator.name(b, "x")
    assert allocator.share("x") == a


def test_random_use_never_gives_one_block_to_two_owners():
    rng = random.Random(0)
    allocator = BlockAllocator(20)
    held, names = [], 0
    for _ in range(5000):
        action = rng.random()
        if action < 0.4:
            wanted = rng.randint(1, 6)
            before = allocator.available
            blocks = allocator.allocate(wanted)
            assert (blocks is None) == (wanted > before)
            if blocks:
                held.append(blocks)
        elif action < 0.6 and held:
            allocator.name(rng.choice(rng.choice(held)), names)
            names += 1
        elif action < 0.7 and names:
            block = allocator.share(rng.randrange(names))
            if block is not None:
                held.append([block])
        elif held:
            allocator.release(held.pop(rng.randrange(len(held))))
        in_use = {block for blocks in held for block in blocks}
        assert allocator.available == 20 - len(in_use)
    for blocks in held:
        allocator.release(blocks)
    assert allocator.available == 20
