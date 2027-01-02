from collections import Counter, OrderedDict
from collections.abc import Hashable


class BlockAllocator:
    """Hands out numbered memory blocks, counts their users, and remembers named content.

    A named block can have several users. When the last one leaves, its content is kept for as
    long as possible, because a later request may ask for the same name. Such idle blocks
    count as available, and are recycled, oldest first, once the empty ones have run out.
    """

    def __init__(self, num_blocks: int):
        self._empty = list(reversed(range(num_blocks)))
        self._idle: OrderedDict[int, None] = OrderedDict()  # Named, no users. Oldest first.
        self._users: Counter[int] = Counter()
        self._block_of: dict[Hashable, int] = {}
        self._name_of: dict[int, Hashable] = {}
        self.shared = 0  # How many blocks have more than one user.
        self.evictions = 0  # How often named content was given up to make room.

    @property
    def available(self) -> int:
        return len(self._empty) + len(self._idle)

    @property
    def idle(self) -> int:
        """Blocks without users whose content can still be found by name."""
        return len(self._idle)

    def allocate(self, count: int) -> list[int] | None:
        """Return `count` blocks for one user, or None, taking nothing, if too few are free."""
        if count > self.available:
            return None
        blocks = [self._empty.pop() if self._empty else self._recycle() for _ in range(count)]
        self._users.update(blocks)
        return blocks

    def _recycle(self) -> int:
        block, _ = self._idle.popitem(last=False)
        del self._block_of[self._name_of.pop(block)]
        self.evictions += 1
        return block

    def name(self, block: int, name: Hashable) -> None:
        """Let other users find this block. Its content must not change from now on."""
        if name not in self._block_of and block not in self._name_of:
            self._block_of[name] = block
            self._name_of[block] = name

    def share(self, name: Hashable) -> int | None:
        """Become another user of the block with this name, if there is one."""
        block = self._block_of.get(name)
        if block is not None:
            self._idle.pop(block, None)
            self._users[block] += 1
            self.shared += self._users[block] == 2
        return block

    def release(self, blocks: list[int]) -> None:
        for block in blocks:
            if self._users[block] == 0:
                raise ValueError(f"block {block} is not in use")
            self._users[block] -= 1
            self.shared -= self._users[block] == 1
            if self._users[block] == 0:
                if block in self._name_of:
                    self._idle[block] = None
                else:
                    self._empty.append(block)
