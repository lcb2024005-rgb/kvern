"""Keys and values of all requests, in one block of memory that is allocated once.

The memory is divided into blocks of a few tokens each. A request owns a list of blocks, which
need not be next to each other, much like pages of virtual memory. Requests can therefore start
and finish in any order without moving data and without leaving gaps too small to use.

The attention code still needs each request's keys in one piece, so `CacheView` copies the
blocks together before every layer. vLLM's PagedAttention avoids that copy with custom GPU
kernels that read the blocks directly.

Unused positions are hidden from attention by a mask, but a mask is not enough: a weight of 0
times NaN is still NaN. So a request must never see numbers that another one left behind. Three
rules ensure it. Blocks are set to zero when they are handed out. Only full blocks whose content
is known to be finite are shared. A batch row is padded with blocks of its own request.
"""

from hashlib import sha256

import torch

from kvern.cache.block_allocator import BlockAllocator
from kvern.models.qwen import QwenConfig


def kv_bytes_per_token(config: QwenConfig, dtype: torch.dtype) -> int:
    """Memory for one token: 2 (K and V) x layers x KV heads x head size x bytes per value."""
    return 2 * config.num_layers * config.num_kv_heads * config.head_dim * dtype.itemsize


class Sequence:
    """The cached tokens of one request, and the blocks that hold them."""

    def __init__(self, cache: "KVCache", blocks: list[int], token_ids: list[int], digest: bytes):
        self._cache = cache
        self.blocks = blocks
        self.token_ids = token_ids
        self._digest = digest  # Identifies every token up to the last full block.

    @property
    def length(self) -> int:
        return len(self.token_ids)

    def advance(self, token_ids: list[int]) -> None:
        """Record tokens whose keys and values are now stored in every layer.

        Full blocks become available for reuse here and not earlier. The caller must first make
        sure that the forward pass succeeded and that everything it stored is finite, so that
        others never find damaged blocks.
        """
        size = self._cache.block_size
        full_before = self.length // size
        self.token_ids = self.token_ids + token_ids
        if self._cache.prefix_caching:
            for index in range(full_before, self.length // size):
                tokens = self.token_ids[index * size : (index + 1) * size]
                self._digest = _extend(self._digest, tokens)
                self._cache.allocator.name(self.blocks[index], self._digest)


class KVCache:
    def __init__(
        self,
        config: QwenConfig,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
        prefix_caching: bool = True,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.block_bytes = block_size * kv_bytes_per_token(config, dtype)
        self.prefix_caching = prefix_caching
        self.allocator = BlockAllocator(num_blocks)
        shape = (config.num_layers, num_blocks, block_size, config.num_kv_heads, config.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)

    @classmethod
    def within_budget(
        cls, config: QwenConfig, budget_bytes: int, block_size: int, dtype: torch.dtype, **options
    ) -> "KVCache":
        block_bytes = block_size * kv_bytes_per_token(config, dtype)
        if budget_bytes < block_bytes:
            raise ValueError(
                f"the KV cache budget is too small: one block needs {block_bytes} bytes"
            )
        return cls(config, budget_bytes // block_bytes, block_size, dtype, **options)

    @property
    def available_blocks(self) -> int:
        return self.allocator.available

    @property
    def bytes_per_token(self) -> int:
        return self.block_bytes // self.block_size

    def blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.block_size)

    def open(self, prompt_ids: list[int], max_tokens: int) -> Sequence | None:
        """Reserve room for `max_tokens` cached tokens, or return None if it does not fit now.

        Blocks that already hold the start of this prompt are reused. The sequence then starts
        with a `length` above zero, and only the rest of the prompt has to be computed.
        """
        shared, digest = self._find_prefix(prompt_ids)
        new = self._allocate(self.blocks_for(max_tokens) - len(shared))
        if new is None:
            self._release(shared)
            return None
        reused = prompt_ids[: len(shared) * self.block_size]
        return Sequence(self, shared + new, list(reused), digest)

    def grow(self, sequence: Sequence, tokens: int) -> bool:
        """Make sure there is room for this many tokens. False, changing nothing, if not."""
        new = self._allocate(max(0, self.blocks_for(tokens) - len(sequence.blocks)))
        if new is None:
            return False
        sequence.blocks = sequence.blocks + new
        return True

    def _allocate(self, count: int) -> list[int] | None:
        blocks = self.allocator.allocate(count)
        if blocks:
            index = torch.tensor(blocks, device=self.keys.device)
            self.keys.index_fill_(1, index, 0)
            self.values.index_fill_(1, index, 0)
        return blocks

    def _find_prefix(self, prompt_ids: list[int]) -> tuple[list[int], bytes]:
        blocks, digest = [], b""
        if self.prefix_caching:
            # Stop before the last token: its logits are needed, so it has to be computed.
            for start in range(0, len(prompt_ids) - self.block_size, self.block_size):
                following = _extend(digest, prompt_ids[start : start + self.block_size])
                block = self.allocator.share(following)
                if block is None:
                    break
                blocks.append(block)
                digest = following
        return blocks, digest

    def close(self, sequence: Sequence) -> None:
        """Give the blocks back. Calling it again does nothing."""
        self._release(sequence.blocks)
        sequence.blocks = []

    def _release(self, blocks: list[int]) -> None:
        # The end goes first: a prefix is only useful together with what precedes it, so its
        # beginning should be recycled last.
        self.allocator.release(blocks[::-1])

    def view(self, sequences: list[Sequence], new_tokens: list[int]) -> "CacheView":
        return CacheView(self, sequences, new_tokens)


def _extend(digest: bytes, token_ids: list[int]) -> bytes:
    """Name a block by its tokens and by everything before it.

    A cryptographic hash makes an accidental or deliberate match between different prompts
    practically impossible. A match would show one user's cached prompt to another.
    """
    return sha256(digest + b"".join(t.to_bytes(4, "little") for t in token_ids)).digest()


class CacheView:
    """Joins the cached tokens of several sequences into one batch, for one forward pass."""

    def __init__(self, cache: KVCache, sequences: list[Sequence], new_tokens: list[int]):
        size, device = cache.block_size, cache.keys.device
        self._cache = cache
        ends = [s.length + n for s, n in zip(sequences, new_tokens, strict=True)]
        width = cache.blocks_for(max(ends))
        self.width = width * size
        self._num_rows = len(sequences)
        # Shorter rows repeat their own last block. Whatever it holds is theirs or zero.
        table = [(s.blocks + s.blocks[-1:] * width)[:width] for s in sequences]
        self._table = torch.tensor(table, device=device).flatten()

        # Where each new token goes, as (row, column) in the input and (block, offset) here.
        targets = [
            (row, column, s.blocks[position // size], position % size)
            for row, (s, count) in enumerate(zip(sequences, new_tokens, strict=True))
            for column, position in enumerate(range(s.length, s.length + count))
        ]
        self._rows, self._columns, self._blocks, self._offsets = torch.tensor(
            targets, device=device
        ).T
        # The joined blocks of the current layer. Every layer writes over the one before.
        shape = (len(self._table), *cache.keys.shape[2:])
        self._joined = [torch.empty(shape, dtype=cache.keys.dtype, device=device) for _ in "kv"]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """Store new keys and values [R, G, Q, D], and return all of them as [R, G, W, D].

        The result is only valid until the next call.
        """
        return (
            self._exchange(self._cache.keys[layer], k, self._joined[0]),
            self._exchange(self._cache.values[layer], v, self._joined[1]),
        )

    def damaged_rows(self) -> torch.Tensor:
        """Mark the rows [R] for which a NaN or infinite number was stored in any layer.

        The logits alone do not show where the damage is. Attention computes 0 x NaN for the
        tokens it hides, so one bad token also spoils the ones before it in the same call.
        Looking at all layers at once, after the last, is much faster than after each.
        """
        damaged = torch.zeros(self._num_rows, dtype=torch.int32, device=self._rows.device)
        for store in (self._cache.keys, self._cache.values):
            stored = store[:, self._blocks, self._offsets]  # [layers, tokens, G, D]
            bad = ~stored.isfinite().all(-1).all(-1).all(0)
            damaged.index_add_(0, self._rows, bad.int())
        return damaged > 0

    def _exchange(self, store: torch.Tensor, new: torch.Tensor, joined: torch.Tensor):
        store[self._blocks, self._offsets] = new.transpose(1, 2)[self._rows, self._columns]
        # [R x blocks, block size, G, D], then the blocks of each row laid end to end.
        torch.index_select(store, 0, self._table, out=joined)
        return joined.view(self._num_rows, self.width, *joined.shape[2:]).transpose(1, 2)
