"""Byte pair encoding from scratch. These token IDs belong only to this tokenizer."""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise


def _replace(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Merge occurrences left to right. In 'aaa' the two 'aa' pairs overlap."""
    result = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


@dataclass(frozen=True)
class ByteBPE:
    merges: tuple[tuple[int, int], ...]

    @classmethod
    def train(cls, text: str, num_merges: int = 32) -> "ByteBPE":
        """Learn repeated pairs. Counter breaks ties by first occurrence in the corpus."""
        if num_merges < 0:
            raise ValueError("num_merges must be nonnegative")
        ids = list(text.encode("utf-8"))
        merges = []
        for _ in range(num_merges):
            counts = Counter(pairwise(ids))
            if not counts:
                break
            pair, count = counts.most_common(1)[0]
            if count < 2:
                break
            ids = _replace(ids, pair, 256 + len(merges))
            merges.append(pair)
        return cls(tuple(merges))

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        for new_id, pair in enumerate(self.merges, start=256):
            ids = _replace(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        vocab = {i: bytes([i]) for i in range(256)}
        for new_id, (left, right) in enumerate(self.merges, start=256):
            vocab[new_id] = vocab[left] + vocab[right]
        return b"".join(vocab[i] for i in ids).decode("utf-8")
