"""Change which requests share a running batch cache.

Every layer stores keys and values as [rows, heads, columns, head size]. A row is one
request and a column is one cached token. Rows are padded on the left, like the prompts.

Both functions copy the tensors they change. That is simple and correct, but the cost grows
with the size of the cache. Block-based storage (planned for 0.6) is meant to avoid it.
"""

import torch
import torch.nn.functional as F


def keep_rows(cache, rows: list[int], first_column: int) -> None:
    """Keep only these rows, and cut the columns before `first_column`."""
    for layer in cache.layers:
        # Slicing gives a view and indexing copies it, so the dropped part is really freed.
        index = torch.tensor(rows, device=layer.keys.device)
        layer.keys = layer.keys[:, :, first_column:][index]
        layer.values = layer.values[:, :, first_column:][index]


def append_rows(cache, other) -> None:
    """Add the rows of `other` below those of `cache`, padding the narrower one."""
    for layer, new in zip(cache.layers, other.layers, strict=True):
        layer.keys = cat_left_padded(layer.keys, new.keys)
        layer.values = cat_left_padded(layer.values, new.values)


def cat_left_padded(top: torch.Tensor, bottom: torch.Tensor) -> torch.Tensor:
    width = max(top.shape[2], bottom.shape[2])
    return torch.cat([F.pad(t, (0, 0, width - t.shape[2], 0)) for t in (top, bottom)])
