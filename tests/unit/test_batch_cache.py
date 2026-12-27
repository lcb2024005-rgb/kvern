import torch
from transformers import DynamicCache

from kvern.cache.batch_cache import append_rows, keep_rows


def make_cache(rows, length, start=0):
    """One layer, one head, head size 1. Every cached position holds a distinct number."""
    cache = DynamicCache()
    keys = torch.arange(start, start + rows * length, dtype=torch.float32)
    keys = keys.view(rows, 1, length, 1)
    cache.update(keys, keys + 1000, 0)
    return cache


def keys_of(cache):
    return cache.layers[0].keys[:, 0, :, 0].tolist()


def values_of(cache):
    return cache.layers[0].values[:, 0, :, 0].tolist()


def test_keep_rows_drops_the_others():
    cache = make_cache(rows=3, length=2)
    keep_rows(cache, [0, 2], first_column=0)
    assert keys_of(cache) == [[0, 1], [4, 5]]
    assert values_of(cache) == [[1000, 1001], [1004, 1005]]


def test_keep_rows_can_cut_leading_columns():
    cache = make_cache(rows=2, length=3)
    keep_rows(cache, [1], first_column=2)
    assert keys_of(cache) == [[5]]


def test_dropped_rows_and_columns_do_not_stay_in_memory():
    cache = make_cache(rows=4, length=10)
    keep_rows(cache, [1], first_column=8)
    assert cache.layers[0].keys.untyped_storage().nbytes() == 2 * 4


def test_append_pads_a_shorter_newcomer_on_the_left():
    cache = make_cache(rows=1, length=3)
    append_rows(cache, make_cache(rows=1, length=1, start=50))
    assert keys_of(cache) == [[0, 1, 2], [0, 0, 50]]


def test_append_pads_the_existing_rows_for_a_longer_newcomer():
    cache = make_cache(rows=1, length=1, start=9)
    append_rows(cache, make_cache(rows=1, length=3, start=50))
    assert keys_of(cache) == [[0, 0, 9], [50, 51, 52]]
    assert values_of(cache) == [[0, 0, 1009], [1050, 1051, 1052]]
