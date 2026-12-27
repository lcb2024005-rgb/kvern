import pytest
import torch

from kvern.cache.kv_cache import KVCache, kv_bytes_per_token
from kvern.models.qwen import QwenConfig


def config(**changes):
    values = dict(
        vocab_size=100,
        hidden_size=8,
        intermediate_size=8,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        max_context=64,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        tie_word_embeddings=True,
    )
    return QwenConfig(**{**values, **changes})


def make_cache(blocks=8, **options):
    return KVCache(config(), num_blocks=blocks, block_size=4, dtype=torch.float32, **options)


def fill(cache, sequence, tokens):
    """Store each token's own number as its key, and minus that as its value."""
    view = cache.view([sequence], [len(tokens)])
    for layer in range(2):
        k = torch.tensor(tokens, dtype=torch.float32)[None, None, :, None].expand(1, 1, -1, 4)
        keys, values = view.update(layer, k + layer, -k)
    sequence.advance(tokens)
    return keys[0, 0, :, 0].tolist(), values[0, 0, :, 0].tolist()


def test_qwen_half_precision_needs_12_kib_per_token():
    qwen = config(hidden_size=896, num_layers=24, num_heads=14, num_kv_heads=2)
    assert kv_bytes_per_token(qwen, torch.float16) == 12_288


def test_the_budget_decides_the_number_of_blocks():
    # 2 (K and V) * 2 layers * 1 head * 4 values * 4 bytes * 4 tokens = 256 bytes per block.
    cache = KVCache.within_budget(config(), 1000, block_size=4, dtype=torch.float32)
    assert (cache.num_blocks, cache.block_bytes) == (3, 256)
    assert cache.keys.nbytes + cache.values.nbytes == 3 * 256


def test_a_budget_below_one_block_is_an_error():
    with pytest.raises(ValueError, match="too small"):
        KVCache.within_budget(config(), 100, block_size=4, dtype=torch.float32)


def test_stored_tokens_come_back_in_order_across_blocks():
    cache = make_cache()
    sequence = cache.open([], 10)
    assert fill(cache, sequence, [1, 2, 3])[0][:3] == [2, 3, 4]  # Layer 1 stores k + 1.
    keys, values = fill(cache, sequence, [4, 5, 6])
    assert keys[:6] == [2, 3, 4, 5, 6, 7]
    assert values[:6] == [-1, -2, -3, -4, -5, -6]
    assert sequence.length == 6


def test_sequences_of_different_length_share_a_batch_without_mixing():
    cache = make_cache()
    a, b = cache.open([], 8), cache.open([], 8)
    fill(cache, a, [1, 2, 3, 4, 5])
    fill(cache, b, [50])
    view = cache.view([a, b], [1, 2])
    k = torch.tensor([[6.0, 99.0], [51.0, 52.0]])[:, None, :, None].expand(2, 1, 2, 4)
    keys, _ = view.update(0, k, k)
    assert keys[0, 0, :6, 0].tolist() == [1, 2, 3, 4, 5, 6]  # 99 was padding.
    assert keys[1, 0, :3, 0].tolist() == [50, 51, 52]


def test_open_reserves_everything_or_nothing():
    cache = make_cache(blocks=3)
    first = cache.open([1], 5)  # 5 tokens take 2 blocks.
    assert cache.available_blocks == 1
    assert cache.open([1], 8) is None
    assert cache.available_blocks == 1
    cache.close(first)
    assert cache.available_blocks == 3


def test_a_shared_prefix_is_reused_in_whole_blocks():
    cache = make_cache()
    first = cache.open(list(range(10)), 12)
    fill(cache, first, list(range(10)))
    second = cache.open([*range(9), 77, 78], 12)
    assert second.length == 8
    assert second.blocks[:2] == first.blocks[:2]
    assert second.blocks[2] != first.blocks[2]
    keys, _ = fill(cache, second, [8, 77, 78])
    assert keys[:11] == [*range(1, 10), 78, 79]


def test_a_prefix_is_still_reused_after_its_first_owner_has_left():
    cache = make_cache()
    first = cache.open(list(range(9)), 9)
    fill(cache, first, list(range(9)))
    cache.close(first)
    assert cache.available_blocks == 8
    assert cache.open(list(range(9)), 9).length == 8


def test_at_least_one_prompt_token_is_always_left_to_compute():
    # The next token needs logits, and those only come from running the model.
    cache = make_cache()
    first = cache.open(list(range(8)), 8)
    fill(cache, first, list(range(8)))
    assert cache.open(list(range(8)), 8).length == 4


def test_a_different_beginning_is_never_reused():
    cache = make_cache()
    first = cache.open([1, 2, 3, 4, 5, 6, 7, 8, 9], 9)
    fill(cache, first, [1, 2, 3, 4, 5, 6, 7, 8, 9])
    # The second block holds the same tokens, but what came before it differs.
    assert cache.open([0, 0, 0, 0, 5, 6, 7, 8, 9], 9).length == 0


def test_unfinished_work_is_not_offered_for_reuse():
    cache = make_cache()
    first = cache.open(list(range(9)), 9)
    view = cache.view([first], [9])  # The model failed before `advance`.
    zeros = torch.zeros(1, 1, 9, 4)
    view.update(0, zeros, zeros)
    cache.close(first)
    assert cache.open(list(range(9)), 9).length == 0


def test_a_failed_open_returns_the_shared_blocks_it_found():
    cache = make_cache(blocks=4)
    first = cache.open(list(range(9)), 9)
    fill(cache, first, list(range(9)))
    assert cache.open(list(range(9)), 40) is None
    cache.close(first)
    assert cache.available_blocks == 4


def test_a_failed_open_keeps_the_beginning_of_the_prefix_longest():
    cache = make_cache(blocks=5)
    prompt = list(range(13))
    first = cache.open(prompt, 13)
    fill(cache, first, prompt)
    cache.close(first)  # Leaves three reusable blocks and two empty ones.
    blocker = cache.open([90], 4)
    assert cache.open(prompt, 20) is None
    cache.close(blocker)
    cache.close(cache.open([91], 12))  # Takes the empty blocks and recycles one more.
    assert cache.open(prompt, 13).length == 8


def test_prefix_reuse_can_be_turned_off():
    cache = make_cache(prefix_caching=False)
    first = cache.open(list(range(9)), 9)
    fill(cache, first, list(range(9)))
    assert cache.open(list(range(9)), 9).length == 0


def test_closing_twice_is_harmless():
    cache = make_cache()
    sequence = cache.open([1], 4)
    cache.close(sequence)
    cache.close(sequence)
    assert cache.available_blocks == 8


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_view_reports_rows_that_stored_damaged_numbers(tiny_qwen, value):
    config = tiny_qwen.config
    cache = KVCache(config, 4, 4, torch.float32)
    view = cache.view([cache.open([1, 2], 2), cache.open([3], 2), cache.open([4], 2)], [2, 1, 1])
    k = torch.zeros(3, config.num_kv_heads, 2, config.head_dim)
    v = k.clone()
    k[2, 0, 0, 0] = value
    v[1, 0, 1, 0] = value  # Padding, which is never stored.
    view.update(0, k, v)
    view.update(1, v, v)
    assert view.damaged_rows().tolist() == [False, False, True]
