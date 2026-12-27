import torch
from transformers import Qwen2Config

from kvern.cache.kv_cache import cache_size_bytes, kv_bytes_per_token
from kvern.models.executor import ModelExecutor


def test_qwen_half_precision_needs_12_kib_per_token():
    config = Qwen2Config(
        hidden_size=896, num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2
    )
    assert kv_bytes_per_token(config, torch.float16) == 12_288


def test_formula_matches_the_memory_a_real_cache_uses(tiny_model):
    _, cache = ModelExecutor(tiny_model).forward(torch.tensor([[1, 2, 3, 4, 5]]), use_cache=True)
    assert cache_size_bytes(cache) == 5 * kv_bytes_per_token(tiny_model.config, torch.float32)


def test_no_cache_uses_no_memory():
    assert cache_size_bytes(None) == 0
