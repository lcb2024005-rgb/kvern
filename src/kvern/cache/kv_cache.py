import torch


def kv_bytes_per_token(config, dtype: torch.dtype) -> int:
    """Memory one cached token needs: 2 (K and V) x layers x KV heads x head size x bytes."""
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * dtype.itemsize


def cache_size_bytes(cache) -> int:
    """Memory the tensors in a Hugging Face cache hold right now."""
    if cache is None:
        return 0
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)
