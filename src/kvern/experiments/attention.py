"""Reference causal attention. Tensors use [batch, heads, sequence, head_dim]."""

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def rope(x: Tensor, start: int = 0, base: float = 10_000) -> Tensor:
    """Rotate the two halves of each head. start is the length already cached."""
    dim = x.size(-1)
    if dim % 2:
        raise ValueError("RoPE requires an even head dimension")
    frequencies = base ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    positions = torch.arange(start, start + x.size(-2), device=x.device)
    angles = positions[:, None] * frequencies
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def causal_attention(q: Tensor, k: Tensor, v: Tensor, backend: str = "manual") -> Tensor:
    """Attend to a full prompt or its trailing queries, including any cached keys."""
    queries, keys = q.size(-2), k.size(-2)
    if k.shape != v.shape or q.size(1) % k.size(1) or queries > keys:
        raise ValueError("expected matching K/V, evenly grouped heads and at least Q_len keys")

    # Query i follows the entire prefix. PyTorch's is_causal aligns masks top left,
    # which would hide most of the prefix for a one-token decode.
    prefix = keys - queries
    if backend == "manual" or prefix:
        mask = torch.ones(queries, keys, device=q.device, dtype=torch.bool).tril(prefix)
    else:
        mask = None

    if backend == "manual":
        group_size = q.size(1) // k.size(1)
        k = k.repeat_interleave(group_size, dim=1)
        v = v.repeat_interleave(group_size, dim=1)
        scores = q @ k.transpose(-1, -2) / q.size(-1) ** 0.5
        weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        return weights @ v

    def sdpa() -> Tensor:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=q.size(1) != k.size(1)
        )

    if backend == "sdpa":
        return sdpa()
    if backend == "flash":
        if not q.is_cuda:
            raise ValueError("the forced FlashAttention experiment requires CUDA")
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return sdpa()
    raise ValueError(f"unknown attention backend: {backend}")
