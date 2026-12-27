import pytest
import torch

from kvern.experiments.attention import causal_attention, rope


@torch.inference_mode()
def test_rebuild_tiny_qwen_forward(tiny_model):
    """Run the decoder with our own attention, keeping Qwen's projections and MLP."""
    ids = torch.tensor([[4, 21, 19, 6, 10]])
    decoder = tiny_model.model
    hidden = decoder.embed_tokens(ids)
    base = tiny_model.config.rope_parameters["rope_theta"]
    for layer in decoder.layers:
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (*ids.shape, -1, attn.head_dim)
        q = attn.q_proj(x).view(shape).transpose(1, 2)
        k = attn.k_proj(x).view(shape).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        context = causal_attention(rope(q, base=base), rope(k, base=base), v)
        hidden = hidden + attn.o_proj(context.transpose(1, 2).flatten(2))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    logits = tiny_model.lm_head(decoder.norm(hidden))
    torch.testing.assert_close(logits, tiny_model(ids, use_cache=False).logits)


def test_rope_preserves_norm_and_respects_positions():
    x = torch.ones(1, 2, 5, 8)
    torch.testing.assert_close(rope(x).norm(dim=-1), x.norm(dim=-1))
    torch.testing.assert_close(rope(x)[:, :, 0], x[:, :, 0])
    torch.testing.assert_close(rope(x)[:, :, 3:], rope(x[:, :, 3:], start=3))
    assert not torch.equal(rope(x)[:, :, 1], x[:, :, 1])


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_causal_self_attention_matches_sdpa(kv_heads):
    rng = torch.Generator().manual_seed(43)
    q = torch.randn(2, 4, 6, 8, generator=rng)
    k, v = torch.randn(2, 2, kv_heads, 6, 8, generator=rng)
    output = causal_attention(rope(q), rope(k), v)
    torch.testing.assert_close(output, causal_attention(rope(q), rope(k), v, "sdpa"))
    # At position zero each head must return its group's first value.
    torch.testing.assert_close(output[:, :, 0], v[:, :, 0].repeat_interleave(4 // kv_heads, dim=1))


def test_reuse_prefix_for_two_continuations():
    rng = torch.Generator().manual_seed(2)
    prefix = 3
    q0 = torch.randn(1, 4, prefix, 8, generator=rng)
    k0, v0 = torch.randn(2, 1, 2, prefix, 8, generator=rng)
    cached_k, cached_v = rope(k0), v0

    for length in (1, 4):
        q1 = torch.randn(1, 4, length, 8, generator=rng)
        k1, v1 = torch.randn(2, 1, 2, length, 8, generator=rng)
        q = rope(q1, start=prefix)
        k = torch.cat((cached_k, rope(k1, start=prefix)), dim=2)
        v = torch.cat((cached_v, v1), dim=2)
        full = causal_attention(rope(torch.cat((q0, q1), 2)), rope(torch.cat((k0, k1), 2)), v)
        for backend in ("manual", "sdpa"):
            torch.testing.assert_close(causal_attention(q, k, v, backend), full[:, :, prefix:])


def test_flash_requires_cuda():
    q = torch.ones(1, 2, 4, 8)
    with pytest.raises(ValueError, match="CUDA"):
        causal_attention(q, q, q, "flash")
