"""The Qwen2 decoder, written out in full.

Shapes in the comments use R rows (requests), Q new tokens per row, W key columns, H query
heads, G key/value heads and D values per head.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from kvern.exceptions import ModelLoadError


@dataclass(frozen=True)
class QwenConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    max_context: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    eos_token_ids: frozenset[int] = field(default_factory=frozenset)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @classmethod
    def from_dict(cls, raw: dict, eos_token_ids=None) -> "QwenConfig":
        """Read a checkpoint's config.json. Refuses settings this implementation lacks."""
        # Newer files keep all rotary settings in one place. Older ones spread them out.
        rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        rope_type = rope.get("rope_type") or rope.get("type") or "default"
        for problem, found in (
            (raw.get("model_type") != "qwen2", f"model type {raw.get('model_type')!r}"),
            (raw.get("hidden_act", "silu") != "silu", f"activation {raw.get('hidden_act')!r}"),
            (raw.get("use_sliding_window"), "sliding window attention"),
            (rope_type != "default", f"rotary scaling {rope_type!r}"),
        ):
            if problem:
                raise ModelLoadError(f"Kvern does not support {found}, only standard Qwen2 models")
        if eos_token_ids is None:
            eos_token_ids = raw.get("eos_token_id")
        if eos_token_ids is None:
            eos_token_ids = []
        elif isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_layers=raw["num_hidden_layers"],
            num_heads=raw["num_attention_heads"],
            num_kv_heads=raw["num_key_value_heads"],
            max_context=raw["max_position_embeddings"],
            rms_norm_eps=raw["rms_norm_eps"],
            rope_theta=float(rope.get("rope_theta") or raw.get("rope_theta") or 10_000.0),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            eos_token_ids=frozenset(eos_token_ids),
        )


class RMSNorm(nn.Module):
    """Scale each vector to unit root-mean-square, then by a learned weight."""

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x):
        # Squares overflow easily in half precision, so this part runs in FP32.
        wide = x.float()
        wide = wide * torch.rsqrt(wide.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * wide.to(x.dtype)


def rotary_table(config: QwenConfig, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine and sine of every rotation angle, as [positions, D / 2] each."""
    exponents = torch.arange(0, config.head_dim, 2, device=device).float() / config.head_dim
    speeds = 1.0 / config.rope_theta**exponents
    angles = torch.arange(config.max_context, device=device).float()[:, None] * speeds
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x, cos, sin):
    """Turn pairs of values by an angle that grows with position.

    The dot product of two rotated vectors then depends only on how far apart they are. Value i
    pairs with value i + D / 2, which is the layout Qwen checkpoints use.
    """
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.kv_heads, self.head_dim = config.num_kv_heads, config.head_dim
        kv_size = config.num_kv_heads * config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, kv_size, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, kv_size, bias=True)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x, rope, mask, layer: int, cache):
        rows, new, size = x.shape
        q, k, v = (
            projection(x).view(rows, new, -1, self.head_dim).transpose(1, 2)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        )
        q, k = rotate(q, *rope), rotate(k, *rope)
        if cache is not None:
            k, v = cache.update(layer, k, v)  # Now [R, G, W, D], with the earlier tokens.

        # Grouped-query attention: several query heads share one key/value head. Usually keys
        # and values are copied to match. Queries never see each other, so the heads of a
        # group can instead be laid end to end as extra queries, which copies nothing.
        q = q.reshape(rows, self.kv_heads, -1, self.head_dim)
        mask = mask.repeat(1, 1, q.shape[2] // new, 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.reshape(rows, -1, new, self.head_dim).transpose(1, 2)
        return self.o_proj(out.reshape(rows, new, size))


class FeedForward(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = FeedForward(config)

    def forward(self, x, rope, mask, layer: int, cache):
        x = x + self.self_attn(self.input_layernorm(x), rope, mask, layer, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Decoder(nn.Module):
    # Module names follow the checkpoint, so its weights load without renaming.
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class QwenModel(nn.Module):
    def __init__(self, config: QwenConfig):
        super().__init__()
        self.config = config
        self.model = Decoder(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @classmethod
    def from_weights(
        cls, config: QwenConfig, weights: dict[str, torch.Tensor], device="cpu", dtype=torch.float32
    ) -> "QwenModel":
        with torch.device("meta"):  # Allocates nothing until the real weights arrive.
            model = cls(config)
        weights = {name: w.to(device=device, dtype=dtype) for name, w in weights.items()}
        if config.tie_word_embeddings and "model.embed_tokens.weight" in weights:
            weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
        try:
            model.load_state_dict(weights, assign=True)
        except RuntimeError as error:
            raise ModelLoadError(f"the checkpoint does not fit the model: {error}") from None
        cos, sin = rotary_table(config, device, dtype)
        model.register_buffer("cos", cos, persistent=False)
        model.register_buffer("sin", sin, persistent=False)
        return model.eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    @torch.inference_mode()
    def forward(self, tokens, positions=None, last=None, cache=None):
        """Return logits for new tokens [R, Q].

        `positions` [R, Q] says where each token stands in its own request. Rows that have
        fewer new tokens are padded on the right, and the caller ignores their extra output.
        `cache` supplies the earlier keys and values and stores the new ones.
        With `last` [R], only that column of each row is projected, giving [R, vocab].
        """
        rows, new = tokens.shape
        if positions is None:
            positions = torch.arange(new, device=tokens.device).expand(rows, new)
        rope = self.cos[positions][:, None], self.sin[positions][:, None]
        # Key column c holds the token at position c, so "may attend to" is just c <= position.
        # That covers causality, and hides both padding and unused space in the cache.
        columns = torch.arange(new if cache is None else cache.width, device=tokens.device)
        mask = (columns <= positions[:, :, None])[:, None]

        x = self.model.embed_tokens(tokens)
        for index, layer in enumerate(self.model.layers):
            x = layer(x, rope, mask, index, cache)
        if last is not None:
            x = x[torch.arange(rows, device=x.device), last]
        return self.lm_head(self.model.norm(x))
