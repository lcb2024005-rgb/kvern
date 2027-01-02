"""Kvern's Qwen2 forward pass against Hugging Face, with the same random weights."""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from kvern.exceptions import ModelLoadError
from kvern.models.loader import load_model
from kvern.models.qwen import QwenConfig, QwenModel


def tokens(rows, columns, vocab=260):
    return torch.randint(0, vocab, (rows, columns), generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("length", [1, 2, 33, 128])
def test_logits_match_hugging_face_at_every_position(tiny_model, tiny_qwen, length):
    ids = tokens(2, length)
    with torch.inference_mode():
        expected = tiny_model(ids).logits
    torch.testing.assert_close(tiny_qwen(ids), expected, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("tied", [True, False])
def test_other_shapes_match_too(kv_heads, tied):
    torch.manual_seed(1)
    config = Qwen2Config(
        vocab_size=50,
        hidden_size=48,
        intermediate_size=80,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=kv_heads,
        max_position_embeddings=64,
        rope_theta=5000.0,
        tie_word_embeddings=tied,
    )
    reference = Qwen2ForCausalLM(config).eval()
    ours = QwenModel.from_weights(QwenConfig.from_dict(config.to_dict()), reference.state_dict())
    ids = tokens(1, 20, vocab=50)
    with torch.inference_mode():
        expected = reference(ids).logits
    torch.testing.assert_close(ours(ids), expected, atol=2e-5, rtol=1e-4)


def test_right_padding_does_not_change_real_positions(tiny_qwen):
    short, padded = tokens(1, 5), tokens(1, 9)
    padded[:, :5] = short
    torch.testing.assert_close(tiny_qwen(padded)[:, :5], tiny_qwen(short), atol=2e-5, rtol=1e-4)


def test_only_the_requested_positions_are_projected(tiny_qwen):
    ids = tokens(2, 7)
    out = tiny_qwen(ids, last=torch.tensor([6, 2]))
    everything = tiny_qwen(ids)
    assert out.shape == (2, 260)
    torch.testing.assert_close(out[0], everything[0, 6])
    torch.testing.assert_close(out[1], everything[1, 2])


def base_config(**changes):
    return {**Qwen2Config(num_hidden_layers=1).to_dict(), **changes}


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"model_type": "llama"}, "llama"),
        ({"hidden_act": "gelu"}, "gelu"),
        ({"use_sliding_window": True}, "sliding"),
        ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}}, "yarn"),
        ({"rope_parameters": None, "rope_scaling": {"type": "linear", "factor": 2}}, "linear"),
    ],
)
def test_unsupported_models_are_refused_with_a_reason(changes, message):
    # Loading them anyway would give fluent but wrong text.
    with pytest.raises(ModelLoadError, match=message):
        QwenConfig.from_dict(base_config(**changes))


def test_old_and_new_config_files_give_the_same_rope_base():
    old = base_config(rope_theta=123.0)
    old.pop("rope_parameters", None)
    new = base_config(rope_parameters={"rope_type": "default", "rope_theta": 123.0})
    assert QwenConfig.from_dict(old).rope_theta == QwenConfig.from_dict(new).rope_theta == 123.0


@pytest.fixture
def checkpoint(tiny_model, tmp_path):
    """The tiny model saved the way real checkpoints are, split over two files."""
    weights = {k: v.clone() for k, v in tiny_model.state_dict().items()}
    names = sorted(weights)
    shards = {"a.safetensors": names[::2], "b.safetensors": names[1::2]}
    for file, keys in shards.items():
        save_file({k: weights[k] for k in keys}, tmp_path / file)
    index = {"weight_map": {k: file for file, keys in shards.items() for k in keys}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    config = {**tiny_model.config.to_dict(), "eos_token_id": 7}
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [7, 9]}))
    return tmp_path


def test_loads_a_sharded_checkpoint_from_a_folder(checkpoint, tiny_qwen):
    from kvern.config import ModelConfig

    model = load_model(ModelConfig(name=str(checkpoint), device="cpu"))
    ids = tokens(1, 12)
    assert torch.equal(model(ids), tiny_qwen(ids))
    assert model.config.eos_token_ids == {7, 9}
    assert {p.dtype for p in model.parameters()} == {torch.float32}


@pytest.mark.parametrize(
    "file, content",
    [
        ("config.json", "{"),
        ("config.json", '{"model_type": "qwen2"}'),
        ("generation_config.json", "[1"),
        ("model.safetensors.index.json", "{}"),
        ("a.safetensors", "not weights"),
    ],
)
def test_damaged_files_are_named(checkpoint, file, content):
    from kvern.config import ModelConfig

    (checkpoint / file).write_text(content)
    with pytest.raises(ModelLoadError, match=file):
        load_model(ModelConfig(name=str(checkpoint), device="cpu"))


def test_missing_weights_are_an_error(tiny_model):
    weights = dict(tiny_model.state_dict())
    del weights["model.layers.1.mlp.up_proj.weight"]
    config = QwenConfig.from_dict(tiny_model.config.to_dict())
    with pytest.raises(ModelLoadError, match="up_proj"):
        QwenModel.from_weights(config, weights)
