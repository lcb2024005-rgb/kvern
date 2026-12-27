"""Only tiny random Qwen weights are used, including in the end-to-end CLI test."""

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
import torch
from torch import nn

from kvern.experiments.packed_linear import PackedLinear, model_storage, pack_decoder
from kvern.experiments.quantization import quantize_rows
from kvern.models.qwen import QwenModel


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    return import_module("benchmark_quantization")


def fresh_model(tiny_qwen):
    config = replace(tiny_qwen.config, tie_word_embeddings=True)
    return QwenModel.from_weights(config, tiny_qwen.state_dict())


@pytest.mark.parametrize("bits", [4, 8])
def test_decoder_storage_includes_codes_scales_and_tied_weights_once(tiny_qwen, bits):
    model = fresh_model(tiny_qwen)
    embedding = model.model.embed_tokens.weight
    assert embedding.data_ptr() == model.lm_head.weight.data_ptr()
    # Distinct tensor views can share storage across the parameter and buffer lists.
    model.register_buffer("alias", embedding.detach()[:1])
    model.register_buffer("table_alias", model.cos[:1])
    before = model_storage(model)
    assert before["other_buffer_bytes"] == model.cos.nbytes + model.sin.nbytes
    assert before["parameter_bytes"] == sum(
        p.nbytes for name, p in model.named_parameters() if name != "lm_head.weight"
    )
    layers = model.model.layers
    matrices = [m.weight for m in layers.modules() if isinstance(m, nn.Linear)]
    bias = layers[0].self_attn.q_proj.bias
    pack_decoder(model, bits)
    after = model_storage(model)
    assert after["packed_projections"] == len(matrices) == 7 * len(layers)
    assert after["parameter_bytes"] == before["parameter_bytes"] - sum(w.nbytes for w in matrices)
    assert after["code_bytes"] == sum(w.numel() for w in matrices) * bits // 8
    assert after["scale_bytes"] == 4 * sum(w.shape[0] for w in matrices)
    assert after["other_buffer_bytes"] == before["other_buffer_bytes"]
    assert after["model_bytes"] == sum(
        after[key] for key in ("parameter_bytes", "code_bytes", "scale_bytes", "other_buffer_bytes")
    )
    assert layers[0].self_attn.q_proj.bias is bias
    assert model.model.embed_tokens.weight is embedding
    assert isinstance(model.lm_head, nn.Linear)
    assert model.lm_head.weight.data_ptr() == embedding.data_ptr()
    with pytest.raises(ValueError, match="unpacked"):
        pack_decoder(model, bits)


@pytest.mark.parametrize("bits", [4, 8])
def test_each_call_matches_a_decoder_with_explicitly_restored_weights(tiny_qwen, bits):
    packed = fresh_model(tiny_qwen)
    restored = fresh_model(tiny_qwen)
    pack_decoder(packed, bits)
    for layer in restored.model.layers.modules():
        if isinstance(layer, nn.Linear):
            matrix = quantize_rows(layer.weight, bits).dequantize()
            layer.weight = nn.Parameter(matrix, requires_grad=False)
    ids = torch.tensor([[1, 2, 3, 4]])
    expected = restored(ids)
    for _ in range(2):
        torch.testing.assert_close(packed(ids), expected, rtol=0, atol=0)
    for module in packed.model.layers.modules():
        if isinstance(module, PackedLinear):
            assert not hasattr(module, "weight")
            assert set(dict(module.named_buffers())) == {"codes", "scales"}


def test_greedy_benchmark_uses_fresh_models(
    benchmark, tiny_qwen, byte_tokenizer, tmp_path, monkeypatch
):
    from kvern import InferenceEngine
    from kvern.tokenizer.tokenizer import Tokenizer

    loaded = []

    def load(config):
        loaded.append((config.model.device, config.model.dtype))
        return InferenceEngine(fresh_model(tiny_qwen), Tokenizer(byte_tokenizer), config)

    monkeypatch.setattr(InferenceEngine, "from_config", load)
    output = tmp_path / "quantization.json"
    benchmark.main(
        [
            "--checkpoint",
            str(tmp_path),
            "--output",
            str(output),
            "--prompt-tokens",
            "5",
            "--new-tokens",
            "3",
            "--repeats",
            "2",
        ]
    )
    assert loaded == [("cpu", "float32")] * 3
    data = json.loads(output.read_text())
    fp, eight, four = data["rows"]
    assert fp["first_logit_max_abs_error"] == 0
    assert fp["matching_prefix"] == fp["matching_positions"] == 3
    assert fp["model_bytes"] > eight["model_bytes"] > four["model_bytes"]
    assert eight["code_bytes"] == 2 * four["code_bytes"]
    assert fp["kv_cache_bytes"] == eight["kv_cache_bytes"] == four["kv_cache_bytes"] > 0
    assert [row["weight_format"] for row in data["rows"]] == ["FP32", "INT8", "INT4"]
    for row in data["rows"]:
        assert row["device"] == "cpu" and row["dtype"] == "torch.float32"
        assert len(row["token_ids"]) == 3 and len(row["seconds"]) == 2
        assert 0 <= row["matching_prefix"] <= row["matching_positions"] <= 3
        assert row["output_tokens_per_s"] > 0 and row["decode_ms_per_token"] > 0
        assert row["first_logit_relative_l2_error"] >= 0


@pytest.mark.parametrize("flag", ["--prompt-tokens", "--new-tokens", "--repeats"])
def test_invalid_work_is_rejected_before_loading(benchmark, tmp_path, flag, monkeypatch):
    monkeypatch.setattr(benchmark, "compare", lambda *_: pytest.fail("started benchmark"))
    with pytest.raises(SystemExit) as exc:
        benchmark.main(["--checkpoint", str(tmp_path), flag, "0"])
    assert exc.value.code == 2
