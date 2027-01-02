import json
from importlib import import_module
from pathlib import Path

import pytest
import torch

from kvern import InferenceEngine
from kvern.models.qwen import QwenModel
from kvern.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def compare(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    return import_module("benchmark_precision")


def test_precision_compares_fresh_caches(compare, tiny_qwen, byte_tokenizer, tmp_path, monkeypatch):
    def load(config):
        dtype = getattr(torch, config.model.dtype)
        model = QwenModel.from_weights(tiny_qwen.config, tiny_qwen.state_dict(), dtype=dtype)
        return InferenceEngine(model, Tokenizer(byte_tokenizer), config)

    monkeypatch.setattr(InferenceEngine, "from_config", load)
    path = tmp_path / "report.json"
    monkeypatch.setattr(
        "sys.argv", ["precision", "--output", str(path), "--new-tokens", "4", "--repeats", "2"]
    )
    compare.main()
    data = json.loads(path.read_text())
    fp, half = data["rows"]
    assert fp["dtype"] == "torch.float32" and half["dtype"] == "torch.float16"
    assert fp["parameter_bytes"] == 2 * half["parameter_bytes"] > 0
    assert fp["kv_cache_bytes"] == 2 * half["kv_cache_bytes"] > 0
    assert fp["first_logit_max_abs_error"] == 0
    assert half["first_logit_max_abs_error"] < 0.1
    assert fp["matching_prefix"] == 4 and 0 <= half["matching_prefix"] <= 4
    for row in data["rows"]:
        assert len(row["seconds"]) == 2
        assert row["ttft_ms"] > 0 and row["output_tokens_per_s"] > 0
        assert row["decode_ms_per_token"] > 0 and row["gpu_memory"] is None


@pytest.mark.parametrize("flag", ["--repeats", "--prompt-tokens", "--new-tokens"])
def test_invalid_precision_workload_fails_before_loading(compare, flag, monkeypatch):
    monkeypatch.setattr("sys.argv", ["precision", flag, "0"])
    with pytest.raises(SystemExit, match="2"):
        compare.main()


def test_shared_storage_is_counted_only_once(compare):
    model = torch.nn.Linear(4, 4, bias=False)
    model.alias = torch.nn.Parameter(model.weight.detach())
    assert len(list(model.parameters())) == 2
    assert compare.weight_bytes(model) == 16 * model.weight.element_size()
