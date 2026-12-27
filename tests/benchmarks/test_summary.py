"""Compare the real decoding paths with a tiny, local, random Qwen checkpoint."""

import json
import weakref
from importlib import import_module
from pathlib import Path

import pytest
import torch


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    return import_module("benchmark_summary")


def test_one_model_at_a_time_and_the_same_tokens_in_all_six_modes(
    bench, tiny_model, byte_tokenizer, tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "tiny"
    tiny_model.save_pretrained(folder)
    byte_tokenizer.save_pretrained(folder)
    config = tmp_path / "model.yaml"
    config.write_text(json.dumps({"model": {"name": str(folder), "device": "cpu"}}))
    path = tmp_path / "results" / "summary.json"
    original, from_pretrained = bench.load_model, bench.AutoModelForCausalLM.from_pretrained
    models, widths = [], []

    def load(config):
        model = original(config)
        models.append(weakref.ref(model))
        return model

    def reference(folder, **kwargs):
        assert len(models) == 1 and models[0]() is None
        assert kwargs["local_files_only"] and kwargs["use_safetensors"]
        model = from_pretrained(folder, **kwargs)

        def record(module, args, kwargs):
            widths.append(kwargs["input_ids"].shape[-1])

        model.register_forward_pre_hook(record, with_kwargs=True)
        return model

    monkeypatch.setattr(bench, "load_model", load)
    monkeypatch.setattr(bench.AutoModelForCausalLM, "from_pretrained", reference)
    monkeypatch.setattr(bench, "snapshot_download", lambda *a, **k: pytest.fail("local files only"))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        bench.main(["--config", str(config), "--output", str(path), "--repeats", "2"])
    finally:
        torch.set_num_threads(threads)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["greedy_tokens_match"] and report["device"] == "cpu"
    assert report["prompt_tokens"] == report["new_tokens"] == 32
    assert report["requests_per_run"] == report["repeats"] == 2
    assert report["warmups_per_mode"] == 1
    assert widths == ([32] + [1] * 31) * 3
    assert [row["mode"] for row in report["rows"]] == [
        "Uncached",
        "KV-cached",
        "Static batching",
        "Continuous batching",
        "Optimized Kvern (hot prefix)",
        "Hugging Face (cached)",
    ]
    for i, row in enumerate(report["rows"]):
        runs = row["runs"]
        assert len(runs) == 2 and row["peak_vram_bytes"] is None
        assert row["tokens_per_s"] == pytest.approx(128 / sum(r["seconds"] for r in runs))
        assert row["ttft_ms"] > 0 and row["tpot_ms"] > 0
        for run in runs:
            assert run["cached_prompt_tokens"] == ([16, 16] if i == 4 else [0, 0])
            assert run["peak_vram_bytes"] is None
            assert len(run["ttft_ms"]) == len(run["tpot_ms"]) == 2
    assert "| Hugging Face (cached) |" in capsys.readouterr().out


@pytest.mark.parametrize("fault", ["different token", "short", "cache", "timing"])
def test_invalid_second_repetition_cannot_be_reported(bench, fault):
    calls = 0

    def generate():
        nonlocal calls
        calls += 1
        outputs = [[1] * 32, [2] * 32]
        first, decode, reused = [0.1, 0.2], [0.3, 0.4], [0, 0]
        if calls == 3:
            if fault == "different token":
                outputs[1][-1] = 1
            elif fault == "short":
                outputs[0].pop()
            elif fault == "cache":
                reused[1] = 16
            else:
                first[0] = float("nan")
        return outputs, first, decode, reused

    with pytest.raises(ValueError):
        bench.measure("candidate", generate, torch.device("cpu"), 2)
    assert calls == 3


def test_repeats_must_be_positive_before_loading_a_checkpoint(bench):
    with pytest.raises(SystemExit) as exc:
        bench.main(["--repeats", "0"])
    assert exc.value.code == 2
