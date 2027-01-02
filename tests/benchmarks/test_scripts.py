"""The scripts that drive the engine directly, run with a tiny random model.

These check that the scripts work and report what they should. The times mean nothing here.
"""

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvern.config import EngineConfig
from kvern.engine import InferenceEngine
from kvern.models.qwen import QwenModel
from kvern.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def run(tiny_qwen, byte_tokenizer, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    # The same weights, but with room for the longer prompts of some scenarios.
    config = replace(tiny_qwen.config, max_context=1024)
    model = QwenModel.from_weights(config, tiny_qwen.state_dict())
    engine = InferenceEngine(model, Tokenizer(byte_tokenizer), EngineConfig())

    def run(name, *arguments):
        module = import_module(name)
        monkeypatch.setattr(module, "load_engine", lambda args: engine)
        report = tmp_path / "report.json"
        monkeypatch.setattr("sys.argv", [name, "--output", str(report), *arguments])
        module.main()
        return json.loads(report.read_text())

    return run


def test_policies_are_compared_on_the_same_work(run):
    report = run("benchmark_policies", "--repeats", "1", "--slots", "1")
    rows = {row["policy"]: row for row in report["rows"]}
    assert set(rows) == {"fcfs", "shortest"}
    assert rows["fcfs"]["order"] == list(range(len(report["requests"])))
    # The long request arrives first. Only the second policy lets the short ones pass it.
    assert rows["shortest"]["order"][-1] == 0
    assert all(0 < row["mean_latency_s"] <= row["max_latency_s"] for row in rows.values())
    assert report["gpu_memory"] is None


def test_the_profile_separates_prefill_from_decode(run, capsys):
    options = "--prompt-tokens 20 --new-tokens 4 --requests 2 --repeats 1"
    report = run("profile_engine", *options.split())
    prefill, decode = report["stages"]
    assert (prefill["stage"], prefill["model_calls"]) == ("prefill", 1)
    assert (decode["stage"], decode["model_calls"]) == ("decode", 3)
    for stage in (prefill, decode):
        assert stage["seconds"] > 0
        names = [op["name"] for op in stage["operations"]]
        assert any("scaled_dot_product" in name for name in names), names
        assert sum(op["share"] for op in stage["operations"]) <= 1.001
        assert stage["ms_per_call"]["median"] > 0 and stage["ms_per_call_with_text"]["median"] > 0
    assert "| prefill |" in capsys.readouterr().out


def test_gpu_kernels_are_not_counted_twice(monkeypatch):
    """The profiler lists a kernel under the operation that started it and as its own event."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    script = import_module("profile_engine")

    def event(key, device, count, on_gpu, on_cpu=0):
        return SimpleNamespace(
            key=key,
            device_type=getattr(script.DeviceType, device),
            is_user_annotation=False,
            count=count,
            self_device_time_total=on_gpu,
            self_cpu_time_total=on_cpu,
        )

    events = [
        event("aten::mm", "CPU", 2, 300, on_cpu=40),
        event("aten::mul", "CPU", 5, 100, on_cpu=60),
        event("gemm_kernel", "CUDA", 2, 300),
        event("mul_kernel", "CUDA", 5, 100),
    ]
    found = script.break_down(events, cuda=True, top=5)
    assert {op["name"]: op["share"] for op in found["operations"]} == {
        "aten::mm": 0.75,
        "aten::mul": 0.25,
    }
    assert found["cpu_operations"][0] == {"name": "aten::mul", "share": 0.6, "count": 5}
    assert (found["kernels"], found["kernel_seconds"]) == (7, 400 / 1e6)


def test_generated_lengths_each_use_a_new_cache(run):
    report = run(
        "benchmark_kv_cache",
        "--prompt-lengths",
        "8",
        "--new-tokens",
        "3",
        "--output-lengths",
        "20",
        "4",
        "--repeats",
        "2",
    )
    short, long = report["output_sweep"]
    assert [short["new_tokens"], long["new_tokens"]] == [4, 20]
    assert short["prompt_tokens"] == long["prompt_tokens"] == 8
    assert 0 < short["kv_cache_bytes"] < long["kv_cache_bytes"]
    assert len(long["elapsed_s"]) == 2 and min(long["elapsed_s"]) > 0


@pytest.mark.parametrize(
    "arg", ["--repeats", "--prompt-lengths", "--new-tokens", "--output-lengths"]
)
def test_invalid_cache_measurements_are_rejected(run, arg):
    with pytest.raises(SystemExit, match="2"):
        run("benchmark_kv_cache", arg, "0")


def test_batching_modes_do_the_same_work_and_are_compared_in_pairs(run):
    report = run("benchmark_batching", "--slots", "2", "--repeats", "5", "--prompt-tokens", "8")
    rows = {row["batching"]: row for row in report["rows"]}
    assert list(rows) == ["serial", "static", "compacting", "continuous"]
    assert all(
        len(row["seconds"]) == 5 and len(row["tokens_per_s"]["ci95"]) == 2 for row in report["rows"]
    )
    assert set(rows["continuous"]) >= {"speed_against_static", "speed_against_compacting"}
    pairs = zip(rows["static"]["seconds"], rows["continuous"]["seconds"], strict=True)
    assert rows["continuous"]["speed_against_static"]["samples"] == [a / b for a, b in pairs]
    for key in ("commit", "torch", "transformers", "python", "processor", "background_load_now"):
        assert report[key] is not None, key


def test_batching_with_arrivals(run):
    report = run("benchmark_batching", "--slots", "2", "--repeats", "1", "--arrivals", "500")
    assert [row["batching"] for row in report["rows"]] == ["gated", "continuous"]
    assert report["arrival_times_s"] == sorted(report["arrival_times_s"])
    assert report["rows"][0]["tokens_per_s"]["ci95"] == []  # One run says nothing about spread.


def test_scheduling_scenarios_show_what_the_options_change(run):
    report = run("benchmark_scheduling", "--repeats", "1", "--only", "overtaking", "reservation")
    rows = {(row["scenario"], row["setting"]): row for row in report["rows"]}
    early = "reservation, early stops"
    assert rows[early, "incremental"]["mean_running"] > rows[early, "full"]["mean_running"]
    assert rows["reservation, full length", "incremental"]["preemptions"] > 0
    assert rows["reservation, full length", "full"]["preemptions"] == 0
    large = 1
    strict, limited = (rows["overtaking", f"at most {n}"]["ttft_s"][0] for n in (0, 3))
    assert max(strict[2:]) > strict[large] > 0
    assert sum(t < limited[large] for t in limited[2:]) == 3


def test_step_costs_are_split_and_the_cache_code_is_put_back(run):
    from kvern.cache.kv_cache import CacheView

    before = CacheView.update
    report = run("benchmark_step", "--rows", "1", "2", "--contexts", "32", "--repeats", "2")
    assert CacheView.update is before
    assert [row["rows"] for row in report["steps"]] == [1, 2]
    assert (
        report["steps"][1]["joined_bytes_per_layer"]
        == 2 * report["steps"][0]["joined_bytes_per_layer"]
    )
    assert {"host_ms", "device_ms"} <= set(report["sampling"][0])


def test_prefix_reuse_grows_with_the_shared_part(run):
    report = run(
        "benchmark_prefix_cache", "--prompt-tokens", "70", "--shared-tokens", "0", "32", "64"
    )
    assert [row["reused_tokens"] for row in report["rows"]] == [0, 32, 64]
    assert all(len(row["ttft_ms"]["samples"]) == 5 for row in report["rows"])


def test_the_gpu_check_runs_through(tiny_model, byte_tokenizer, monkeypatch, tmp_path):
    """On a CPU, because these machines have no GPU. It must at least not fail on its own."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    script = import_module("gpu_check")
    tiny_model.save_pretrained(tmp_path / "tiny")
    byte_tokenizer.save_pretrained(tmp_path / "tiny")
    config = {"model": {"name": str(tmp_path / "tiny")}, "cache": {"memory_budget_mb": 1}}
    (tmp_path / "tiny.yaml").write_text(json.dumps(config))
    monkeypatch.setattr(script, "oversized_cache", lambda *args: "RuntimeError: too large")
    output = tmp_path / "gpu" / "check.json"
    options = "--device cpu --dtypes float32 bfloat16 --rows 1 2 --contexts 32 --repeats 2 "
    options += "--prompt-tokens 48"
    files = ["--config", str(tmp_path / "tiny.yaml"), "--output", str(output)]
    monkeypatch.setattr("sys.argv", ["gpu_check", *options.split(), "--new-tokens", "4", *files])
    script.main()
    full, half = json.loads(output.read_text())["formats"]
    # The same format on the same device must give the same scores.
    assert full["max_logit_difference"] == 0 and full["agreeing_tokens"] == [4] * 6
    assert full["huggingface"]["max_logit_difference"] < 1e-4
    assert full["huggingface"]["agreeing_tokens"] == full["agreeing_tokens_together"] == [4] * 6
    assert half["dtype"] == "torch.bfloat16" and half["finite"]
    assert half["max_logit_difference"] > 0
    assert half["memory"]["weight_bytes"] * 2 == full["memory"]["weight_bytes"]
    assert len(full["sampling"]) == 4 and len(full["decode"]) == 2
