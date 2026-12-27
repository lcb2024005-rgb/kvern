"""The scripts that drive the engine directly, run with a tiny random model.

These check that the scripts work and report what they should. The times mean nothing here.
"""

import json
from importlib import import_module
from pathlib import Path

import pytest

from kvern.config import EngineConfig
from kvern.engine import InferenceEngine
from kvern.tokenizer.tokenizer import Tokenizer


@pytest.fixture
def run(tiny_qwen, byte_tokenizer, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    engine = InferenceEngine(tiny_qwen, Tokenizer(byte_tokenizer), EngineConfig())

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
    report = run("profile_engine", "--prompt-tokens", "20", "--new-tokens", "4", "--requests", "2")
    prefill, decode = report["stages"]
    assert (prefill["stage"], prefill["model_calls"]) == ("prefill", 1)
    assert (decode["stage"], decode["model_calls"]) == ("decode", 3)
    for stage in (prefill, decode):
        assert stage["seconds"] > 0
        names = [op["name"] for op in stage["operations"]]
        assert any("scaled_dot_product" in name for name in names), names
        assert sum(op["share"] for op in stage["operations"]) <= 1.001
    assert "| prefill |" in capsys.readouterr().out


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
