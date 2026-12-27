import json
from importlib import import_module
from pathlib import Path
from statistics import median

import pytest
import torch

from kvern.experiments.tensors import layout, time_calls


@pytest.fixture
def lesson(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks/experiments"))
    return import_module("tensors")


def test_transpose_changes_strides_without_copying():
    demo = layout()
    assert demo["matrix"]["stride"] == [4, 1]
    assert demo["transpose"]["stride"] == [1, 4]
    assert demo["transpose"]["shares_storage"]
    assert not demo["transpose"]["contiguous"]
    assert demo["packed"]["shape"] == demo["transpose"]["shape"] == [4, 3]
    assert demo["packed"]["stride"] == [3, 1]
    assert demo["packed"]["bytes"] == 48
    assert not demo["packed"]["shares_storage"]
    assert demo["broadcast_sum"] == [12, 28, 44]
    assert demo["gram_matrix"][0] == [14, 38, 62]


def test_cpu_benchmark_checks_the_work_and_profiles_separately(lesson, tmp_path):
    path = tmp_path / "cpu.json"
    threads = torch.get_num_threads()
    lesson.main(["--sizes", "32", "--repeats", "2", "--profile", "--output", str(path)])
    assert torch.get_num_threads() == threads
    report = json.loads(path.read_text())
    assert report["gpu"] is None
    [run] = report["runs"]
    assert run["allocation"]["payload_bytes"] == 32 * 32 * 4
    assert run["allocation"]["cuda_live"] is None
    assert {"aten::mm", "aten::add"} <= {row["operation"] for row in run["profile"]}
    assert all(row["self_cuda_us"] is None for row in run["profile"])
    copy, add, mm = run["rows"]
    assert (copy["logical_bytes"], copy["flops"]) == (8192, 0)
    assert add["logical_bytes"] == mm["logical_bytes"] == 12288
    assert add["flops_per_byte"] == 1 / 12
    assert mm["flops_per_byte"] == 32 / 6
    for row in run["rows"]:
        assert row["host_return_us"] is None
        assert len(row["completed_us"]) == 2
        assert median(row["completed_us"]) == row["median_us"] > 0
        assert row["effective_GB_per_s"] == pytest.approx(
            row["logical_bytes"] / row["median_us"] / 1000
        )


@pytest.mark.parametrize("wait_each", [False, True])
def test_mock_cuda_waits_for_the_warmup_and_each_sample(monkeypatch, wait_each):
    log = []
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: log.append(("wait", d)))
    result = time_calls(lambda: log.append("call"), device, 3, 2, wait_each=wait_each)
    wait = ("wait", device)
    sample = ["call", wait] * 3 if wait_each else ["call"] * 3 + [wait]
    assert log == ["call", wait] + sample * 2
    assert all(
        host <= done
        for host, done in zip(result["host_return_us"], result["completed_us"], strict=True)
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--cuda"],
        ["--sizes", "8192"],
        ["--sizes", "32", "32"],
        ["--repeats", "0"],
        ["--repeats", "21"],
    ],
)
def test_unavailable_device_and_unsafe_sizes_are_refused(lesson, monkeypatch, args):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        lesson, "experiment", lambda *_args, **_kwargs: pytest.fail("ran benchmark")
    )
    with pytest.raises(SystemExit) as exc:
        lesson.main(args)
    assert exc.value.code == 2
