"""Check the work and the measurements. Neither implementation has to win."""

import json
import math
from importlib import import_module
from pathlib import Path
from statistics import median

import pytest
import torch


@pytest.fixture
def kernels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "benchmarks"))
    return import_module("compare_kernels")


def test_both_caches_attend_to_every_token_in_the_right_row(kernels):
    # With zero scores the last query must return the mean of its own row.
    q = torch.zeros(2, 2, 48, 8)
    k = torch.ones_like(q)
    v = torch.arange(q.numel(), dtype=q.dtype).reshape_as(q)
    expected = v.mean(dim=2, keepdim=True)
    for decode in kernels.cache_steps(q, k, v):
        torch.testing.assert_close(decode(), expected)
        torch.testing.assert_close(decode(), expected)


def test_disagreement_is_caught_before_timing(kernels, monkeypatch):
    monkeypatch.setattr(kernels, "Timer", lambda fn: pytest.fail("timed incorrect results"))
    with pytest.raises(AssertionError):
        kernels.measure(lambda: torch.zeros(1), lambda: torch.ones(1), 1)


def test_comparison_reports_the_observations_and_restores_threads(kernels, tmp_path):
    report = tmp_path / "results" / "kernels.json"
    threads = torch.get_num_threads()
    kernels.main(["--lengths", "16", "64", "--repeats", "2", "--output", str(report)])
    assert torch.get_num_threads() == threads
    data = json.loads(report.read_text())
    assert (data["device"], data["threads"], data["repeats"]) == ("cpu", 1, 2)
    assert [row["tokens"] for row in data["rows"]] == [16, 64]
    for row in data["rows"]:
        for stage, left, right in [
            ("cache", "blocks", "contiguous"),
            ("attention", "eager", "sdpa"),
        ]:
            pair = row[stage]
            for name in (left, right):
                times = pair[name]["samples_us"]
                assert len(times) == 2 and all(math.isfinite(t) and t > 0 for t in times)
                assert pair[name]["median_us"] == median(times)
                assert 1 <= pair[name]["calls_per_sample"] <= 512
            assert (
                pair[f"{left}_over_{right}"] == pair[left]["median_us"] / pair[right]["median_us"]
            )
            assert 0 <= pair["max_abs_error"] < 1e-4


@pytest.mark.parametrize(
    "args",
    [
        ["--lengths", "0"],
        ["--lengths", "4096"],
        ["--lengths", "32", "32"],
        ["--repeats", "0"],
        ["--repeats", "21"],
    ],
)
def test_bad_sizes_are_refused_before_allocating(kernels, args, monkeypatch):
    monkeypatch.setattr(kernels, "compare", lambda *_: pytest.fail("ran the benchmark"))
    with pytest.raises(SystemExit) as exc:
        kernels.main(args)
    assert exc.value.code == 2
