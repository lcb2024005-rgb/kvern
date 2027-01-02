"""Charts must show the numbers of their files, and leave out what was never measured."""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).parents[2]
SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def charts(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import charts

    monkeypatch.setattr(charts, "ASSETS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["charts"])
    return charts


def test_every_recorded_result_can_be_drawn(charts, monkeypatch, tmp_path):
    monkeypatch.setattr(charts, "RESULTS", ROOT / "results")
    charts.main()
    drawn = list(tmp_path.glob("*.svg"))
    assert drawn
    for path in drawn:
        ElementTree.parse(path)


def test_missing_results_are_skipped_and_named(charts, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(charts, "RESULTS", tmp_path / "none")
    charts.main()
    assert not list(tmp_path.glob("*.svg"))
    assert capsys.readouterr().out.count("Skipped") == len(charts.CHARTS)


def test_marks_have_the_recorded_values_and_heights(charts, monkeypatch, tmp_path):
    rows = [
        {"policy": name, "mean_latency_s": mean, "max_latency_s": longest}
        for name, mean, longest in (("fcfs", 2.0, 4.0), ("shortest", 1.0, 4.0))
    ]
    report = {"dtype": "torch.float32", "requests": 6, "slots": 1, "rows": rows}
    (tmp_path / "policies_cpu.json").write_text(json.dumps(report))
    monkeypatch.setattr(charts, "RESULTS", tmp_path)
    charts.policies()
    root = ElementTree.parse(tmp_path / "policies.svg").getroot()
    titles = [t.text for t in root.iter(f"{SVG}title")]
    assert titles == [
        "First come, first served, Mean: 2",
        "First come, first served, Longest: 4",
        "Shortest first, Mean: 1",
        "Shortest first, Longest: 4",
    ]
    frame = charts.Chart("", "", "", "", 4, "")
    assert frame.y(0) - frame.y(2) == pytest.approx(2 * (frame.y(0) - frame.y(1)))


def test_servers_are_drawn_from_the_same_report(charts, monkeypatch, tmp_path):
    def summary(value):
        return {"median": value, "ci95": [value, value]}

    rows = [
        {"server": name, "clients": n, "tokens_per_s": summary(n * speed), "ttft_ms": summary(9)}
        for n in (1, 2)
        for name, speed in (("kvern", 10), ("vllm", 30))
    ]
    (tmp_path / "gpu").mkdir()
    report = {"gpu": {"name": "Tesla T4"}, "repeats": 5, "rows": rows}
    (tmp_path / "gpu" / "servers.json").write_text(json.dumps(report))
    monkeypatch.setattr(charts, "RESULTS", tmp_path)
    charts.servers()
    root = ElementTree.parse(tmp_path / "gpu-throughput.svg").getroot()
    titles = [t.text for t in root.iter(f"{SVG}title")]
    assert titles == ["vLLM, 1: 30", "vLLM, 2: 60", "Kvern, 1: 10", "Kvern, 2: 20"]
    assert (tmp_path / "gpu-ttft.svg").exists()


@pytest.mark.parametrize("largest", [0.03, 0.4, 1, 4, 9.99, 24.6, 100, 307, 11_696])
def test_the_axis_starts_at_zero_and_covers_the_data(charts, largest):
    steps = charts.ticks(largest)
    assert steps[0] == 0 and steps[-1] >= largest
    assert 2 <= len(steps) <= 9
