"""Draw docs/assets/*.svg from recorded results. Nothing is measured, estimated or smoothed here.

    python benchmarks/charts.py

A chart whose result file does not exist is skipped, and the script says so. The SVG files are
written directly, so that no plotting library is needed. Open one in a browser and point at a
mark to see its exact value.
"""

import argparse
import json
from html import escape
from pathlib import Path
from statistics import median

RESULTS, ASSETS = Path("results"), Path("docs/assets")
SERIES = ("#257de0", "#f47230", "#00b894")  # Told apart with any kind of colour vision.
INK, MUTED, GRID, AXIS, PAPER = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
WIDTH, HEIGHT = 760, 420
LEFT, TOP, BOTTOM = 70, 104, 62


def text(x, y, content, size=12, color=MUTED, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(content))}</text>'
    )


def number(value: float) -> str:
    if value >= 100 or value == int(value):
        return f"{value:,.0f}"
    return f"{value:.1f}" if value >= 10 else f"{value:.2g}"


def ticks(largest: float) -> list[float]:
    """Round steps from zero to just above the largest value."""
    unit = 10.0 ** (len(str(int(largest))) - 1) if largest >= 1 else 0.1
    step = next(s * unit for s in (0.1, 0.2, 0.5, 1, 2, 5) if largest / (s * unit) <= 6)
    return [round(i * step, 6) for i in range(int(largest / step) + 2)]


class Chart:
    """A frame with one vertical axis that starts at zero."""

    def __init__(self, title, about, x_label, y_label, largest, source, margin=24):
        self.steps = ticks(largest)
        self.right, self.bottom = WIDTH - margin, HEIGHT - BOTTOM
        self.parts = [
            text(16, 28, title, 17, INK, weight=600),
            text(16, 48, about),
            text(LEFT, TOP - 12, y_label),
            text((LEFT + self.right) / 2, HEIGHT - 26, x_label, anchor="middle"),
            text(16, HEIGHT - 8, f"Data: {source}", 11),
        ]
        for step in self.steps:
            y, color = self.y(step), GRID if step else AXIS
            self.parts.append(
                f'<line x1="{LEFT}" y1="{y:.1f}" x2="{self.right}" y2="{y:.1f}" stroke="{color}"/>'
            )
            self.parts.append(text(LEFT - 8, y + 4, number(step), anchor="end"))
        self.title = title

    def y(self, value: float) -> float:
        return self.bottom - value / self.steps[-1] * (self.bottom - TOP)

    def legend(self, names) -> None:
        x = 16
        for name, color in zip(names, SERIES, strict=False):
            self.parts.append(
                f'<rect x="{x}" y="61" width="11" height="11" rx="2" fill="{color}"/>'
            )
            self.parts.append(text(x + 17, 71, name))
            x += 34 + 6.6 * len(name)

    def interval(self, x, ends) -> None:
        """The 95% confidence interval as a thin line."""
        if ends:
            low, high = self.y(ends[0]), self.y(ends[1])
            self.parts.append(
                f'<path d="M{x - 3:.1f} {low:.1f}h6M{x - 3:.1f} {high:.1f}h6'
                f'M{x:.1f} {low:.1f}V{high:.1f}" stroke="{INK}" fill="none"/>'
            )

    def save(self, name: str) -> None:
        body = "\n".join(self.parts)
        ASSETS.mkdir(parents=True, exist_ok=True)
        (ASSETS / f"{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
            f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="{escape(self.title)}" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif">\n'
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{PAPER}"/>\n{body}\n</svg>\n',
            encoding="utf-8",
            newline="\n",
        )
        print("Drew", ASSETS / f"{name}.svg")


def top(summary) -> float:
    """The highest point that a mark with this median and interval reaches."""
    return max([summary["median"], *summary["ci95"]])


def plain(value: float) -> dict:
    return {"median": value, "ci95": []}


def bars(name, title, about, x_label, y_label, groups, series, source) -> None:
    """`series` maps a name to one summary (median and interval) for each group, or None."""
    largest = max(top(s) for values in series.values() for s in values if s)
    chart = Chart(title, about, x_label, y_label, largest, source)
    if len(series) > 1:
        chart.legend(series)
    slot = (chart.right - LEFT) / len(groups)
    width = min(24, slot * 0.8 / len(series) - 2)
    for i, group in enumerate(groups):
        middle = LEFT + slot * (i + 0.5)
        present = [(j, s, v[i]) for j, (s, v) in enumerate(series.items()) if v[i]]
        x = middle - (len(present) * (width + 2) - 2) / 2
        for j, label, summary in present:
            y = chart.y(summary["median"])
            r = min(4, chart.bottom - y)
            chart.parts.append(
                f'<path d="M{x:.1f} {chart.bottom:.1f}V{y + r:.1f}q0 {-r:.1f} {r:.1f} {-r:.1f}'
                f'h{width - 2 * r:.1f}q{r:.1f} 0 {r:.1f} {r:.1f}V{chart.bottom:.1f}z" '
                f'fill="{SERIES[j]}"><title>{escape(f"{group}, {label}")}: '
                f"{number(summary['median'])}</title></path>"
            )
            chart.interval(x + width / 2, summary["ci95"])
            chart.parts.append(
                text(
                    x + width / 2,
                    chart.y(top(summary)) - 6,
                    number(summary["median"]),
                    11,
                    INK,
                    "middle",
                )
            )
            x += width + 2
        chart.parts.append(text(middle, chart.bottom + 18, group, anchor="middle"))
    chart.save(name)


def lines(name, title, about, x_label, y_label, xs, series, source) -> None:
    largest = max(top(s) for values in series.values() for s in values)
    chart = Chart(title, about, x_label, y_label, largest, source, margin=130)
    if len(series) > 1:
        chart.legend(series)
    low, high = min(xs), max(xs)
    places = [LEFT + 20 + (x - low) / (high - low) * (chart.right - LEFT - 30) for x in xs]
    for x, place in zip(xs, places, strict=True):
        chart.parts.append(text(place, chart.bottom + 18, f"{x:,g}", anchor="middle"))
    ends = []
    for (label, values), color in zip(series.items(), SERIES, strict=False):
        points = [(p, chart.y(v["median"])) for p, v in zip(places, values, strict=True)]
        path = "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
        chart.parts.append(
            f'<path d="M{path}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for (x, y), at, value in zip(points, xs, values, strict=True):
            chart.interval(x, value["ci95"])
            chart.parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{PAPER}" '
                f'stroke-width="2"><title>{escape(label)}, {at:,g}: '
                f"{number(value['median'])}</title></circle>"
            )
        ends.append([points[-1][1], f"{label if len(series) > 1 else ''}", values[-1]["median"]])
    # Names at the line ends, unless they would overlap. The legend has them anyway.
    ends.sort()
    apart = all(b[0] - a[0] >= 16 for a, b in zip(ends, ends[1:], strict=False))
    for y, label, value in ends if apart else []:
        chart.parts.append(
            text(places[-1] + 12, y + 4, f"{number(value)}  {label}".strip(), 12, INK)
        )
    chart.save(name)


def read(path: str) -> dict:
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def machine(report) -> str:
    where = report.get("processor", "").replace("(R)", "").replace("(TM)", "")
    where = where.replace("12th Gen ", "")
    # Older results hold only the family of the processor. They come from the same laptop.
    if not where or "Family" in where:
        where = "Intel Core i7-1260P"
    if report.get("gpu"):
        where = report["gpu"]["name"]
    dtype = {"float32": "FP32", "float16": "FP16"}.get(report["dtype"].split(".")[-1], "")
    return f"Qwen2.5-0.5B-Instruct, {dtype}, {where}"


def batching(source="engineering/batching_modes_cpu.json", name="batching"):
    report = read(source)
    rows = {(r["batching"], r["slots"]): r["tokens_per_s"] for r in report["rows"]}
    slots = sorted({s for mode, s in rows if mode != "serial"})
    names = {
        "static": "Static, finished rows go on",
        "compacting": "Finished rows are dropped",
        "continuous": "Their slots are refilled",
    }
    series = {
        label: [rows["serial", 1] if mode == "static" else None]
        + [rows.get((mode, s)) for s in slots]
        for mode, label in names.items()
    }
    count, total = len(report["output_lengths"]), sum(report["output_lengths"])
    bars(
        name,
        "Throughput by kind of batching",
        f"{machine(report)}. {count} requests, {total} output tokens. Lines: 95% CI",
        "Requests at a time",
        "Output tokens per second",
        ["1 (serial)", *map(str, slots)],
        series,
        f"results/{source}",
    )


def prefix(source="engineering/prefix_reuse_cpu.json", name="prefix-reuse"):
    report = read(source)
    lines(
        name,
        "Time to first token when a prompt begins like an earlier one",
        f"{machine(report)}. Prompts of {report['prompt_tokens']} tokens. Lines: 95% CI",
        "Prompt tokens found in the cache",
        "Milliseconds",
        [r["reused_tokens"] for r in report["rows"]],
        {"Time to first token": [r["ttft_ms"] for r in report["rows"]]},
        f"results/{source}",
    )


def cache_exchange():
    from statistics_tools import summarize

    files = {v: sorted(RESULTS.glob(f"engineering/step_{v}_*.json")) for v in ("old", "new")}
    if not files["old"] or not files["new"]:
        raise FileNotFoundError("results/engineering/step_old_1.json")
    reports = {v: [json.loads(p.read_text(encoding="utf-8")) for p in f] for v, f in files.items()}
    cases = [(s["rows"], s["context"]) for s in reports["new"][0]["steps"]]
    series = {}
    for version, label in (("old", "Before"), ("new", "After")):
        runs = [
            {(s["rows"], s["context"]): s["cache_ms"]["median"] for s in r["steps"]}
            for r in reports[version]
        ]
        series[label] = [summarize([run[case] for run in runs]) for case in cases]
    bars(
        "cache-exchange",
        "Storing and joining the KV cache in one decode step",
        f"{machine(reports['new'][0])}. Medians of {len(files['new'])} alternating runs, 95% CI",
        "Requests x tokens of context",
        "Milliseconds per step",
        [f"{rows} x {context:,}" for rows, context in cases],
        series,
        "results/engineering/step_*.json",
    )


def cache_on_off():
    report = read("engineering/kv_cache_cpu.json")
    rows = report["rows"]
    about = f"{machine(report)}. One request, {report['repeats']} repeats"
    sizes = [r["prompt_tokens"] for r in rows]
    lines(
        "decode-latency",
        "Time per token with and without the KV cache",
        about,
        "Prompt tokens",
        "Milliseconds per output token",
        sizes,
        {
            name: [plain(r[key]["tpot_ms"]) for r in rows]
            for key, name in (("uncached", "No cache"), ("cached", "KV cache"))
        },
        "results/engineering/kv_cache_cpu.json",
    )
    lines(
        "ttft-prompt",
        "Time to first token by prompt length",
        about,
        "Prompt tokens",
        "Milliseconds",
        sizes,
        {"Time to first token": [plain(r["cached"]["ttft_ms"]) for r in rows]},
        "results/engineering/kv_cache_cpu.json",
    )


def clients():
    trials = read("clients_cpu.json")["trials"]
    counts = [r["clients"] for r in trials[0]["rows"]]

    def middle(pick):
        return [plain(median(pick(t["rows"][i]) for t in trials)) for i in range(len(counts))]

    about = f"Qwen2.5-0.5B-Instruct, FP32, Intel Core i7-1260P. Median of {len(trials)} trials"
    lines(
        "clients-throughput",
        "Throughput by number of clients",
        about + ". Each client waits for its answer",
        "Clients at the same time",
        "Output tokens per second",
        counts,
        {"Throughput": middle(lambda r: r["tokens_per_s"])},
        "results/clients_cpu.json",
    )
    lines(
        "clients-latency",
        "Duration of a request by number of clients",
        about + ". Each client waits for its answer",
        "Clients at the same time",
        "Seconds, median request",
        counts,
        {"Duration": middle(lambda r: r["e2e_s"]["p50"])},
        "results/clients_cpu.json",
    )


def load():
    source = "engineering/load_open_cpu_bf16.json"
    report = read(source)
    rows = [r for r in report["rows"] if r["workload"] == "shared"]
    fewest = min(r["ttft_s"]["count"] for r in rows)
    lines(
        "load-ttft",
        "Time to first token by arrival rate",
        "Qwen2.5-0.5B-Instruct, BF16, Intel Core i7-1260P. Open loop, "
        f"at least {fewest} completed requests per point",
        "Requests per second",
        "Seconds",
        [r["rate_per_s"] for r in rows],
        {f"{p}": [plain(r["ttft_s"][p]) for r in rows] for p in ("p95", "p50")},
        f"results/{source}",
    )


def policies():
    report = read("policies_cpu.json")
    rows = report["rows"]
    names = {"fcfs": "First come, first served", "shortest": "Shortest first"}
    bars(
        "policies",
        "Latency by scheduling policy",
        f"{machine(report)}. {report['requests']} requests, {report['slots']} slot(s)",
        "Policy",
        "Seconds",
        [names.get(r["policy"], r["policy"]) for r in rows],
        {
            "Mean": [plain(r["mean_latency_s"]) for r in rows],
            "Longest": [plain(r["max_latency_s"]) for r in rows],
        },
        "results/policies_cpu.json",
    )


def gpu_batching():
    batching("gpu/batching_modes.json", "gpu-batching")


def gpu_prefix():
    prefix("gpu/prefix_reuse.json", "gpu-prefix-reuse")


def servers():
    source = "gpu/servers.json"
    report = read(source)
    rows = {(r["server"], r["clients"]): r for r in report["rows"]}
    counts = sorted({count for _, count in rows})
    names = {"vllm": "vLLM", "kvern": "Kvern"}
    about = (
        f"Qwen2.5-0.5B-Instruct, FP16, {report['gpu']['name']}. Each client waits for its answer. "
        f"{report['repeats']} rounds. Lines: 95% CI"
    )
    for name, title, unit, key in (
        ("gpu-throughput", "Throughput", "Output tokens per second", "tokens_per_s"),
        ("gpu-ttft", "Time to first token", "Milliseconds, median request", "ttft_ms"),
    ):
        lines(
            name,
            f"{title} of Kvern and vLLM by number of clients",
            about,
            "Clients at the same time",
            unit,
            counts,
            {label: [rows[server, c][key] for c in counts] for server, label in names.items()},
            f"results/{source}",
        )


CHARTS = (
    batching,
    prefix,
    cache_exchange,
    cache_on_off,
    clients,
    load,
    policies,
    gpu_batching,
    gpu_prefix,
    servers,
)


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    for chart in CHARTS:
        try:
            chart()
        except FileNotFoundError as error:
            print(f"Skipped {chart.__name__}: no {error.filename or error}")


if __name__ == "__main__":
    main()
