#!/usr/bin/env python3
"""Sample vLLM Prometheus telemetry for AgentRT serving experiments.

The script is version-tolerant: vLLM metric names vary across releases, so it
stores every metric whose name mentions TTFT, TPOT, KV/cache, scheduler, queue,
or request latency. It also emits a compact summary that reports whether each
class of telemetry was observed.
"""

from __future__ import annotations

import argparse
import csv
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Iterable


INTERESTING = re.compile(
    r"(ttft|time_to_first|first_token|tpot|time_per_output|per_output|kv|cache|block|queue|waiting|running|swapped|latency|request)",
    re.IGNORECASE,
)


def scrape(url: str, timeout_s: float) -> dict[str, float]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+)$", line)
        if not match:
            continue
        name = match.group(1)
        labels = match.group(2) or ""
        if not INTERESTING.search(name) and not INTERESTING.search(labels):
            continue
        key = name + labels
        try:
            out[key] = float(match.group(3))
        except ValueError:
            continue
    return out


def classify(name: str) -> str:
    lower = name.lower()
    if "first_token" in lower or "time_to_first" in lower or "ttft" in lower:
        return "ttft"
    if "per_output" in lower or "tpot" in lower:
        return "tpot"
    if "kv" in lower or "cache" in lower or "block" in lower:
        return "kv_cache"
    if "queue" in lower or "waiting" in lower or "running" in lower or "swapped" in lower:
        return "scheduler"
    if "latency" in lower or "request" in lower:
        return "request_latency"
    return "other"


def write_summary(samples: list[dict[str, float]], output_md: Path, output_summary_csv: Path) -> None:
    by_metric: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        for key, value in sample.items():
            by_metric[key].append(value)

    summary_rows = []
    for key, values in sorted(by_metric.items()):
        if not values:
            continue
        summary_rows.append(
            {
                "class": classify(key),
                "metric": key,
                "samples": len(values),
                "first": values[0],
                "last": values[-1],
                "delta": values[-1] - values[0],
                "min": min(values),
                "max": max(values),
                "mean": sum(values) / len(values),
            }
        )

    output_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class", "metric", "samples", "first", "last", "delta", "min", "max", "mean"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    class_counts = defaultdict(int)
    for row in summary_rows:
        class_counts[str(row["class"])] += 1

    lines = [
        "# vLLM TTFT/TPOT/KV Telemetry Sample",
        "",
        f"- Samples: {len(samples)}",
        f"- Metrics observed: {len(summary_rows)}",
        "",
        "| Class | Metric Count |",
        "|---|---:|",
    ]
    for name in ["ttft", "tpot", "kv_cache", "scheduler", "request_latency", "other"]:
        lines.append(f"| {name} | {class_counts[name]} |")
    lines.extend(
        [
            "",
            "## Top Metrics",
            "",
            "| Class | Metric | Last | Delta | Mean |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in summary_rows[:40]:
        lines.append(
            f"| {row['class']} | `{row['metric']}` | {float(row['last']):.6g} | "
            f"{float(row['delta']):.6g} | {float(row['mean']):.6g} |"
        )
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--interval-s", type=float, default=2.0)
    parser.add_argument("--timeout-s", type=float, default=1.5)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-summary-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, default=None)
    args = parser.parse_args()

    start = time.time()
    samples: list[dict[str, float]] = []
    all_keys: set[str] = set()
    while time.time() - start < args.duration_s:
        if args.stop_file and args.stop_file.exists():
            break
        timestamp = time.time()
        try:
            sample = scrape(args.url, args.timeout_s)
            sample["_timestamp"] = timestamp
            sample["_elapsed_s"] = timestamp - start
            samples.append(sample)
            all_keys.update(sample)
        except Exception as exc:
            samples.append({"_timestamp": timestamp, "_elapsed_s": timestamp - start, "_scrape_error": 1.0})
            all_keys.update(samples[-1])
            print(f"scrape_error: {exc}")
        time.sleep(args.interval_s)

    keys = ["_timestamp", "_elapsed_s"] + sorted(k for k in all_keys if not k.startswith("_"))
    if "_scrape_error" in all_keys:
        keys.append("_scrape_error")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for sample in samples:
            writer.writerow(sample)
    write_summary(samples, args.output_md, args.output_summary_csv)
    print(args.output_csv)
    print(args.output_summary_csv)
    print(args.output_md)


if __name__ == "__main__":
    main()
