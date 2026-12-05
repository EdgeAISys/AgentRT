#!/usr/bin/env python3
"""Summarize per-sample latency distributions from AgentRT sample CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1 - weight) + ordered[hi] * weight


def summarize_samples(path: Path) -> dict[str, str]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    latencies = []
    llm_latencies = []
    tool_latencies = []
    for row in rows:
        llm = float(row.get("llm_latency_s") or 0.0)
        tool = float(row.get("tool_latency_s") or 0.0)
        llm_latencies.append(llm)
        tool_latencies.append(tool)
        latencies.append(llm + tool)
    return {
        "sample_csv": str(path),
        "variant": rows[0].get("policy_variant", path.stem) if rows else path.stem,
        "rows": str(len(rows)),
        "mean_s": f"{(sum(latencies) / len(latencies)) if latencies else 0.0:.6f}",
        "p50_s": f"{percentile(latencies, 50):.6f}",
        "p90_s": f"{percentile(latencies, 90):.6f}",
        "p95_s": f"{percentile(latencies, 95):.6f}",
        "p99_s": f"{percentile(latencies, 99):.6f}",
        "llm_total_s": f"{sum(llm_latencies):.6f}",
        "tool_total_s": f"{sum(tool_latencies):.6f}",
    }


def sample_paths_from_combined(combined_tsv: Path) -> list[Path]:
    rows = list(csv.DictReader(combined_tsv.open(encoding="utf-8"), delimiter="\t"))
    paths: list[Path] = []
    for row in rows:
        result_dir = Path(row["result_dir"])
        variant = row["variant"]
        matches = sorted(result_dir.glob(f"samples_{variant}_n*.csv"))
        paths.extend(matches)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-tsv", type=Path, action="append", default=[])
    parser.add_argument("--samples", type=Path, nargs="*", default=[])
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    paths = list(args.samples)
    for combined in args.combined_tsv:
        paths.extend(sample_paths_from_combined(combined))
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("No sample CSVs found.")

    summaries = [summarize_samples(path) for path in paths]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(summaries[0])
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    if args.output_md:
        headers = ["variant", "rows", "mean_s", "p50_s", "p95_s", "p99_s", "llm_total_s", "tool_total_s"]
        lines = [
            "# AgentRT Latency Summary",
            "",
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
        ]
        for row in summaries:
            lines.append("| " + " | ".join(row[h] for h in headers) + " |")
        args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(args.output_csv)


if __name__ == "__main__":
    main()
