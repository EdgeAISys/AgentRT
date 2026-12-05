#!/usr/bin/env python3
"""Derive serving-goodput metrics from existing AgentRT result tables.

Joins each run's `*_combined.tsv` (accuracy, PTE, failures) with its
`*_hardware_energy_n*.csv` (duration, energy) and, when present, its
`*_latency_n*.csv` (mean/p95/p99), then reports systems-facing metrics:

  * solved            = accuracy * rows
  * gpu_s_per_solved  = duration_s / solved          (lower is better)
  * j_per_solved      = energy_j / solved            (lower is better)
  * solved_per_gpu_s  = solved / duration_s          (goodput)
  * solved_per_kj     = solved / (energy_j / 1000)   (energy goodput)

No GPU required: this is pure post-processing of committed result tables.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from pathlib import Path

RESULTS = Path("results/policy_variants")


def read_delim(path: Path, delim: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter=delim))


def to_float(value: str | None) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def discover_runs(results_dir: Path) -> list[tuple[str, Path, Path, Path | None]]:
    """Return (prefix, combined_tsv, energy_csv, latency_csv | None) per run."""
    runs: list[tuple[str, Path, Path, Path | None]] = []
    for energy in sorted(results_dir.glob("*_hardware_energy_n*.csv")):
        prefix = energy.name.split("_hardware_energy_n")[0]
        combined = sorted(results_dir.glob(f"{prefix}_*_combined.tsv"))
        if not combined:
            continue
        latency = sorted(results_dir.glob(f"{prefix}_latency_n*.csv"))
        runs.append((prefix, combined[0], energy, latency[0] if latency else None))
    return runs


def analyze_run(
    prefix: str, combined: Path, energy: Path, latency: Path | None
) -> list[dict[str, object]]:
    acc_rows = {r["variant"]: r for r in read_delim(combined, "\t")}
    energy_rows = {r["variant"]: r for r in read_delim(energy, ",")}
    latency_rows = {r["variant"]: r for r in read_delim(latency, ",")} if latency else {}

    out: list[dict[str, object]] = []
    for variant, acc in acc_rows.items():
        eng = energy_rows.get(variant)
        if eng is None:
            continue
        rows = to_float(acc.get("rows")) or 0.0
        accuracy = to_float(acc.get("accuracy"))
        duration = to_float(eng.get("duration_s"))
        joules = to_float(eng.get("energy_j"))
        if accuracy is None or duration is None or joules is None or rows <= 0:
            continue
        solved = accuracy * rows
        lat = latency_rows.get(variant, {})
        out.append(
            {
                "run": prefix,
                "variant": variant,
                "n": int(rows),
                "accuracy": accuracy,
                "solved": solved,
                "avg_pte": to_float(acc.get("avg_pte")),
                "duration_s": duration,
                "energy_j": joules,
                # Guard against a 0-accuracy variant (TableQA tool-forced etc.).
                "gpu_s_per_solved": duration / solved if solved > 0 else math.inf,
                "j_per_solved": joules / solved if solved > 0 else math.inf,
                "solved_per_gpu_s": solved / duration,
                "solved_per_kj": solved / (joules / 1000.0),
                "mean_latency_s": to_float(lat.get("mean_s")),
                "p95_latency_s": to_float(lat.get("p95_s")),
                "p99_latency_s": to_float(lat.get("p99_s")),
            }
        )
    return out


def fmt(value: object) -> str:
    if value is None:
        return "--"
    if isinstance(value, float):
        if math.isinf(value):
            return "inf"
        if value >= 1000:
            return f"{value:,.0f}"
        if value >= 10:
            return f"{value:.1f}"
        return f"{value:.3f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--out-csv", type=Path, default=RESULTS / "agentrt_goodput_summary.csv")
    parser.add_argument("--out-md", type=Path, default=RESULTS / "agentrt_goodput_summary.md")
    parser.add_argument("--filter", default="", help="substring filter on the run prefix")
    args = parser.parse_args()

    runs = discover_runs(args.results_dir)
    records: list[dict[str, object]] = []
    for prefix, combined, energy, latency in runs:
        if args.filter and args.filter not in prefix:
            continue
        records.extend(analyze_run(prefix, combined, energy, latency))

    if not records:
        print("no joinable runs found")
        return 1

    fields = list(records[0].keys())
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    cols = [
        "variant",
        "n",
        "accuracy",
        "avg_pte",
        "duration_s",
        "energy_j",
        "gpu_s_per_solved",
        "j_per_solved",
        "solved_per_kj",
        "mean_latency_s",
        "p95_latency_s",
    ]
    lines = [
        "# AgentRT Serving-Goodput Summary",
        "",
        "Derived from committed result tables; no GPU required.",
        "`gpu_s_per_solved` and `j_per_solved` are the cost of one *correct* answer:",
        "they fold accuracy and resource cost into a single systems-facing number.",
        "",
    ]
    for prefix in sorted({str(r["run"]) for r in records}):
        subset = [r for r in records if r["run"] == prefix]
        lines += [f"## `{prefix}`", "", "| " + " | ".join(cols) + " |",
                  "|" + "---|" * len(cols)]
        for rec in subset:
            lines.append("| " + " | ".join(fmt(rec[c]) for c in cols) + " |")
        lines.append("")

    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"runs joined: {len({r['run'] for r in records})}, rows: {len(records)}")
    print(f"wrote {args.out_csv}")
    print(f"wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
