#!/usr/bin/env python3
"""Summarize EdgePTE hardware profile CSVs into per-run energy metrics."""

from __future__ import annotations

import argparse
import csv
import glob
import re
from pathlib import Path
from typing import Any


def as_float(value: Any) -> float | None:
    try:
        if value in {None, ""}:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_variant(path: Path) -> str:
    match = re.search(r"hardware_profile_.+?_(.+?)_n\d+_\d{8}_\d{6}\.csv$", path.name)
    if match:
        return match.group(1)
    return path.stem.replace("hardware_profile_", "")


def summarize_profile(path: Path) -> dict[str, Any]:
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if not rows:
        return {
            "profile_csv": str(path),
            "variant": parse_variant(path),
            "samples": 0,
            "duration_s": 0.0,
            "avg_power_w": 0.0,
            "peak_power_w": 0.0,
            "energy_j": 0.0,
            "avg_gpu_util_pct": 0.0,
            "avg_mem_used_mib": 0.0,
            "peak_mem_used_mib": 0.0,
        }

    times = [as_float(row.get("wall_time_s")) for row in rows]
    times = [value for value in times if value is not None]
    powers = [as_float(row.get("power.draw")) for row in rows]
    powers = [value for value in powers if value is not None]
    utils = [as_float(row.get("utilization.gpu")) for row in rows]
    utils = [value for value in utils if value is not None]
    mems = [as_float(row.get("memory.used")) for row in rows]
    mems = [value for value in mems if value is not None]

    duration_s = max(times) - min(times) if len(times) >= 2 else 0.0
    avg_power_w = sum(powers) / len(powers) if powers else 0.0
    avg_util = sum(utils) / len(utils) if utils else 0.0
    avg_mem = sum(mems) / len(mems) if mems else 0.0
    return {
        "profile_csv": str(path),
        "variant": parse_variant(path),
        "samples": len(rows),
        "duration_s": duration_s,
        "avg_power_w": avg_power_w,
        "peak_power_w": max(powers) if powers else 0.0,
        "energy_j": duration_s * avg_power_w,
        "avg_gpu_util_pct": avg_util,
        "avg_mem_used_mib": avg_mem,
        "peak_mem_used_mib": max(mems) if mems else 0.0,
    }


def write_rows(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "samples",
        "duration_s",
        "avg_power_w",
        "peak_power_w",
        "energy_j",
        "avg_gpu_util_pct",
        "avg_mem_used_mib",
        "peak_mem_used_mib",
        "profile_csv",
    ]
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{row[key]:.3f}" if isinstance(row.get(key), float) else row.get(key)
                    for key in fieldnames
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="*", type=Path)
    parser.add_argument("--glob", dest="glob_pattern", default=None)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    paths: list[Path] = []
    if args.glob_pattern:
        paths.extend(Path(path) for path in sorted(glob.glob(args.glob_pattern)))
    for profile in args.profiles:
        if profile.is_dir():
            paths.extend(sorted(profile.glob("hardware_profile_*.csv")))
        else:
            paths.append(profile)

    rows = [summarize_profile(path) for path in paths if path.exists()]
    write_rows(rows, args.output_csv)
    print(args.output_csv)


if __name__ == "__main__":
    main()
