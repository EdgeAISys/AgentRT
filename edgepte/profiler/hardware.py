"""Lightweight hardware sampling utilities for EdgePTE experiments."""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path


NVIDIA_SMI_FIELDS = [
    "timestamp",
    "name",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "power.draw",
]


def sample_nvidia_smi() -> dict[str, str]:
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(NVIDIA_SMI_FIELDS)}",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    first_line = completed.stdout.strip().splitlines()[0]
    values = [_normalize(part.strip()) for part in first_line.split(",")]
    return dict(zip(NVIDIA_SMI_FIELDS, values))


# Unified-memory parts (DGX Spark GB10) report memory.used/memory.total as
# "[N/A]" while power.draw is valid. Store missing values as empty strings so
# downstream float parsing treats them as absent rather than as a bad sample.
_MISSING = {"[N/A]", "N/A", "[Not Supported]", "[Unknown Error]"}


def _normalize(value: str) -> str:
    return "" if value in _MISSING else value


def run_sampler(output: Path, interval_s: float, duration_s: float | None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["wall_time_s"] + NVIDIA_SMI_FIELDS)
        writer.writeheader()
        while True:
            now = time.time()
            if duration_s is not None and now - start > duration_s:
                break
            try:
                row = sample_nvidia_smi()
            except Exception as exc:
                row = {field: "" for field in NVIDIA_SMI_FIELDS}
                row["name"] = f"sampling_error:{type(exc).__name__}:{exc}"
            row["wall_time_s"] = f"{now - start:.3f}"
            writer.writerow(row)
            f.flush()
            time.sleep(interval_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--duration-s", type=float, default=None)
    args = parser.parse_args()
    run_sampler(args.output, args.interval_s, args.duration_s)


if __name__ == "__main__":
    main()

