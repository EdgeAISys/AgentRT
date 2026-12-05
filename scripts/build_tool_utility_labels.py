#!/usr/bin/env python3
"""Build paired labels for a learned tool-utility gate.

The output keeps the lightweight prompt features exported by
`export_pte_samples.py` and adds a binary label indicating whether the tool
trajectory improved score enough to justify its PTE overhead.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


FEATURE_COLUMNS = [
    "char_len",
    "digit_count",
    "operator_count",
    "latex_marker_count",
    "keyword_hit_count",
    "high_utility_hit_count",
    "gate_score",
]


def load_rows(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            rows[int(row["idx"])] = row
        return rows


def as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key)
    if value in {None, ""}:
        return default
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-tool-csv", type=Path, required=True)
    parser.add_argument("--tool-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument(
        "--pte-penalty",
        type=float,
        default=0.0,
        help="Penalty applied to positive tool PTE overhead in utility score.",
    )
    parser.add_argument(
        "--utility-threshold",
        type=float,
        default=0.0,
        help="Label positive when utility_score is greater than this threshold.",
    )
    args = parser.parse_args()

    no_tool = load_rows(args.no_tool_csv)
    tool = load_rows(args.tool_csv)
    common = sorted(set(no_tool) & set(tool))
    if not common:
        raise SystemExit("No paired sample ids found.")

    fieldnames = [
        "idx",
        *FEATURE_COLUMNS,
        "no_tool_score",
        "tool_score",
        "no_tool_pte",
        "tool_pte",
        "delta_score",
        "delta_pte",
        "utility_score",
        "tool_utility_label",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    positives = 0
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in common:
            base = no_tool[idx]
            tool_row = tool[idx]
            no_tool_score = as_float(base, "score")
            tool_score = as_float(tool_row, "score")
            no_tool_pte = as_float(base, "pte")
            tool_pte = as_float(tool_row, "pte")
            delta_score = tool_score - no_tool_score
            delta_pte = tool_pte - no_tool_pte
            utility_score = delta_score - args.pte_penalty * max(delta_pte, 0.0)
            label = int(utility_score > args.utility_threshold)
            positives += label

            source = tool_row if any(tool_row.get(col) not in {None, ""} for col in FEATURE_COLUMNS) else base
            writer.writerow(
                {
                    "idx": idx,
                    **{col: source.get(col, "") for col in FEATURE_COLUMNS},
                    "no_tool_score": f"{no_tool_score:.6f}",
                    "tool_score": f"{tool_score:.6f}",
                    "no_tool_pte": f"{no_tool_pte:.6f}",
                    "tool_pte": f"{tool_pte:.6f}",
                    "delta_score": f"{delta_score:.6f}",
                    "delta_pte": f"{delta_pte:.6f}",
                    "utility_score": f"{utility_score:.6f}",
                    "tool_utility_label": label,
                }
            )

    print(f"{args.output_csv} rows={len(common)} positives={positives}")


if __name__ == "__main__":
    main()
