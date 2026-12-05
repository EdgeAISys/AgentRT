#!/usr/bin/env python3
"""Run a minimal typed file/log sidecar smoke test.

This is not an end-to-end LLM evaluation. It validates the reviewer-facing
systems claim that the negative file/log/code result is a coverage problem for
typed sidecars, not evidence that runtime control is useless. The script runs
the typed sidecar over the same naturalistic file/log workload and compares its
bounded outputs to the dataset ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edgepte.runtime.file_log_adapter import execute_file_log_query


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def user_text(row: dict[str, Any]) -> str:
    for msg in row.get("messages", []):
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def ground_truth(row: dict[str, Any]) -> str:
    return str((row.get("reward_model") or {}).get("ground_truth", "")).strip()


def norm(value: str) -> str:
    value = value.strip()
    if value.startswith("\\boxed{") and value.endswith("}"):
        value = value[len("\\boxed{") : -1]
    return value.strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/agentrt_fileqa_n100_s20260519.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/policy_variants/agentrt-filelog-typed-adapter-smoke_n100.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("results/policy_variants/agentrt-filelog-typed-adapter-smoke_n100.md"))
    args = parser.parse_args()

    if not args.dataset.exists():
        from scripts.build_agentrt_fileqa_workload import main as build_main

        old_argv = sys.argv[:]
        try:
            sys.argv = [
                "build_agentrt_fileqa_workload.py",
                "--output",
                str(args.dataset),
                "--total-n",
                "100",
                "--seed",
                "20260519",
            ]
            build_main()
        finally:
            sys.argv = old_argv

    rows = load_rows(args.dataset)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    detail_rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    correct = 0
    by_category: dict[str, list[int]] = {}
    for idx, row in enumerate(rows, 1):
        category = str(row.get("category") or "")
        result = execute_file_log_query(category, user_text(row))
        expected = ground_truth(row)
        is_correct = int(result.ok and norm(result.stdout) == norm(expected))
        correct += is_correct
        by_category.setdefault(category, []).append(is_correct)
        latencies.append(result.latency_s)
        detail_rows.append(
            {
                "idx": idx,
                "category": category,
                "ok": result.ok,
                "correct": is_correct,
                "stdout": result.stdout,
                "expected": expected,
                "operation": result.operation,
                "latency_s": f"{result.latency_s:.6f}",
                "rows_scanned": result.rows_scanned,
                "error": result.error,
            }
        )

    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)

    acc = correct / len(rows) if rows else 0.0
    mean_latency = statistics.mean(latencies) if latencies else 0.0
    p95_latency = sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else 0.0
    category_lines = [
        f"| {cat} | {len(vals)} | {sum(vals) / len(vals):.3f} |"
        for cat, vals in sorted(by_category.items())
    ]
    args.output_md.write_text(
        "\n".join(
            [
                "# AgentRT Typed File/Log Adapter Smoke",
                "",
                "This smoke validates a minimal runtime-owned sidecar for the natural file/log/code workload. It is a bounded adapter unit test, not an end-to-end LLM result.",
                "",
                f"- Rows: {len(rows)}",
                f"- Accuracy: {acc:.3f}",
                f"- Mean adapter latency: {mean_latency * 1000:.3f} ms",
                f"- p95 adapter latency: {p95_latency * 1000:.3f} ms",
                "",
                "| Category | Rows | Accuracy |",
                "| --- | ---: | ---: |",
                *category_lines,
                "",
                f"Detail CSV: `{args.output_csv}`",
            ]
        ),
        encoding="utf-8",
    )
    print(args.output_md)
    print(args.output_csv)


if __name__ == "__main__":
    main()
