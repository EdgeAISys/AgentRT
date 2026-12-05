#!/usr/bin/env python3
"""Microbenchmark CPU-side AgentRT runtime hooks."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edgepte.policies.tool_gate import decide_tool_gate
from edgepte.policies.tool_synthesizer import synthesize_python_tool_code
from edgepte.runtime.budget import BudgetConfig, BudgetWatchdog
from edgepte.runtime.linter import lint_python_tool_code
from edgepte.runtime.output_guard import truncate_tool_output


PROBLEM = (
    "Compute the exact remainder of (987654321987654321)^(12345) when "
    "divided by 1000000007. Return only the integer."
)
PY_CODE = """
total = 0
for i in range(1000):
    total += (i * i + 3 * i + 7) % 97
total
""".strip()
LONG_STDOUT = "\n".join(f"row-{i}: " + ("x" * 80) for i in range(2000))


def bench(name: str, fn, iterations: int) -> dict[str, str]:
    values_ms = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        fn()
        end = time.perf_counter_ns()
        values_ms.append((end - start) / 1_000_000.0)
    values_ms.sort()
    p95 = values_ms[int(0.95 * (len(values_ms) - 1))]
    p99 = values_ms[int(0.99 * (len(values_ms) - 1))]
    return {
        "component": name,
        "iterations": str(iterations),
        "mean_ms": f"{statistics.mean(values_ms):.6f}",
        "median_ms": f"{statistics.median(values_ms):.6f}",
        "p95_ms": f"{p95:.6f}",
        "p99_ms": f"{p99:.6f}",
        "max_ms": f"{max(values_ms):.6f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/policy_variants/agentrt_overhead_microbench.csv"),
    )
    args = parser.parse_args()

    budget = BudgetWatchdog(
        BudgetConfig(enabled=True, max_tool_turns=1, max_tool_calls=1, fallback_policy="soft_fallback")
    )

    benches = [
        bench("admission_gate", lambda: decide_tool_gate(PROBLEM), args.iterations),
        bench("semantic_fast_path_parser", lambda: synthesize_python_tool_code(PROBLEM), args.iterations),
        bench("ast_linter_repair", lambda: lint_python_tool_code(PY_CODE, mode="repair"), args.iterations),
        bench(
            "output_context_isolator",
            lambda: truncate_tool_output(LONG_STDOUT, max_chars=1024, max_lines=30),
            args.iterations,
        ),
        bench("budget_watchdog_check", lambda: budget.observe_tools(0, 0, 0.0), args.iterations),
    ]

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(benches[0]))
        writer.writeheader()
        writer.writerows(benches)
    print(args.output_csv)


if __name__ == "__main__":
    main()
