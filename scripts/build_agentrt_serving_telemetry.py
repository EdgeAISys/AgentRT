#!/usr/bin/env python3
"""Build serving telemetry summaries from existing AgentRT result tables.

The current OpenAI-compatible vLLM client traces do not expose true TTFT/TPOT
or KV-block counters. This script therefore reports the captured serving
signals (PTE, mean/p95/p99 latency, energy, tool calls) and computes correlation
between PTE and observed latency/energy across completed serving runs. It also
emits an explicit telemetry-gap row so the paper does not overclaim unavailable
signals.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except ValueError:
        return default


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return float("nan")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return float("nan")
    return num / (denx * deny)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/policy_variants"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/policy_variants/agentrt_serving_telemetry_summary.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("results/policy_variants/agentrt_serving_telemetry_summary.md"))
    args = parser.parse_args()

    specs = [
        ("5090", "7B", 1, "agentrt-serving-final-qwen25-7b-c1"),
        ("5090", "7B", 4, "agentrt-serving-final-qwen25-7b-c4"),
        ("5090", "7B", 8, "agentrt-serving-final-qwen25-7b-c8"),
        ("3080Ti", "1.5B", 1, "agentrt-3080ti-serving-qwen25-1p5b-v3-c1"),
        ("3080Ti", "1.5B", 4, "agentrt-3080ti-serving-qwen25-1p5b-v3-c4"),
    ]
    rows: list[dict[str, Any]] = []
    for device, model, concurrency, prefix in specs:
        combined = args.results_dir / f"{prefix}_agentrt_serving_mixed_n60_r0p30_s20260519_n60_combined.tsv"
        latency = args.results_dir / f"{prefix}_latency_n60.csv"
        energy = args.results_dir / f"{prefix}_hardware_energy_n60.csv"
        if not combined.exists() or not latency.exists():
            continue
        combined_rows = {row["variant"]: row for row in read_tsv(combined)}
        latency_rows = {row["variant"]: row for row in read_csv(latency)}
        energy_rows = {row.get("variant", ""): row for row in read_csv(energy)} if energy.exists() else {}
        for variant, crow in combined_rows.items():
            lrow = latency_rows.get(variant, {})
            erow = energy_rows.get(variant, {})
            rows.append(
                {
                    "device": device,
                    "model": model,
                    "concurrency": concurrency,
                    "variant": variant,
                    "accuracy": as_float(crow, "accuracy"),
                    "avg_pte": as_float(crow, "avg_pte"),
                    "tool_calls_per_sample": as_float(crow, "tool_calls_per_sample"),
                    "empty_stdout": as_float(crow, "empty_stdout"),
                    "no_print_code": as_float(crow, "no_print_code"),
                    "mean_s": as_float(lrow, "mean_s"),
                    "p50_s": as_float(lrow, "p50_s"),
                    "p95_s": as_float(lrow, "p95_s"),
                    "p99_s": as_float(lrow, "p99_s"),
                    "llm_total_s": as_float(lrow, "llm_total_s"),
                    "tool_total_s": as_float(lrow, "tool_total_s"),
                    "energy_j": as_float(erow, "energy_j") or as_float(erow, "energy_J"),
                    "ttft_s": "",
                    "tpot_s": "",
                    "kv_blocks_used": "",
                    "telemetry_note": "TTFT/TPOT/KV blocks not emitted by the current OpenAI-compatible client traces",
                }
            )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    xs = [float(row["avg_pte"]) for row in rows]
    mean_corr = pearson(xs, [float(row["mean_s"]) for row in rows])
    p95_corr = pearson(xs, [float(row["p95_s"]) for row in rows])
    energy_rows = [row for row in rows if float(row["energy_j"]) > 0]
    energy_corr = pearson(
        [float(row["avg_pte"]) for row in energy_rows],
        [float(row["energy_j"]) for row in energy_rows],
    )
    args.output_md.write_text(
        "\n".join(
            [
                "# AgentRT Serving Telemetry Summary",
                "",
                "Captured telemetry covers PTE, mean/p50/p95/p99 latency, LLM/tool latency totals, energy, and failure counters. True TTFT, TPOT, and KV-block counters are not present in the current vLLM client traces; the paper should describe this as a remaining instrumentation gap rather than report synthetic values.",
                "",
                f"- Rows: {len(rows)}",
                f"- Pearson(avg PTE, mean latency): {mean_corr:.3f}",
                f"- Pearson(avg PTE, p95 latency): {p95_corr:.3f}",
                f"- Pearson(avg PTE, energy): {energy_corr:.3f}",
                "",
                "| Device | C | Variant | Acc. | Avg PTE | Mean s | p95 s | Energy J |",
                "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
                *[
                    f"| {r['device']} | {r['concurrency']} | {r['variant']} | {r['accuracy']:.3f} | {r['avg_pte']:.3f} | {r['mean_s']:.3f} | {r['p95_s']:.3f} | {r['energy_j']:.0f} |"
                    for r in rows
                ],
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
