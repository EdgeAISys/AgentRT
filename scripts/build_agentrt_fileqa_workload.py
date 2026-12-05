#!/usr/bin/env python3
"""Build a natural log/JSON/CSV/config analysis workload for AgentRT.

This workload deliberately disables semantic fast paths. It asks the model to
parse moderately long structured artifacts with Python, so it exercises the
generic runtime defenses: admission, AST lint/repair, output guarding, and soft
fallback on naturally tool-positive tasks that are not table-adapter queries.
"""

from __future__ import annotations

import argparse
import copy
import csv
import contextlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TOOL_EXTRA_INFO = {
    "tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}

SYSTEM_PROMPT = (
    "You are a systems data-analysis assistant. Use python_tool for exact log, "
    "JSON, CSV, config, or code-output analysis when available. The final answer "
    "must be wrapped in \\boxed{}."
)


def item(problem: str, answer: str, idx: int, category: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "reward_model": {"ground_truth": str(answer)},
        "extra_info": copy.deepcopy(TOOL_EXTRA_INFO),
        "data_source": "naturalistic_file_log_analysis",
        "synthetic_id": idx,
        "category": category,
    }


def make_log_case(idx: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    services = ["api", "scheduler", "worker", "billing", "search"]
    levels = ["INFO", "WARN", "ERROR", "DEBUG"]
    lines = []
    for i in range(90):
        svc = services[(i + seed) % len(services)]
        level = levels[(i * 7 + seed) % len(levels)]
        latency = 20 + ((i * 19 + seed) % 850)
        status = [200, 200, 200, 429, 500, 503][(i + seed) % 6]
        if rng.random() < 0.08:
            level = "ERROR"
            status = 500
        lines.append(
            f"2026-05-19T{(i // 4) % 24:02d}:{(i * 7) % 60:02d}:00Z "
            f"service={svc} level={level} status={status} latency_ms={latency} request_id=r{seed % 1000:03d}-{i:03d}"
        )
    target = services[(idx + seed) % len(services)]
    ans = sum(1 for line in lines if f"service={target}" in line and "level=ERROR" in line)
    problem = (
        "The following application log excerpt is from one deployment window. "
        f"Use python_tool to count exactly how many ERROR lines belong to service {target}.\n\n"
        "```log\n" + "\n".join(lines) + "\n```"
    )
    return item(problem, ans, idx, "log_error_count")


def make_json_case(idx: int, seed: int) -> dict[str, Any]:
    regions = ["us-east", "us-west", "eu", "apac"]
    products = ["compute", "storage", "network", "db"]
    records = []
    for i in range(64):
        region = regions[(i * 3 + seed) % len(regions)]
        product = products[(i + seed) % len(products)]
        units = 1 + ((i * 13 + seed) % 37)
        unit_cost = 3 + ((i * 17 + seed) % 113)
        refunded = (i + seed) % 9 == 0
        records.append(
            {
                "invoice": f"INV-{seed % 1000:03d}-{i:03d}",
                "region": region,
                "product": product,
                "units": units,
                "unit_cost": unit_cost,
                "refunded": refunded,
            }
        )
    region = regions[(idx + seed) % len(regions)]
    ans = sum(r["units"] * r["unit_cost"] for r in records if r["region"] == region and not r["refunded"])
    problem = (
        "The JSON below contains invoice line items. Use python_tool to parse it exactly. "
        f"What is the total non-refunded cost for region {region}?\n\n"
        "```json\n" + json.dumps(records, indent=2) + "\n```"
    )
    return item(problem, ans, idx, "json_filtered_sum")


def make_csv_case(idx: int, seed: int) -> dict[str, Any]:
    teams = ["alpha", "beta", "gamma", "delta"]
    rows = []
    for i in range(70):
        rows.append(
            {
                "team": teams[(i + seed) % len(teams)],
                "tests": 20 + ((i * 11 + seed) % 80),
                "failures": (i * 5 + seed) % 9,
                "duration_s": 30 + ((i * 23 + seed) % 400),
            }
        )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    totals: dict[str, int] = defaultdict(int)
    for row in rows:
        totals[row["team"]] += int(row["failures"])
    ans = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    problem = (
        "The CSV below records CI test shards. Use python_tool to group by team. "
        "Which team has the largest total number of failures?\n\n"
        "```csv\n" + buf.getvalue().strip() + "\n```"
    )
    return item(problem, ans, idx, "csv_group_top")


def make_config_case(idx: int, seed: int) -> dict[str, Any]:
    services = ["api", "worker", "billing", "search", "scheduler", "auth"]
    lines = []
    target = services[(idx + seed) % len(services)]
    expected = ""
    for i, svc in enumerate(services):
        replicas = 1 + ((seed + i * 3) % 7)
        timeout = 500 + ((seed + i * 97) % 3500)
        cache = "true" if (seed + i) % 2 == 0 else "false"
        lines.append(f"[service.{svc}]")
        lines.append(f"replicas = {replicas}")
        lines.append(f"timeout_ms = {timeout}")
        lines.append(f"cache_enabled = {cache}")
        lines.append("")
        if svc == target:
            expected = str(timeout)
    problem = (
        "The configuration below is TOML-like text. Use python_tool or exact parsing. "
        f"What is timeout_ms for service {target}?\n\n"
        "```toml\n" + "\n".join(lines).strip() + "\n```"
    )
    return item(problem, expected, idx, "config_lookup")


def make_code_case(idx: int, seed: int) -> dict[str, Any]:
    a = 3 + (seed % 17)
    b = 5 + (seed % 23)
    n = 25 + (idx % 15)
    code = f"""
def transform(x):
    total = 0
    for i in range({n}):
        if i % 3 == 0:
            total += (x + i) * {a}
        elif i % 3 == 1:
            total -= (x - i) * {b}
        else:
            total += (x * i) % ({a + b})
    return total

print(transform({a + b}))
    """.strip()
    ns: dict[str, Any] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code, ns)
    ans = ns["transform"](a + b)
    problem = (
        "The Python snippet below is deterministic. Use python_tool to run or simulate it exactly. "
        "What integer does it print?\n\n"
        "```python\n" + code + "\n```"
    )
    return item(problem, ans, idx, "code_output")


BUILDERS = [make_log_case, make_json_case, make_csv_case, make_config_case, make_code_case]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260519)
    args = parser.parse_args()

    rows = []
    for idx in range(args.total_n):
        builder = BUILDERS[idx % len(BUILDERS)]
        rows.append(builder(idx, args.seed + idx * 31))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = Counter(row["category"] for row in rows)
    print(f"{args.output} rows={len(rows)} categories={dict(counts)}")


if __name__ == "__main__":
    main()
