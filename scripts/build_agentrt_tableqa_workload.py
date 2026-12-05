#!/usr/bin/env python3
"""Build a naturalistic table-QA workload for AgentRT tool-runtime testing.

The workload is intentionally self-contained so it can run without network
access. Unlike the exact-computation mixed workload, these prompts do not match
AgentRT's deterministic math fast-path templates. They exercise model-written
Python code, AST lint/repair, output guarding, and budget fallback.
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


TOOL_EXTRA_INFO = {
    "tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}

SYSTEM_PROMPT = (
    "You are a data analysis assistant. Use python_tool for table parsing, "
    "filtering, grouping, joins, and exact arithmetic when available. The final "
    "answer must be wrapped in \\boxed{}."
)

REGIONS = ["North", "South", "East", "West"]
PRODUCTS = ["Laptop", "Tablet", "Phone", "Monitor", "Router", "Camera"]
CHANNELS = ["online", "retail", "partner"]


def csv_text(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().strip()


def base_sales_rows(seed: int, n: int = 48) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        product = PRODUCTS[(i + seed) % len(PRODUCTS)]
        region = REGIONS[(i * 3 + seed) % len(REGIONS)]
        channel = CHANNELS[(i + seed // 3) % len(CHANNELS)]
        units = 3 + ((i * 17 + seed) % 42)
        unit_price = 49 + ((i * 29 + seed) % 650)
        discount = [0, 5, 10, 15, 20][(i + seed) % 5]
        returned = "yes" if (i + seed) % 11 == 0 else "no"
        rows.append(
            {
                "order_id": f"O{seed % 1000:03d}-{i:03d}",
                "region": region,
                "product": product,
                "channel": channel,
                "units": units,
                "unit_price": unit_price,
                "discount_pct": discount,
                "returned": returned,
            }
        )
    return rows


def revenue(row: dict[str, Any]) -> int:
    return int(row["units"]) * int(row["unit_price"]) * (100 - int(row["discount_pct"])) // 100


def item(
    problem: str,
    answer: str,
    idx: int,
    category: str,
    *,
    rows: list[dict[str, Any]],
    query: dict[str, Any],
) -> dict[str, Any]:
    table_identity = {"rows": rows, "category": category}
    extra_info = copy.deepcopy(TOOL_EXTRA_INFO)
    extra_info["table_adapter"] = {
        "identity": table_identity,
        "query": query,
        "expected_answer": str(answer),
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "reward_model": {"ground_truth": str(answer)},
        "extra_info": extra_info,
        "data_source": "naturalistic_tableqa",
        "synthetic_id": idx,
        "category": category,
    }


def make_sales_case(idx: int, seed: int) -> dict[str, Any]:
    rows = base_sales_rows(seed)
    table = csv_text(rows)
    case = idx % 6
    if case == 0:
        region = REGIONS[(idx + seed) % len(REGIONS)]
        ans = sum(revenue(r) for r in rows if r["region"] == region and r["returned"] == "no")
        problem = (
            "The CSV below contains sales orders. Use python_tool to parse it exactly. "
            f"What is the total net revenue for non-returned orders in region {region}?\n\n"
            f"```csv\n{table}\n```"
        )
        query = {
            "operation": "sum",
            "metric": "revenue",
            "filters": [
                {"field": "region", "op": "==", "value": region},
                {"field": "returned", "op": "==", "value": "no"},
            ],
        }
        return item(problem, ans, idx, "filtered_sum", rows=rows, query=query)

    if case == 1:
        product = PRODUCTS[(idx * 2 + seed) % len(PRODUCTS)]
        selected = [r for r in rows if r["product"] == product and r["returned"] == "no"]
        ans = round(sum(revenue(r) for r in selected) / max(sum(int(r["units"]) for r in selected), 1), 2)
        problem = (
            "The CSV below contains sales orders. Use python_tool to compute the exact "
            f"weighted average net revenue per unit for non-returned {product} orders. "
            "Round to two decimal places.\n\n"
            f"```csv\n{table}\n```"
        )
        query = {
            "operation": "weighted_average",
            "numerator": "revenue",
            "denominator": "units",
            "round": 2,
            "filters": [
                {"field": "product", "op": "==", "value": product},
                {"field": "returned", "op": "==", "value": "no"},
            ],
        }
        return item(problem, f"{ans:.2f}", idx, "weighted_average", rows=rows, query=query)

    if case == 2:
        totals: dict[str, int] = defaultdict(int)
        for r in rows:
            if r["returned"] == "no":
                totals[r["product"]] += revenue(r)
        best = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        problem = (
            "The CSV below contains sales orders. Use python_tool to group by product. "
            "Which product has the largest total net revenue after excluding returned orders?\n\n"
            f"```csv\n{table}\n```"
        )
        query = {
            "operation": "group_top",
            "group_by": "product",
            "metric": "revenue",
            "filters": [{"field": "returned", "op": "==", "value": "no"}],
        }
        return item(problem, best, idx, "groupby_top1", rows=rows, query=query)

    if case == 3:
        channel = CHANNELS[(idx + seed) % len(CHANNELS)]
        ans = sum(int(r["units"]) for r in rows if r["channel"] == channel and int(r["discount_pct"]) >= 10)
        problem = (
            "The CSV below contains sales orders. Use python_tool to filter rows. "
            f"How many units were sold through the {channel} channel with discount_pct >= 10?\n\n"
            f"```csv\n{table}\n```"
        )
        query = {
            "operation": "sum",
            "metric": "units",
            "filters": [
                {"field": "channel", "op": "==", "value": channel},
                {"field": "discount_pct", "op": ">=", "value": 10},
            ],
        }
        return item(problem, ans, idx, "conditional_units", rows=rows, query=query)

    if case == 4:
        totals: dict[str, int] = defaultdict(int)
        for r in rows:
            if r["returned"] == "no":
                totals[r["region"]] += revenue(r)
        spread = max(totals.values()) - min(totals.values())
        problem = (
            "The CSV below contains sales orders. Use python_tool to compute regional "
            "net revenue after excluding returned orders. What is the difference between "
            "the highest and lowest regional totals?\n\n"
            f"```csv\n{table}\n```"
        )
        query = {
            "operation": "group_spread",
            "group_by": "region",
            "metric": "revenue",
            "filters": [{"field": "returned", "op": "==", "value": "no"}],
        }
        return item(problem, spread, idx, "group_spread", rows=rows, query=query)

    sorted_rows = sorted(rows, key=lambda r: (-revenue(r), r["order_id"]))
    ans = sorted_rows[2]["order_id"]
    problem = (
        "The CSV below contains sales orders. Use python_tool to compute net revenue "
        "for each row. What is the order_id of the third-highest net revenue order?\n\n"
        f"```csv\n{table}\n```"
    )
    query = {
        "operation": "topk_lookup",
        "metric": "revenue",
        "lookup": "order_id",
        "k": 3,
    }
    return item(problem, ans, idx, "topk_lookup", rows=rows, query=query)


def make_inventory_case(idx: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed + 991)
    rows = []
    for i in range(42):
        sku = f"SKU-{seed % 100:02d}-{i:03d}"
        warehouse = ["A", "B", "C", "D"][(i + seed) % 4]
        on_hand = 10 + ((i * 23 + seed) % 220)
        reserved = (i * 7 + seed) % max(on_hand, 1)
        reorder_point = 20 + ((i * 11 + seed) % 80)
        unit_cost = 3 + rng.randint(0, 97)
        rows.append(
            {
                "sku": sku,
                "warehouse": warehouse,
                "on_hand": on_hand,
                "reserved": reserved,
                "reorder_point": reorder_point,
                "unit_cost": unit_cost,
            }
        )
    table = csv_text(rows)
    warehouse = ["A", "B", "C", "D"][(idx + seed) % 4]
    risk = [
        r
        for r in rows
        if r["warehouse"] == warehouse and int(r["on_hand"]) - int(r["reserved"]) < int(r["reorder_point"])
    ]
    ans = sum((int(r["reorder_point"]) - (int(r["on_hand"]) - int(r["reserved"]))) * int(r["unit_cost"]) for r in risk)
    problem = (
        "The CSV below contains inventory snapshots. Use python_tool to parse it. "
        f"For warehouse {warehouse}, compute the total restock cost needed to bring each "
        "SKU with available stock below reorder_point up to reorder_point. Available "
        "stock is on_hand - reserved.\n\n"
        f"```csv\n{table}\n```"
    )
    query = {
        "operation": "restock_cost",
        "warehouse": warehouse,
    }
    return item(problem, ans, idx, "inventory_restock_cost", rows=rows, query=query)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260519)
    args = parser.parse_args()

    rows = []
    for idx in range(args.total_n):
        seed = args.seed + idx * 17
        if idx % 5 == 4:
            rows.append(make_inventory_case(idx, seed))
        else:
            rows.append(make_sales_case(idx, seed))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.output} rows={len(rows)}")


if __name__ == "__main__":
    main()
