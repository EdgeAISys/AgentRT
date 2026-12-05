#!/usr/bin/env python3
"""Build a natural API/registry QA workload for AgentRT sidecar testing.

The workload is intentionally not math-template-like. Each item presents
service catalog, incident, deployment, and feature-flag records as JSON-like
operational data. The typed adapter receives the same data as an auditable
runtime identity and executes a bounded query.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any


TOOL_EXTRA_INFO = {
    "tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}

SYSTEM_PROMPT = (
    "You are an SRE data-analysis assistant. Use python_tool for exact service "
    "catalog, incident, deployment, and feature-flag analysis when available. "
    "The final answer must be wrapped in \\boxed{}."
)

SERVICES = ["auth", "billing", "search", "checkout", "api", "worker", "scheduler"]
OWNERS = ["platform", "payments", "growth", "infra", "data", "security"]


def build_identity(seed: int) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    services = []
    incidents = []
    deployments = []
    flags = []
    for i, service in enumerate(SERVICES):
        owner = OWNERS[(i + seed) % len(OWNERS)]
        services.append(
            {
                "service": service,
                "owner": owner,
                "tier": ["frontend", "backend", "batch"][(i + seed) % 3],
                "error_budget_remaining": round(0.02 + ((i * 17 + seed) % 87) / 100, 2),
            }
        )
        for j in range(9):
            incidents.append(
                {
                    "id": f"INC-{seed % 1000:03d}-{i:02d}-{j:02d}",
                    "service": service,
                    "severity": ["sev1", "sev2", "sev3"][(i + j + seed) % 3],
                    "minutes": 5 + ((i * 19 + j * 7 + seed) % 240),
                }
            )
        for j in range(5):
            deployments.append(
                {
                    "service": service,
                    "version": f"v{1 + ((seed + i) % 5)}.{j}.{(seed + i * 3 + j) % 17}",
                    "timestamp": f"2026-05-{10 + j:02d}T{(i * 3 + j) % 24:02d}:00:00Z",
                    "status": "success" if (seed + i + j) % 5 else "rollback",
                }
            )
        for j in range(6):
            flags.append(
                {
                    "service": service,
                    "flag": f"{service}_flag_{j}",
                    "enabled": bool(rng.randint(0, 1)),
                    "rollout_pct": (seed + i * 13 + j * 7) % 101,
                }
            )
    return {"services": services, "incidents": incidents, "deployments": deployments, "flags": flags}


def render_identity(identity: dict[str, Any]) -> str:
    return json.dumps(identity, indent=2, sort_keys=True)


def item(problem: str, answer: str, idx: int, category: str, identity: dict[str, Any], query: dict[str, Any]) -> dict[str, Any]:
    extra_info = copy.deepcopy(TOOL_EXTRA_INFO)
    extra_info["api_adapter"] = {
        "identity": identity,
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
        "data_source": "naturalistic_api_registry",
        "synthetic_id": idx,
        "category": category,
    }


def build_case(idx: int, seed: int) -> dict[str, Any]:
    identity = build_identity(seed)
    service = SERVICES[(idx + seed) % len(SERVICES)]
    op_case = idx % 5
    if op_case == 0:
        query = {"operation": "service_owner", "service": service}
        answer = next(row["owner"] for row in identity["services"] if row["service"] == service)
        question = f"Which team owns service {service}?"
        category = "service_owner"
    elif op_case == 1:
        severity = ["sev1", "sev2", "sev3"][(idx + seed) % 3]
        query = {"operation": "incident_count", "service": service, "severity": severity}
        answer = sum(
            1
            for row in identity["incidents"]
            if row["service"] == service and row["severity"] == severity
        )
        question = f"How many {severity} incidents belong to service {service}?"
        category = "incident_count"
    elif op_case == 2:
        query = {"operation": "latest_deploy", "service": service}
        selected = [row for row in identity["deployments"] if row["service"] == service]
        answer = sorted(selected, key=lambda row: row["timestamp"])[-1]["version"]
        question = f"What is the latest deployment version for service {service}?"
        category = "latest_deploy"
    elif op_case == 3:
        query = {"operation": "enabled_flags", "service": service}
        answer = sum(1 for row in identity["flags"] if row["service"] == service and row["enabled"])
        question = f"How many enabled feature flags does service {service} have?"
        category = "enabled_flags"
    else:
        query = {"operation": "min_error_budget"}
        answer = sorted(identity["services"], key=lambda row: (float(row["error_budget_remaining"]), row["service"]))[0][
            "service"
        ]
        question = "Which service has the smallest error_budget_remaining?"
        category = "min_error_budget"

    problem = (
        "The operational registry below is a JSON snapshot from one environment. "
        "Use exact parsing if tools are available.\n\n"
        f"{question}\n\n"
        "```json\n"
        + render_identity(identity)
        + "\n```"
    )
    return item(problem, str(answer), idx, category, identity, query)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260520)
    args = parser.parse_args()

    rows = [build_case(idx, args.seed + idx * 29) for idx in range(args.total_n)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.output} rows={len(rows)}")


if __name__ == "__main__":
    main()
