"""Typed API/registry sidecar for AgentRT natural-tool workloads.

This adapter models a common production agent pattern: the prompt contains
service metadata, incidents, flags, or deployment records, but the runtime also
has a typed API view of the same source. Free-form Python exposure is a poor
contract for this workload; a runtime-owned sidecar can execute bounded queries
with auditable semantics and stable output size.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class ApiAdapterResult:
    ok: bool
    stdout: str
    operation: str
    latency_s: float
    rows_scanned: int = 0
    error: str = ""

    def to_metrics(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "operation": self.operation,
            "latency_s": self.latency_s,
            "rows_scanned": self.rows_scanned,
            "error": self.error,
        }


def _boxed(value: Any) -> str:
    return f"\\boxed{{{value}}}"


def _records(identity: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = identity.get(key) or []
    if not isinstance(value, list):
        raise ValueError(f"identity.{key} must be a list")
    return value


def execute_api_query(identity: dict[str, Any], query: dict[str, Any]) -> ApiAdapterResult:
    """Execute a bounded typed API query.

    Supported operations intentionally cover different API-shaped patterns:
    owner lookup, incident aggregation, deployment filtering, flag counting, and
    quota minimum. Unknown operations fail closed.
    """

    start = time.perf_counter()
    op = str(query.get("operation") or "")
    rows_scanned = 0
    try:
        if op == "service_owner":
            service = str(query["service"])
            services = _records(identity, "services")
            rows_scanned = len(services)
            match = next((row for row in services if row.get("service") == service), None)
            if not match:
                raise ValueError("service not found")
            value = match["owner"]
        elif op == "incident_count":
            service = str(query["service"])
            severity = str(query.get("severity", "sev1"))
            incidents = _records(identity, "incidents")
            rows_scanned = len(incidents)
            value = sum(
                1
                for row in incidents
                if row.get("service") == service and row.get("severity") == severity
            )
        elif op == "latest_deploy":
            service = str(query["service"])
            deployments = _records(identity, "deployments")
            rows_scanned = len(deployments)
            selected = [row for row in deployments if row.get("service") == service]
            if not selected:
                raise ValueError("deployment not found")
            value = sorted(selected, key=lambda row: str(row["timestamp"]))[-1]["version"]
        elif op == "enabled_flags":
            service = str(query["service"])
            flags = _records(identity, "flags")
            rows_scanned = len(flags)
            value = sum(1 for row in flags if row.get("service") == service and row.get("enabled"))
        elif op == "min_error_budget":
            services = _records(identity, "services")
            rows_scanned = len(services)
            if not services:
                raise ValueError("empty service catalog")
            value = sorted(services, key=lambda row: (float(row["error_budget_remaining"]), row["service"]))[0][
                "service"
            ]
        else:
            raise ValueError(f"unsupported operation: {op}")
        return ApiAdapterResult(
            ok=True,
            stdout=_boxed(value),
            operation=op,
            latency_s=time.perf_counter() - start,
            rows_scanned=rows_scanned,
        )
    except Exception as exc:
        return ApiAdapterResult(
            ok=False,
            stdout="",
            operation=op,
            latency_s=time.perf_counter() - start,
            rows_scanned=rows_scanned,
            error=str(exc),
        )
