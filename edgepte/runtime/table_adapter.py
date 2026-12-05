"""Typed table-query sidecar for AgentRT natural-tool workloads.

The adapter executes a small auditable query DSL over in-memory rows. It is not
intended to be a general SQL engine; it is the minimal typed runtime needed to
show that AgentRT can host non-math tool sidecars with bounded execution and
traceable semantics.
"""

from __future__ import annotations

import json
import operator
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}


@dataclass
class TableAdapterResult:
    ok: bool
    answer: str
    stdout: str
    error: str = ""
    latency_s: float = 0.0
    malformed_query: bool = False
    operation: str = ""
    rows_scanned: int = 0

    def to_metrics(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "operation": self.operation,
            "latency_s": self.latency_s,
            "malformed_query": self.malformed_query,
            "rows_scanned": self.rows_scanned,
            "error": self.error,
        }


def _coerce(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    try:
        if "." in text:
            return float(text)
        return int(text)
    except Exception:
        return text


def _fmt(value: Any, ndigits: int | None = None) -> str:
    if isinstance(value, float):
        if ndigits is not None:
            return f"{value:.{ndigits}f}"
        if value.is_integer():
            return str(int(value))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def _revenue(row: dict[str, Any]) -> int:
    return int(row["units"]) * int(row["unit_price"]) * (100 - int(row["discount_pct"])) // 100


def _available(row: dict[str, Any]) -> int:
    return int(row["on_hand"]) - int(row["reserved"])


def _metric(row: dict[str, Any], name: str) -> Any:
    if name == "revenue":
        return _revenue(row)
    if name == "available":
        return _available(row)
    if name == "restock_cost":
        shortage = max(int(row["reorder_point"]) - _available(row), 0)
        return shortage * int(row["unit_cost"])
    return _coerce(row[name])


def _match_filter(row: dict[str, Any], filt: dict[str, Any]) -> bool:
    field = filt["field"]
    op_name = filt.get("op", "==")
    expected = filt.get("value")
    if op_name not in OPS:
        raise ValueError(f"unsupported filter op: {op_name}")
    return bool(OPS[op_name](_coerce(row.get(field)), _coerce(expected)))


def _filtered(rows: list[dict[str, Any]], filters: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    filters = filters or []
    return [row for row in rows if all(_match_filter(row, f) for f in filters)]


def execute_table_query(identity: dict[str, Any], query: dict[str, Any]) -> TableAdapterResult:
    start = time.perf_counter()
    try:
        rows = identity.get("rows") or identity.get("table") or []
        if not isinstance(rows, list) or not rows:
            raise ValueError("identity.rows must be a non-empty list")
        if not isinstance(query, dict):
            raise ValueError("query must be a JSON object")

        op = str(query.get("operation") or "")
        filters = query.get("filters") or []
        selected = _filtered(rows, filters)
        rows_scanned = len(rows)

        if op == "sum":
            answer = sum(_metric(r, query["metric"]) for r in selected)
            result = _fmt(answer)
        elif op == "count":
            result = str(len(selected))
        elif op == "weighted_average":
            numerator = sum(_metric(r, query["numerator"]) for r in selected)
            denominator = sum(_metric(r, query["denominator"]) for r in selected)
            ndigits = int(query.get("round", 2))
            result = _fmt(numerator / denominator if denominator else 0.0, ndigits)
        elif op == "group_top":
            groups: dict[str, float] = defaultdict(float)
            for row in selected:
                groups[str(row[query["group_by"]])] += float(_metric(row, query["metric"]))
            if not groups:
                result = ""
            else:
                result = sorted(groups.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        elif op == "group_spread":
            groups = defaultdict(float)
            for row in selected:
                groups[str(row[query["group_by"]])] += float(_metric(row, query["metric"]))
            result = _fmt(max(groups.values()) - min(groups.values()) if groups else 0)
        elif op == "topk_lookup":
            metric = query["metric"]
            lookup = query["lookup"]
            k = int(query.get("k", 1))
            ordered = sorted(selected, key=lambda r: (-float(_metric(r, metric)), str(r.get(lookup, ""))))
            result = str(ordered[k - 1][lookup]) if 0 < k <= len(ordered) else ""
        elif op == "restock_cost":
            warehouse = query.get("warehouse")
            filt = [{"field": "warehouse", "op": "==", "value": warehouse}] if warehouse else []
            selected = _filtered(rows, filt)
            total = 0
            for row in selected:
                if _available(row) < int(row["reorder_point"]):
                    total += _metric(row, "restock_cost")
            result = _fmt(total)
        else:
            raise ValueError(f"unsupported operation: {op}")

        elapsed = time.perf_counter() - start
        return TableAdapterResult(
            ok=True,
            answer=result,
            stdout=result,
            latency_s=elapsed,
            operation=op,
            rows_scanned=rows_scanned,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - start
        return TableAdapterResult(
            ok=False,
            answer="",
            stdout="",
            error=str(exc),
            latency_s=elapsed,
            malformed_query=True,
            operation=str(query.get("operation") if isinstance(query, dict) else ""),
            rows_scanned=len(identity.get("rows") or []) if isinstance(identity, dict) else 0,
        )


def parse_query(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        return json.loads(value)
    raise ValueError("query must be a dict or JSON string")

