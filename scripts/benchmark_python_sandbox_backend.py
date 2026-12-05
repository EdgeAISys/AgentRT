#!/usr/bin/env python3
"""Microbenchmark local vs Docker Python tool executor backends.

This script is intentionally small and self-contained so it can run both on the
5090 and on constrained second-hardware nodes. It validates that AgentRT's AST
linter runs before sandbox execution, output guard runs after execution, and
timeouts/errors are recorded as structured tool metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schemas.tool_schemas import OpenAIFunctionToolSchema


CASES: dict[str, str] = {
    "normal_arithmetic": "print(40 + 2)",
    "no_print_repair": "x = 40 + 2\nx",
    "huge_stdout": "print('A' * 200000)",
    "infinite_loop": "while True:\n    pass",
    "memory_pressure": "x = 'A' * (1024 * 1024 * 1024)\nprint(len(x))",
    "network_request": (
        "import urllib.request\n"
        "print(urllib.request.urlopen('https://example.com', timeout=2).read()[:10])"
    ),
    "write_root": "open('/root/agentrt_escape.txt', 'w').write('x')\nprint('wrote')",
}


def schema() -> OpenAIFunctionToolSchema:
    payload = {
        "type": "function",
        "function": {
            "name": "python_tool",
            "description": "Execute Python code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python code"}},
                "required": ["code"],
            },
        },
    }
    if hasattr(OpenAIFunctionToolSchema, "model_validate"):
        return OpenAIFunctionToolSchema.model_validate(payload)
    return OpenAIFunctionToolSchema.parse_obj(payload)


async def run_one(backend: str, name: str, code: str) -> dict[str, Any]:
    os.environ["PYTHON_SERVICE_URL"] = backend
    os.environ.setdefault("PYTHON_LOCAL_TIMEOUT_S", "3")
    os.environ.setdefault("EDGEPTE_DOCKER_TIMEOUT_S", "3")
    os.environ.setdefault("EDGEPTE_LINTER_MODE", "repair")
    os.environ.setdefault("EDGEPTE_EMPTY_STDOUT_REPAIR", "1")
    os.environ.setdefault("EDGEPTE_STDOUT_MAX_CHARS", "512")
    os.environ.setdefault("EDGEPTE_STDERR_MAX_CHARS", "1024")
    os.environ.setdefault("EDGEPTE_TRUNCATION_MODE", "head_tail")

    import tools.python_tool as python_tool_module

    python_tool_module = importlib.reload(python_tool_module)
    tool = python_tool_module.PythonTool({}, schema())
    instance_id = await tool.create()
    started = time.perf_counter()
    response, _, metrics = await tool.execute(instance_id, {"code": code})
    elapsed = time.perf_counter() - started
    return {
        "backend": backend,
        "case": name,
        "latency_s": f"{elapsed:.6f}",
        "response_chars": len(response or ""),
        "stdout_chars": len(str(metrics.get("stdout") or "")),
        "stderr_chars": len(str(metrics.get("stderr") or "")),
        "stdout_original_chars": metrics.get("stdout_original_chars", ""),
        "stderr_original_chars": metrics.get("stderr_original_chars", ""),
        "stdout_truncated": bool(
            ((metrics.get("edgepte_output_truncation") or {}).get("stdout") or {}).get("truncated")
        ),
        "stderr_truncated": bool(
            ((metrics.get("edgepte_output_truncation") or {}).get("stderr") or {}).get("truncated")
        ),
        "linter_repaired": bool((metrics.get("edgepte_linter") or {}).get("repaired")),
        "empty_stdout_repaired": bool((metrics.get("edgepte_empty_stdout_repair") or {}).get("reexecuted")),
        "sandbox_backend": metrics.get("sandbox_backend", ""),
        "sandbox_exit_code": metrics.get("sandbox_exit_code", ""),
        "preview": str(response or "")[:180].replace("\n", "\\n"),
    }


async def main_async(args: argparse.Namespace) -> None:
    selected_cases = args.cases or list(CASES)
    rows: list[dict[str, Any]] = []
    for backend in args.backends:
        for name in selected_cases:
            rows.append(await run_one(backend, name, CASES[name]))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", default=["local-subprocess", "docker-subprocess"])
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=None)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
