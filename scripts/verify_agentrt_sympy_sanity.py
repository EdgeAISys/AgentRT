#!/usr/bin/env python3
"""Small symbolic-verifier sanity check for AgentRT exact outputs.

This script does not replace full Math-Verify integration. It provides a
reproducible SymPy/Fraction sanity check for the exact-computation and typed
sidecar paths where answers are integers, identifiers, or reduced fractions.
"""

from __future__ import annotations

import argparse
import csv
import re
from fractions import Fraction
from pathlib import Path


def clean(value: str) -> str:
    value = str(value).strip()
    box = re.match(r"\\boxed\{(.+)\}$", value)
    if box:
        value = box.group(1)
    return value.strip()


def equivalent(pred: str, expected: str) -> bool:
    pred = clean(pred)
    expected = clean(expected)
    if pred == expected:
        return True
    try:
        return Fraction(pred) == Fraction(expected)
    except Exception:
        pass
    try:
        import sympy as sp  # type: ignore

        return bool(sp.simplify(sp.sympify(pred) - sp.sympify(expected)) == 0)
    except Exception:
        return pred.lower() == expected.lower()


def verify_csv(path: Path) -> tuple[int, int]:
    total = 0
    ok = 0
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if "stdout" in row and "expected" in row:
                total += 1
                ok += int(equivalent(row["stdout"], row["expected"]))
    return ok, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filelog-smoke-csv", type=Path, default=Path("results/policy_variants/agentrt-filelog-typed-adapter-smoke_n100.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("results/policy_variants/agentrt_sympy_verifier_sanity.md"))
    args = parser.parse_args()

    checks: list[tuple[str, int, int]] = []
    if args.filelog_smoke_csv.exists():
        ok, total = verify_csv(args.filelog_smoke_csv)
        checks.append(("typed file/log adapter stdout vs ground truth", ok, total))

    lines = [
        "# AgentRT SymPy/Fraction Verifier Sanity",
        "",
        "This sanity check covers exact sidecar outputs with deterministic ground truth. Full Math500 symbolic verification remains a final-submission task because the synced aggregate tables do not include all model final-answer strings.",
        "",
        "| Check | Passed | Total | Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, ok, total in checks:
        rate = ok / total if total else 0.0
        lines.append(f"| {name} | {ok} | {total} | {rate:.3f} |")
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output_md)


if __name__ == "__main__":
    main()
