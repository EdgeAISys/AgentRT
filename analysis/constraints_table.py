#!/usr/bin/env python3
"""Print the rows of Supplementary Table S6 (tab:constraints): sweep of output truncation and
the turn budget on the arm without the runtime-owned route (generator wording, draws 1 to 3).

    python analysis/constraints_table.py

Runs: variant edgepte-learned-runtime-soft-truncate, workload e2_mixed, prefixes below.
Solved, Math500 and Exact are summed over the three draws. J/solved is the total energy of the
three runs divided by the total solved count, rounded once, half up. Calls is the total number of
model tool calls. Truncated counts tool messages that carry the output-guard marker
"[truncated ". Two calls counts requests with at least two tool calls.
"""
from __future__ import annotations

import os
import sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_r1_late_numbers as L  # noqa: E402

SETTINGS = [(r"Default: $512$ characters or $20$ lines, one call", "r1-notmpl"),
            (r"Truncation at $128$ characters or $5$ lines", "r1-notmpl-tr128"),
            (r"Truncation at $2{,}048$ characters or $80$ lines", "r1-notmpl-tr2048"),
            (r"No truncation", "r1-notmpl-troff"),
            (r"Budget of two calls", "r1-notmpl-b2"),
            (r"Budget of three calls", "r1-notmpl-b3"),
            (r"Budget of five calls", "r1-notmpl-b5")]


def hu(x, q):
    return str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def main():
    for name, prefix in SETTINGS:
        runs = [L.load_run(prefix, L.OURS, d) for d in ("1", "2", "3")]
        solved = sum(r.solved for r in runs)
        jps = sum(r.energy["energy_j"] for r in runs) / solved
        calls = sum(r.tool_calls for r in runs)
        two = sum(1 for r in runs for v in r.rec.values() if v["tool_calls"] >= 2)
        trunc = sum(1 for r in runs for row in r.raw.values() for m in row.get("messages") or []
                    if m.get("role") == "tool" and "[truncated " in str(m.get("content")))
        print(f"{name} & ${solved}$ & ${sum(r.neg_solved for r in runs)}$ & ${sum(r.pos_solved for r in runs)}$ & "
              f"${hu(jps, '0.1')}$ & ${calls}$ & ${trunc}$ & ${two}$ \\\\")


if __name__ == "__main__":
    main()
