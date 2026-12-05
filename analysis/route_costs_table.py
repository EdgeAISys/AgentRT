#!/usr/bin/env python3
"""Supplementary Table S5: accuracy and serving cost of AgentRT by route.

Held-out wording, draws 1 to 5 pooled, prefix r1p-7b-direct, variant
edgepte-learned-runtime-soft-truncate. Every cell is computed from the per-request logs with
the loaders of scripts/analyze_paired_requests.py and the route rule of
scripts/analyze_route_costs.py, then rounded half up once.

    python analysis/route_costs_table.py          # LaTeX rows to stdout; reads results/ only
"""
from __future__ import annotations

import collections
import contextlib
import io
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
import analyze_paired_requests as P  # noqa: E402
import analyze_route_costs as R  # noqa: E402

OURS = "edgepte-learned-runtime-soft-truncate"
PREFIX = "r1p-7b-direct"
DRAWS = "12345"


def hu(x, q):
    return str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def main():
    cfg = P.WORDINGS["held-out"]
    agg = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
    for draw in DRAWS:
        with contextlib.redirect_stdout(io.StringIO()):
            d = P.load(draw, OURS, PREFIX, cfg["stem"], cfg["n"], with_csv=True)
        for r in d.values():
            dec = 0.0 if (r["takeover"] and r["asst_turns"] == 0) else r["decode_tokens_logged"]
            for k in ((R.route(r), P.subset_of(r["src"])), ("all", "all")):
                a = agg[k]
                a[0] += 1; a[1] += r["ok"]; a[2] += r["llm_s"]; a[3] += dec
    rows = [("Answered by the runtime", "Math500", ("runtime-answered", "math500")),
            ("Answered by the runtime", "Exact computation", ("runtime-answered", "exact")),
            ("Schema exposed", "Math500", ("exposed", "math500")),
            ("Schema exposed", "Exact computation", ("exposed", "exact")),
            ("Schema withheld", "Math500", ("withheld", "math500")),
            ("Schema withheld", "Exact computation", ("withheld", "exact")),
            ("All requests", "", ("all", "all"))]
    print(f"% {PREFIX}, draws {','.join(DRAWS)}, held-out wording; serving time = mean LLM seconds per request")
    for route, sub, k in rows:
        n, ok, llm, dec = agg[k]
        ns = f"{n:,}".replace(",", "{,}")
        print(f"{route} & {sub} & ${ns}$ & ${hu(ok / n, '0.001')}$ & ${hu(llm / n, '0.1')}$ & ${hu(dec / n, '1')}$ \\\\")


if __name__ == "__main__":
    main()
