#!/usr/bin/env python3
"""Print the rows of Supplementary Table S9 (tab:dmmathc): solved requests per module on the
computation modules of DeepMind Mathematics (workload ext_dmmathc, 300 requests per draw, draws 1 to 3
pooled), and the route counts of the paragraphs before it.

    python analysis/dmmathc_table.py

Counts come from make_r1_late_numbers.E4_dmmath(), which reads the per-request result files of the
prefixes r1x-dmmathc-7b (never/always), r1x-dmmathc-7b-sjson-unforced, r1x-dmmathc-7b-pf-sjson-unforced
and r1x-dmmathc-7b-direct (AgentRT). Exposed counts the requests on which the gate of AgentRT exposes
the schema. No number is rounded.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_r1_late_numbers as L  # noqa: E402

COLS = ("n", "never", "always", "unforced", "pf_unforced", "ours")


def main():
    E4 = L.E4_dmmath()
    pm, ex = E4["per_module"], E4["exposed_by_module"]
    out = []
    for mod in sorted(pm):
        r = pm[mod]
        out.append(r"\texttt{" + mod.replace("_", r"\_") + "}" + "".join(f" & ${r[c]}$" for c in COLS)
                   + f" & ${ex.get(mod, {}).get('exposed', 0)}$ \\\\")
    out.append("All modules" + "".join(f" & ${sum(pm[m][c] for m in pm)}$" for c in COLS)
               + f" & ${sum(v['exposed'] for v in ex.values())}$ \\\\")
    comp = [m for m in pm if m.endswith("_composed")]
    rest = [m for m in pm if not m.endswith("_composed")]
    for name, ks in (("composed", comp), ("other", rest)):
        out.append(f"% {len(ks)} {name} modules: requests {sum(pm[m]['n'] for m in ks)}, "
                   + ", ".join(f"{c} {sum(pm[m][c] for m in ks)}" for c in COLS[1:]))
    rt = E4["route_totals"]
    out.append("% routes of AgentRT: " + ", ".join(f"{k} {v}" for k, v in sorted(rt.items())))
    out.append("% parser takeover by module: " + ", ".join(f"{m} {v['answered']} answered, {v['correct']} correct" for m, v in E4["takeover_by_module"].items()))
    print("\n".join(out))


if __name__ == "__main__":
    main()
