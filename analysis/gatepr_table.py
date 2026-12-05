#!/usr/bin/env python3
"""Print the rows of Supplementary Table S13 (tab:gatepr): precision and recall of the exposure
decisions of the admission gate on the requests that the parsers leave to it.

    python scripts/rescore_exact_match.py        # writes analysis_output/exact_match.json (lists the runs)
    python analysis/gatepr_table.py

The run list of every arm is read from exact_match.json (arms/<group>/<arm>/runs/<i>/path); the
per-request files themselves are read from results/. A request benefits from exposure when the
exposing policy (always-expose or the unforced schema) solves it and never-expose does not, and is
harmed in the opposite case. Precision = exposed and benefiting / exposed; recall = exposed and
benefiting / benefiting. Rounded once, half up, to two decimals.
"""
from __future__ import annotations

import collections
import json
import os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(ROOT, "analysis_output"))
W = [("main/held-out", "Mixed, held-out wording"), ("main/generator", "Mixed, generator wording"), ("external/dmmath", "DeepMind Mathematics"),
     ("E4", r"\quad computation modules"), ("external/tabmwp", "TabMWP")]


def hu(x, q="0.01"):
    return str(Decimal(repr(float(x))).quantize(Decimal(q), rounding=ROUND_HALF_UP))


def load(J, group, arm):
    out = {}
    for run in J["arms"][group][arm]["runs"]:
        d = {}
        for line in open(os.path.join(ROOT, run["path"]), encoding="utf-8"):
            r = json.loads(line)
            k = r["input"]["messages"][-1]["content"]
            if k in d:
                raise SystemExit(f"{run['path']}: duplicate request")
            d[k] = r
        out[run["draw"]] = d
    return out


def tally(J, group):
    ours, nev, alw, unf = (load(J, group, a) for a in ("ours", "never", "always", "unforced"))
    c = collections.Counter()
    ok = lambda arm, d, k: float(arm[d][k].get("score") or 0) >= 1  # noqa: E731
    for d in ours:
        if not set(ours[d]) == set(nev[d]) == set(alw[d]) == set(unf[d]):
            raise SystemExit(f"{group} draw {d}: request sets differ")
        for k, r in ours[d].items():
            g = r["input"]["gate_decision"]
            c["n"] += 1
            if g == "tool-preexec-template":
                c["takeover"] += 1
                continue
            ex = g == "tool-forced"
            c["left"] += 1; c["exp"] += ex
            pos = r["input"]["data_source"] != "math500"
            c["pos"] += pos; c["exp_pos"] += ex and pos
            for tag, arm in (("a", alw), ("u", unf)):
                ben, harm = ok(arm, d, k) and not ok(nev, d, k), ok(nev, d, k) and not ok(arm, d, k)
                c["ben_" + tag] += ben; c["exp_ben_" + tag] += ex and ben
                c["harm_" + tag] += harm; c["exp_harm_" + tag] += ex and harm
    return c


def main():
    J = json.load(open(os.path.join(OUT, "exact_match.json"), encoding="utf-8"))
    for g, name in W:
        c = tally(J, g)
        cells = [name, f"${c['left']}$", f"${c['exp']}$"]
        for t in "au":
            p = f"${hu(c['exp_ben_' + t] / c['exp'])}$" if c["exp"] else "--"
            cells += [f"${c['ben_' + t]}$", p, f"${hu(c['exp_ben_' + t] / c['ben_' + t])}$", f"${c['exp_harm_' + t]}/{c['harm_' + t]}$"]
        print(" & ".join(cells) + r" \\")
        print(f"% {name}: requests {c['n']}, parser takeover {c['takeover']}, tool-positive left to the gate {c['pos']}, of which exposed {c['exp_pos']}, "
              f"base rate of benefit (always / unforced) {c['ben_a'] / c['left']:.4f} / {c['ben_u'] / c['left']:.4f}")


if __name__ == "__main__":
    main()
