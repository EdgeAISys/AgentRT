#!/usr/bin/env python3
"""Paired per-draw comparison of AgentRT against each baseline.

The main table reports two independent intervals per row, and with three draws those are
wide enough to overlap even when one policy wins on every draw. But the draws are matched:
seed s is the same workload for every policy, so the comparison that answers "does AgentRT
win" is the paired difference, not the overlap of two marginal intervals.

This reports the per-draw difference, its sign consistency, and a paired t interval.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results, OURS_PREFIX  # noqa: E402

SEEDS = ["1", "2", "3"]
OURS = "edgepte-learned-runtime-soft-truncate"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}

# Defaults reproduce the paper's main comparison. --stem e2p_mixed --prefix e2p-7b
# --unforced-prefix sjsonp-unforced --ablation-prefix ablp-notmpl runs the same
# comparison on the held-out paraphrased draws; --ours-prefix e2-7b-v2 on the original
# stem compares the re-measured AgentRT (semantic parser) against the original baselines.
ap = argparse.ArgumentParser()
ap.add_argument("--stem", default="e2_mixed")
ap.add_argument("--prefix", default="e2-7b", help="baseline run prefix")
ap.add_argument("--unforced-prefix", default="sjson-unforced")
ap.add_argument("--ours-prefix", default=OURS_PREFIX, help="AgentRT run prefix (default: the direct-route main run)")
ap.add_argument("--ablation-prefix", default="abl-notmpl", help="no-route ablation prefix; 'none' to skip")
ap.add_argument("--baselines", default="no-tool,tool-forced,react,tool-optional-fewshot,self-debug,"
                "confidence-gate,self-route,strict-json-guided,prunetir",
                help="comma-separated baseline variants measured under --prefix (the unforced schema "
                "call is always added from --unforced-prefix)")
ARGS = ap.parse_args()
STEM = ARGS.stem
# (variant, run prefix). The unforced schema baseline was measured under its own prefix.
BASELINES = [(v.strip(), ARGS.prefix) for v in ARGS.baselines.split(",") if v.strip()]
BASELINES.append(("strict-json", ARGS.unforced_prefix))
# Ours, with and without the runtime-owned exact-computation route.
OURS_ARMS = [(OURS, ARGS.ours_prefix or ARGS.prefix, "AgentRT")]
if ARGS.ablation_prefix != "none":
    OURS_ARMS.append((OURS, ARGS.ablation_prefix, "AgentRT, no sidecar"))


def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def acc(variant, seed, prefix="e2-7b"):
    path = eval_results(variant, seed, prefix, stem=STEM)
    ok, n = 0, 0
    for line in open(path):
        r = json.loads(line)
        ok += float(r.get("score") or 0) >= 1.0
        n += 1
    if not n:
        raise SystemExit("%s seed %s: no rows" % (variant, seed))
    return ok / n, n


def energy(seed, prefix="e2-7b"):
    p = "results/policy_variants/%s-s%s_hardware_energy_n200.csv" % (prefix, seed)
    return {r["variant"]: float(r["energy_j"]) for r in csv.DictReader(open(p))}


def paired(diffs):
    m = st.mean(diffs)
    if len(diffs) < 2:
        return m, 0.0
    return m, T95.get(len(diffs) - 1, 1.96) * st.stdev(diffs) / len(diffs) ** 0.5


def main():
  for ours_variant, ours_prefix, ours_label in OURS_ARMS:
    ours_acc, ours_j = {}, {}
    for s in SEEDS:
        a, n = acc(ours_variant, s, ours_prefix)
        ours_acc[s] = a
        ours_j[s] = energy(s, ours_prefix)[ours_variant] / (a * n)

    print("\n=== %s minus baseline (positive = %s better on accuracy," % (ours_label, ours_label))
    print("and better on J/solved because the sign is flipped there) ===\n")
    print("%-24s %-28s %-28s %s" % ("baseline", "accuracy diff (95% t)", "J/solved diff (95% t)", "wins"))
    print("-" * 100)
    for b, bp in BASELINES:
        da, dj = [], []
        for s in SEEDS:
            a, n = acc(b, s, bp)
            da.append(ours_acc[s] - a)
            dj.append(energy(s, bp)[b] / (a * n) - ours_j[s])
        ma, ha = paired(da)
        mj, hj = paired(dj)
        wins = "%d/%d acc, %d/%d J" % (sum(1 for d in da if d > 0), len(da),
                                       sum(1 for d in dj if d > 0), len(dj))
        star_a = " *" if ha and ma - ha > 0 else "  "
        star_j = " *" if hj and mj - hj > 0 else "  "
        print("%-24s %+.4f +/- %.4f%s      %+8.1f +/- %7.1f%s   %s"
              % (b, ma, ha, star_a, mj, hj, star_j, wins))
    print("\n* = the 95% paired interval excludes zero. Three draws, so this is a weak test;")
    print("  the sign consistency column is the more informative one.")
  return 0


if __name__ == "__main__":
    raise SystemExit(main())
