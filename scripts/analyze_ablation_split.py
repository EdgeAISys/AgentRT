#!/usr/bin/env python3
"""Per-source accuracy for a run under an arbitrary prefix.

The template ablation needs the same tool-negative / tool-positive split the main table
reports, so the drop can be attributed to the half it comes from rather than assumed.

  python scripts/analyze_ablation_split.py abl-notmpl edgepte-learned-runtime-soft-truncate
"""
from __future__ import annotations
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results

PREFIX = sys.argv[1]
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "edgepte-learned-runtime-soft-truncate"
SEEDS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["1", "2", "3"]


def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def user_text(item):
    for m in item.get("messages") or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


print("%-8s %-9s %-18s %-18s %s" % ("seed", "overall", "math500", "synthetic", "tool calls"))
for seed in SEEDS:
    src = {}
    for it in json.load(open("data/e2_mixed_n200_r0p30_s%s.json" % seed)):
        src[re.sub(r"\s+", " ", user_text(it))[:300]] = it.get("data_source")
    acc = {"math500": [0, 0], "synthetic_python_heavy": [0, 0]}
    calls = 0
    for line in open(eval_results(VARIANT, seed, PREFIX)):
        r = json.loads(line)
        s = src.get(key(r.get("messages")))
        if s is None:
            continue
        acc[s][0] += float(r.get("score") or 0) >= 1.0
        acc[s][1] += 1
        calls += len([m for m in (r.get("messages") or []) if m.get("role") == "tool"])
    m, y = acc["math500"], acc["synthetic_python_heavy"]
    tot = (m[0] + y[0]) / max(m[1] + y[1], 1)
    print("%-8s %-9.3f %-18s %-18s %d" % (
        seed, tot, "%.3f (%d/%d)" % (m[0]/max(m[1],1), m[0], m[1]),
        "%.3f (%d/%d)" % (y[0]/max(y[1],1), y[0], y[1]), calls))
