#!/usr/bin/env python3
"""How distinct are the baselines from one another?

Several of them share a system prompt verbatim (react, prunetir, confidence-gate,
self-route and llm-router all use the tool-optional prompt) and differ only by a mechanism
that may or may not fire. Saying "ahead of all nine baselines" invites the reader to
picture nine independent methods, so the honest thing is to measure how often each
mechanism acts and how far each policy's per-request outcomes are from ReAct's.

Agreement is over per-request correctness on the matched request set, which is the quantity
the accuracy comparison is built from.
"""
from __future__ import annotations
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _run_paths import eval_results

SEEDS = ["1", "2", "3"]
REF = "react"
OTHERS = ["prunetir", "confidence-gate", "self-route", "self-debug",
          "tool-optional-fewshot", "strict-json-guided", "tool-forced", "no-tool",
          "edgepte-learned-runtime-soft-truncate"]


def key(msgs):
    for m in msgs or []:
        if m.get("role") == "user":
            return re.sub(r"\s+", " ", str(m.get("content") or ""))[:300]
    return ""


def load(variant, seed):
    out = {}
    for line in open(eval_results(variant, seed)):
        r = json.loads(line)
        out[key(r.get("messages"))] = float(r.get("score") or 0) >= 1.0
    return out


def main() -> int:
    print("Per-request agreement with %s on correctness (matched requests, three draws)\n" % REF)
    print("%-40s %s" % ("policy", "agreement with react"))
    print("-" * 66)
    for v in OTHERS:
        cells = []
        for s in SEEDS:
            a, b = load(REF, s), load(v, s)
            ks = [k for k in a if k in b]
            cells.append(sum(1 for k in ks if a[k] == b[k]) / len(ks))
        print("%-40s %s" % (v, "  ".join("%.1f%%" % (100 * c) for c in cells)))
    print("\nA policy that shares ReAct's prompt and whose mechanism rarely fires will sit")
    print("near the top of this list; one that is a genuinely different method will not.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
