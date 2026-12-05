#!/usr/bin/env python3
"""How much does the affordability gate separate requests, per workload?

The When2Tool result turns on the claim that the gate has no signal there. That is only a
defensible diagnosis if the same gate does separate requests on a workload where it works,
so this reports the score distribution on both rather than asserting the difference.
"""
from __future__ import annotations
import glob, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from edgepte.policies.tool_gate import extract_prompt_features, rule_gate_score


def score(text: str) -> float:
    f = extract_prompt_features(text)
    s = float(rule_gate_score(f))
    if f.get("force_tool"):
        s += 2.0
    return s


def user_text(item):
    for m in item.get("messages") or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return str(item.get("instruction") or item.get("question") or item.get("problem") or "")


def report(name, texts):
    xs = [score(t) for t in texts]
    c = Counter(xs)
    top = c.most_common(1)[0]
    print("%-34s n=%4d  distinct scores=%d  largest single value %.0f holds %4.1f%%"
          % (name, len(xs), len(c), top[0], 100.0 * top[1] / len(xs)))
    print("%-34s %s" % ("", "  ".join("%.0f:%d" % (v, n) for v, n in sorted(c.items()))))


for path in sorted(glob.glob("data/e2_mixed_n200_r0p30_s*.json")):
    items = json.load(open(path))
    report(os.path.basename(path), [user_text(i) for i in items])
for path in ["data/tasks_v1_train.json", "data/tasks_v1_test_750.json"]:
    p = os.path.expanduser("~/agentrt/when2tool/" + path)
    if not os.path.exists(p):
        continue
    items = json.load(open(p))
    report("when2tool " + os.path.basename(path), [str(i.get("instruction") or "") for i in items])
