#!/usr/bin/env python3
"""Dump the routing decision for every request of every workload, as JSON.

Used to prove that a change to `choose_route_policy` does or does not alter the runs
already measured. Take a snapshot, change the code, take another, diff. Guessing whether a
refactor is behaviour-preserving is how the published table came to mix model sizes.
"""
from __future__ import annotations
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_policy_variants import choose_route_policy
from edgepte.policies.tool_gate import extract_prompt_features
from edgepte.policies.tool_synthesizer import synthesize_python_tool_code

VARIANT = "edgepte-learned-runtime-soft-truncate"

def user_text(item):
    for m in item.get("messages") or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return str(item.get("question") or item.get("problem") or "")

out = {}
for path in sorted(glob.glob("data/e2_mixed_n200_r0p30_s*.json")) + sorted(glob.glob("data/math500.json")):
    items = json.load(open(path))
    if isinstance(items, dict):
        items = items.get("data") or items.get("items") or []
    for i, item in enumerate(items):
        t = user_text(item)
        feats = extract_prompt_features(t)
        synth = synthesize_python_tool_code(t)
        out["%s#%d" % (os.path.basename(path), i)] = list(
            choose_route_policy(variant=VARIANT, item=item, features=feats, synth=synth))
json.dump(out, open(sys.argv[1], "w"), indent=0, sort_keys=True)
print("wrote %s (%d decisions)" % (sys.argv[1], len(out)))
