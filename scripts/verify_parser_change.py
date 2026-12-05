#!/usr/bin/env python3
"""Does replacing the exact-computation parser change any recorded routing decision?

Replays every request of the measured workloads (the three mixed draws and the full
Math500 set) through the old parser and the new one and through the AgentRT route
selection, and reports every request whose firing or route differs. The paper's main
table was measured with the old parser; zero changes on the three draws means those
numbers stand under the new parser without a re-run. A change on a Math500 request is
reported with its text so it can be judged: a request the new parser recognises correctly
(a genuine gcd, say) is a gain, not a defect, but it is still a changed decision.

    python3 scripts/verify_parser_change.py --old <path to old tool_synthesizer.py>
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_policy_variants import choose_route_policy  # noqa: E402
from edgepte.policies.tool_gate import decide_tool_gate  # noqa: E402
from edgepte.policies.tool_synthesizer import synthesize_python_tool_code as new_synth  # noqa: E402

VARIANT = "edgepte-learned-runtime-soft-truncate"
GATE_MODEL = os.path.join(ROOT, "configs", "edgepte_tool_gate_math500_n200.json")


def load_old(path):
    spec = importlib.util.spec_from_file_location("old_synth", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.synthesize_python_tool_code


def user_text(item):
    for m in item.get("messages") or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return str(item.get("problem") or "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    args = ap.parse_args()
    old_synth = load_old(args.old)
    paths = sorted(glob.glob(os.path.join(ROOT, "data", "e2_mixed_n200_r0p30_s*.json")))
    paths.append(os.path.join(ROOT, "data", "math500.json"))
    per_file = {}
    for path in paths:
        items = json.load(open(path, encoding="utf-8"))
        c = Counter()
        for it in items:
            text = user_text(it)
            src = str(it.get("data_source") or "math500")
            feats = decide_tool_gate(text, model_path=GATE_MODEL)
            o, n = old_synth(text), new_synth(text)
            c[(src, "n")] += 1
            c[(src, "old_fire")] += o is not None
            c[(src, "new_fire")] += n is not None
            # route under each parser; the override admits when the parser fires
            fo = dict(feats); fn = dict(feats)
            if n is not None and not fn.get("enable_tool"):
                fn["enable_tool"] = True
            ro = choose_route_policy(variant=VARIANT, item=it, features=fo, synth=o) if fo.get("enable_tool") else ("no-tool", "gate-denied")
            rn = choose_route_policy(variant=VARIANT, item=it, features=fn, synth=n) if fn.get("enable_tool") else ("no-tool", "gate-denied")
            if ro[0] != rn[0] or (o is None) != (n is None):
                c[(src, "changed")] += 1
                print(f"  CHANGED [{os.path.basename(path)}] {src}: old={ro[0]}/{'fire' if o else '-'} new={rn[0]}/{n.kind if n else '-'} | {text[:90]!r}")
        srcs = sorted({s for s, _ in c})
        for s in srcs:
            print(f"{os.path.basename(path):32s} {s:24s} n={c[(s,'n')]:4d} old_fire={c[(s,'old_fire')]:4d} new_fire={c[(s,'new_fire')]:4d} changed={c[(s,'changed')]}")
        per_file[os.path.basename(path)] = sum(v for (s, k), v in c.items() if k == "changed")
    print(f"\nchanged decisions: {dict(per_file)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
