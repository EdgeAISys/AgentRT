#!/usr/bin/env python3
"""Does the routing decision depend on the workload's dataset label?

`choose_route_policy` used to gate the Python-synthesis routes on
`item["data_source"] == "synthetic_python_heavy"`. A deployed runtime sees the request,
not the dataset it was drawn from, so the paper's claim that the runtime decides from the
request was not what the code did. The gate is now removed and the routes fire on the
parser alone.

That is only safe if the parser is selective enough that the label was never doing any
work. This replays every request of every workload draw through the router twice --- once
with the real label, once with the label destroyed --- and reports any request whose route
changes. Zero changes means the published numbers stand as measured, with no re-run.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from build_policy_variants import choose_route_policy  # noqa: E402
from edgepte.policies.tool_gate import extract_prompt_features  # noqa: E402
from edgepte.policies.tool_synthesizer import synthesize_python_tool_code  # noqa: E402

VARIANT = "edgepte-learned-runtime-soft-truncate"


def user_text(item):
    for m in item.get("messages") or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return str(item.get("question") or item.get("problem") or "")


def main():
    paths = sorted(glob.glob("data/e2_mixed_n200_r0p30_s*.json"))
    paths += sorted(glob.glob("data/math500.json"))
    if not paths:
        raise SystemExit("no workload files under data/")
    total = changed = 0
    fired_by_source = Counter()
    for path in paths:
        items = json.load(open(path))
        if isinstance(items, dict):
            items = items.get("data") or items.get("items") or []
        n = c = 0
        for item in items:
            text = user_text(item)
            feats = extract_prompt_features(text)
            synth = synthesize_python_tool_code(text)
            src = str(item.get("data_source") or "(none)")
            if synth:
                fired_by_source[src] += 1
            with_label = choose_route_policy(
                variant=VARIANT, item=item, features=feats, synth=synth)
            stripped = copy.deepcopy(item)
            stripped.pop("data_source", None)
            without = choose_route_policy(
                variant=VARIANT, item=stripped, features=feats, synth=synth)
            n += 1
            if with_label != without:
                c += 1
                if c <= 3:
                    print("  CHANGED %s: %r -> %r  | %s" % (src, with_label, without, text[:70]))
        print("%-36s %4d requests, %d route changes when the label is removed" % (
            os.path.basename(path), n, c))
        total += n; changed += c
    print("\nparser fires by data_source: %s" % dict(fired_by_source))
    print("total %d requests, %d route changes" % (total, changed))
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
