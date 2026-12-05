#!/usr/bin/env python3
"""Do the exported probe probabilities actually join to the evaluation tasks?

The combined policy looks up `necessity[task["id"]]`. If the ids did not line up the
lookup would return None for every request, the controller would fall through to
affordability alone, and the run would finish clean while measuring the wrong policy. It
also has to reproduce Probe&Prefill's own verdicts, or the "combined" arm is combining
with something other than the baseline it is compared against.

An earlier version of this check pointed at a 45-task probe directory and a smoke output,
neither of which is the pair the real run uses. Both paths are arguments now.

Run inside the When2Tool container:
  bash scripts/spark_when2tool.sh python /agentrt/scripts/check_necessity_join.py \
      --probs outputs/e1/probe_probs.json --tasks data/tasks_v1_test_750.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, "/w2t/src")
from agentrt_policy import load_necessity_scores  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True, help="probe_probs.json from export_probe_probs.py")
    ap.add_argument("--tasks", required=True, help="the task file the eval actually runs on")
    ap.add_argument("--probe_metrics_dir", default="",
                    help="optional: directory of probe_guided_*_metrics.json to cross-check")
    ap.add_argument("--thresholds", default="0.3,0.5,0.7,0.9")
    args = ap.parse_args()

    probs = load_necessity_scores(args.probs)
    tasks = json.load(open(args.tasks))
    ids = [t["id"] for t in tasks]
    matched = [i for i in ids if probs.get(i) is not None]

    print("necessity entries %d | eval tasks %d | matched %d"
          % (len(probs), len(ids), len(matched)))
    print("key types %s | task id types %s"
          % ({type(k).__name__ for k in probs}, {type(i).__name__ for i in ids}))
    if len(matched) != len(ids):
        print("FAIL: %d evaluation tasks have no probe score" % (len(ids) - len(matched)))
        return 1

    ok = True
    for t in [float(x) for x in args.thresholds.split(",")]:
        skip = sum(1 for i in ids if probs[i] < t)
        line = "  threshold %.1f -> skip_tool %4d / use_tool %4d" % (t, skip, len(ids) - skip)
        if args.probe_metrics_dir:
            # Cross-check against the split Probe&Prefill recorded for itself.
            cand = [f for f in os.listdir(args.probe_metrics_dir)
                    if f.startswith("probe_guided_t%g_" % t) and f.endswith("_metrics.json")]
            if len(cand) == 1:
                m = json.load(open(os.path.join(args.probe_metrics_dir, cand[0])))
                st = m.get("prefill_stats") or {}
                same = st.get("skip_tool") == skip and st.get("use_tool") == len(ids) - skip
                line += "   probe recorded %s  %s" % (st, "MATCH" if same else "MISMATCH")
                ok = ok and same
            else:
                line += "   (no unique metrics file for t=%g)" % t
        print(line)
    if not ok:
        print("FAIL: the exported probabilities do not reproduce Probe&Prefill's own split")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
