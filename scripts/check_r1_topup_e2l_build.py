#!/usr/bin/env python3
"""R1 stage T item c build check, run on the Mac before the top-up goes to Spark 1.

Rebuilds AgentRT (direct-answer route) on the model-written workload e2l_mixed draw 1 with the
December code and compares it, request by request (matched by user-message text), with the
September result records of prefix e2l-7b-direct-s1: route fields, takeover set and answers,
and the whole built input. Same method as scripts/check_r1_topup_builds.py.
Exit code 0 only if every compared field matches on 200/200 requests and the takeover sets agree.
"""
from __future__ import annotations

import sys

from check_r1_builds import build, recorded, canon, AGENTRT, DIRECT_ENV  # noqa: E402  (chdir + sys.path set there)
from edgepte.policies.tool_gate import get_user_text  # noqa: E402

FIELDS = ("gate_decision", "agentrt_route_tier", "agentrt_synth_kind", "agentrt_preexec_stdout",
          "agentrt_direct_final_answer", "agentrt_direct_final_answer_source")
TAKE = "preexec_exact_compute"

if __name__ == "__main__":
    rec = recorded("e2l_mixed", 1, AGENTRT, "e2l-7b-direct")
    built = build("e2l_mixed", 1, AGENTRT, DIRECT_ENV)
    matched = [b for b in built if get_user_text(b) in rec]
    counts = {f: sum(b.get(f) == rec[get_user_text(b)].get(f) for b in matched) for f in FIELDS}
    whole = sum(canon(b) == canon(rec[get_user_text(b)]) for b in matched)
    tb = {get_user_text(b): b.get("agentrt_direct_final_answer") for b in built
          if b.get("agentrt_direct_final_answer_source") == TAKE}
    tr = {u: r.get("agentrt_direct_final_answer") for u, r in rec.items()
          if r.get("agentrt_direct_final_answer_source") == TAKE}
    routes_b, routes_r = {}, {}
    for b in matched:
        routes_b[b.get("agentrt_route_tier")] = routes_b.get(b.get("agentrt_route_tier"), 0) + 1
    for r in rec.values():
        routes_r[r.get("agentrt_route_tier")] = routes_r.get(r.get("agentrt_route_tier"), 0) + 1
    ok = (len(matched) == len(built) == len(rec) == 200 and all(c == 200 for c in counts.values())
          and set(tb) == set(tr) and tb == tr)
    print(f"c e2l_mixed s1 {AGENTRT} env={DIRECT_ENV} vs e2l-7b-direct-s1: built={len(built)} recorded={len(rec)} "
          f"matched={len(matched)} " + " ".join(f"{f}={c}" for f, c in counts.items())
          + f" whole-input-identical={whole}")
    print(f"takeover built/recorded={len(tb)}/{len(tr)} same-set={set(tb) == set(tr)} answers-equal={tb == tr}")
    print(f"route tiers built={dict(sorted(routes_b.items(), key=str))} recorded={dict(sorted(routes_r.items(), key=str))}")
    print("R1_TOPUP_E2L_BUILD_CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
