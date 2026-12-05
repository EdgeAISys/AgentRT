#!/usr/bin/env python3
"""R1 stage T (top-up) build checks, run on the Mac before the top-up goes to a board.

Rebuilds draw 1 of each top-up configuration and compares, request by request (matched by
user-message text), the route decision with the September result records:
  a  edgepte-learned-gate,    direct-answer env   vs ablate-direct-s1
  b  edgepte-learned-runtime, direct-answer env   vs ablate-direct-s1
  c  AgentRT template route (model relays payload) vs e2-7b-s1 (and e2-7b-v2-s1, same config re-run
     with the semantic parser, for reference)
  d  AgentRT pre-executed, direct answer off       vs e2-7b-preexec-s1
Held-out wording (e2p): no September run of a/b exists, so the runtime-answered (takeover) set and
its answers are compared with the December AgentRT run r1p-7b-direct-s1 instead.
Exit code 0 only if every compared field matches on 200/200 requests.
"""
from __future__ import annotations

import json
import sys

from check_r1_builds import build, recorded, canon, AGENTRT, DIRECT_ENV  # noqa: E402  (chdir + sys.path set there)
from edgepte.policies.tool_gate import get_user_text  # noqa: E402

FIELDS = ("gate_decision", "agentrt_route_tier", "agentrt_synth_kind", "agentrt_preexec_stdout",
          "agentrt_direct_final_answer", "agentrt_direct_final_answer_source")
FAIL = []
TAKE = "preexec_exact_compute"


def compare(tag, stem, variant, env, prefix, required=True):
    rec = recorded(stem, 1, variant, prefix)
    built = build(stem, 1, variant, env)
    matched = [b for b in built if get_user_text(b) in rec]
    counts = {f: sum(b.get(f) == rec[get_user_text(b)].get(f) for b in matched) for f in FIELDS}
    whole = sum(canon(b) == canon(rec[get_user_text(b)]) for b in matched)
    take_b = sum(b.get("agentrt_direct_final_answer_source") == TAKE for b in built)
    take_r = sum(r.get("agentrt_direct_final_answer_source") == TAKE for r in rec.values())
    ok = len(matched) == len(built) == len(rec) == 200 and all(c == 200 for c in counts.values())
    print(f"{tag} {stem} s1 {variant} env={env or {}} vs {prefix}: matched={len(matched)} "
          + " ".join(f"{f}={c}" for f, c in counts.items())
          + f" whole-input-identical={whole} takeover built/recorded={take_b}/{take_r} {'OK' if ok else 'FAIL'}")
    if required and not ok:
        FAIL.append(f"{tag} {prefix}")


def compare_takeover(tag, variant):
    rec = recorded("e2p_mixed", 1, AGENTRT, "r1p-7b-direct")
    ref = {u: r.get("agentrt_direct_final_answer") for u, r in rec.items()
           if r.get("agentrt_direct_final_answer_source") == TAKE}
    built = build("e2p_mixed", 1, variant, DIRECT_ENV)
    got = {get_user_text(b): b.get("agentrt_direct_final_answer") for b in built
           if b.get("agentrt_direct_final_answer_source") == TAKE}
    ok = got == ref and len(built) == 200
    print(f"{tag} e2p_mixed s1 {variant} direct env vs r1p-7b-direct-s1 (AgentRT): takeover built={len(got)} "
          f"agentrt={len(ref)} same-set={set(got) == set(ref)} answers-equal={got == ref} {'OK' if ok else 'FAIL'}")
    if not ok:
        FAIL.append(f"{tag} e2p takeover")


if __name__ == "__main__":
    compare("a", "e2_mixed", "edgepte-learned-gate", DIRECT_ENV, "ablate-direct")
    compare("b", "e2_mixed", "edgepte-learned-runtime", DIRECT_ENV, "ablate-direct")
    compare("c", "e2_mixed", AGENTRT, None, "e2-7b")
    compare("c-ref", "e2_mixed", AGENTRT, None, "e2-7b-v2", required=False)
    compare("d", "e2_mixed", AGENTRT, {"AGENTRT_TEMPLATE_PREEXEC": "1"}, "e2-7b-preexec")
    compare_takeover("a-heldout", "edgepte-learned-gate")
    compare_takeover("b-heldout", "edgepte-learned-runtime")
    print("R1_TOPUP_BUILD_CHECKS", "PASS" if not FAIL else f"FAIL {FAIL}")
    sys.exit(1 if FAIL else 0)
