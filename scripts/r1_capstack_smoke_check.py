#!/usr/bin/env python3
"""Assertions on the n=8 smoke runs of the 2026-12-11 cap-sweep / stacking rerun.

    r1_capstack_smoke_check.py KIND CAP WORKLOAD PREFIX:VARIANT

Same standard as scripts/r1_smoke_check.py (exactly 8 rows in exactly one result file; the
few-shot assertions are imported from there unchanged), plus the settings this rerun varies:
KIND never    rows; no tools attached; recorded max_tokens == CAP
     fewshot  rows; r1_smoke_check's few-shot assertion (stdout 49, \\boxed{49}, no 249); max_tokens == CAP
     direct   rows; runtime-answered records == builder's expected set under the direct-answer env (>=1),
              each with no tools, zero assistant turns; no 249 in any system prompt; max_tokens == CAP
     stack    as direct, plus baseline_records present on every model-answered record
Exit 1 on any failure. Last stdout line is a one-line summary.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from r1_smoke_check import N, records, tool_calls  # noqa: E402

DIRECT_ENV = {"AGENTRT_TEMPLATE_PREEXEC": "1", "AGENTRT_PREEXEC_DIRECT_ANSWER": "1"}


def main() -> None:
    kind, cap, wl, pair = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    prefix, variant = pair.split(":", 1)
    rs = records(wl, prefix, variant)
    caps = {r["evaluation_config"]["api_extra_params"].get("max_tokens") for r in rs}
    assert caps == {cap}, ("max_tokens", caps, cap)
    acc = sum(float(r.get("score") or 0) for r in rs) / N
    calls = sum(tool_calls(r) for r in rs)
    if kind == "never":
        assert all(r["tools"] == [] for r in rs), "tools attached"
        extra = "no tools"
    elif kind == "fewshot":
        for r in rs:
            s = r["input"]["messages"][0]["content"]
            assert "stdout: 49 /" in s and "\\boxed{49}" in s and "249" not in s, s[:200]
        extra = "prompt=49"
    elif kind in ("direct", "stack"):
        import build_policy_variants as bpv
        os.environ.update(DIRECT_ENV)
        data = json.load(open(wl, encoding="utf-8"))[:N]
        want = {bpv.get_user_text(it): bpv.build_item(it, variant).get("agentrt_direct_final_answer") for it in data}
        want = {u: a for u, a in want.items() if a}
        got = {}
        for r in rs:
            for m in r["input"]["messages"]:
                assert not (m.get("role") == "system" and "249" in m.get("content", "")), "249 in system prompt"
            tl = [t["type"] for t in r["time_stats"]["timeline"]]
            if "agentrt_direct_final_answer" in tl:
                assert r["tools"] == [] and tool_calls(r) == 0, r["turn_record"]
                assert r["turn_record"]["interaction_turn_0"]["assistant_turns"] == 0
                got[bpv.get_user_text(r["input"])] = r["input"]["agentrt_direct_final_answer"]
            elif kind == "stack":
                br = r.get("baseline_records") or {}
                assert "self_debug" in br, ("baseline_records", br)
        assert want and got == want, (len(want), len(got))
        extra = f"runtime_answered={len(got)}/{len(want)}"
    else:
        raise SystemExit(f"unknown kind {kind}")
    print(f"SMOKE_CAPSTACK_{kind.upper()} PASS | {variant}@{prefix}: rows={N} cap={cap} acc={acc:.3f} "
          f"tool_calls={calls} {extra}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"SMOKE_CAPSTACK_{sys.argv[1].upper()} FAIL | {sys.argv[4]} {e!r}"[:600])
        sys.exit(1)
