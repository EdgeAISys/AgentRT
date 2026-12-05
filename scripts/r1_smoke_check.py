#!/usr/bin/env python3
"""Assertions on the R1 n=8 smoke runs; exit 1 disables the feature's stages.

    r1_smoke_check.py FEATURE WORKLOAD PREFIX:VARIANT [PREFIX:VARIANT ...]

FEATURE fewshot  rows; system prompt carries the corrected example (stdout 49, no 249)
        pf       rows; runtime-answered records == builder's expected set (>=1), each with
                 no tools, zero assistant turns and an agentrt_direct_final_answer timeline
        neutral  rows; neutral system prompt; tools attached only for neutral-tool
        toolrl   rows; at least 0.5 tool calls per request (a working text tool loop)
Last stdout line is a one-line summary.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

N = 8


def records(wl: str, prefix: str, variant: str) -> list[dict]:
    stem = Path(wl).stem
    d = f"results/smoke_{stem}_{variant}_n{N}_{prefix}-{variant}-n{N}_n{N}"
    fs = sorted(glob.glob(f"{d}/*/eval_results_*.jsonl"))
    assert len(fs) == 1, (d, fs)
    rows = [json.loads(l) for l in open(fs[0]) if l.strip()]
    assert len(rows) == N, (d, len(rows))
    return rows


def tool_calls(r: dict) -> int:
    return sum(int(v.get("tool_calls", 0)) for v in (r.get("turn_record") or {}).values())


def main() -> None:
    feature, wl, pairs = sys.argv[1], sys.argv[2], [p.split(":", 1) for p in sys.argv[3:]]
    summary = []
    for prefix, variant in pairs:
        rs = records(wl, prefix, variant)
        acc = sum(float(r.get("score") or 0) for r in rs) / N
        calls = sum(tool_calls(r) for r in rs)
        sysmsg = rs[0]["input"]["messages"][0]["content"]
        if feature == "fewshot":
            for r in rs:
                s = r["input"]["messages"][0]["content"]
                assert "stdout: 49 /" in s and "\\boxed{49}" in s and "249" not in s, s[:200]
            extra = "prompt=49"
        elif feature == "pf":
            import build_policy_variants as bpv
            os.environ["AGENTRT_PARSER_FRONT"] = "1"
            data = json.load(open(wl, encoding="utf-8"))[:N]
            want = {bpv.get_user_text(it): bpv.build_item(it, variant).get("agentrt_direct_final_answer") for it in data}
            want = {u: a for u, a in want.items() if a}
            got = {}
            for r in rs:
                tl = [t["type"] for t in r["time_stats"]["timeline"]]
                if "agentrt_direct_final_answer" in tl:
                    assert r["tools"] == [] and tool_calls(r) == 0, r["turn_record"]
                    assert r["turn_record"]["interaction_turn_0"]["assistant_turns"] == 0
                    got[bpv.get_user_text(r["input"])] = r["input"]["agentrt_direct_final_answer"]
            assert want and got == want, (len(want), len(got))
            extra = f"runtime_answered={len(got)}/{len(want)}"
        elif feature == "neutral":
            from build_policy_variants import NEUTRAL_PROMPT
            for r in rs:
                assert r["input"]["messages"][0]["content"] == NEUTRAL_PROMPT
                assert (len(r["tools"]) > 0) == (variant == "neutral-tool"), (variant, r["tools"])
            extra = f"tools_attached={len(rs[0]['tools'])}"
        elif feature == "toolrl":
            assert calls >= N / 2, calls
            extra = "text tool loop"
        else:
            raise SystemExit(f"unknown feature {feature}")
        summary.append(f"{variant}@{prefix}: rows={N} acc={acc:.3f} tool_calls={calls} {extra}")
    print(f"SMOKE_{feature.upper()} PASS | " + " ; ".join(summary))


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"SMOKE_{sys.argv[1].upper()} FAIL | {e!r}"[:600])
        sys.exit(1)
