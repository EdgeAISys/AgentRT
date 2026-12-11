#!/usr/bin/env python3
"""Build checks for the 2026-12-11 rerun of the two minor experiments (run on the Mac before launch).

    A  generation-cap sweep, draw 1 of e2_mixed, caps 256/512/768:
       never-expose (no-tool), Self-Debugging (self-debug), AgentRT (direct answer)
    B  repair stacked on AgentRT (AgentRT direct + AGENTRT_BASELINE_SELF_DEBUG=1), draw 1

Checks (every built item is matched to a recorded September/December ``input`` by user text):
1  no-tool: built == recorded input of maxtok-{256,512,768}-qwen25-7b and of r1-7b-s1 (December).
2  AgentRT direct: built == recorded input of maxtok-{256,512,768}-direct, compose-direct-selfdebug-s1
   and r1-7b-direct-s1 (December main chain).
3  self-debug: built == recorded input of r1-7b-s1 self-debug (December, corrected prompt); against
   the September maxtok-*-qwen25-7b self-debug inputs the only difference is 249 -> 49 in the system
   prompt (two places); the built system prompt holds "stdout: 49 /" and "\\boxed{49}" and no "249".
4  stack arm: the prompts sent to the model are AgentRT's; report whether any of them (built now or
   recorded in September) carries the few-shot worked examples.
5  frozen files: git blob hashes of the parser, gate, gate config, file/log adapter equal HEAD.
Exit 0 only if 1, 2, 3 and 5 pass. Check 4 is informational and printed.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import build_policy_variants as bpv  # noqa: E402
from edgepte.policies.tool_gate import get_user_text  # noqa: E402

AGENTRT = "edgepte-learned-runtime-soft-truncate"
DIRECT_ENV = {"AGENTRT_TEMPLATE_PREEXEC": "1", "AGENTRT_PREEXEC_DIRECT_ANSWER": "1"}
STEM = "e2_mixed_n200_r0p30_s1"
FAIL: list[str] = []


def canon(x):
    return json.dumps(json.loads(json.dumps(x, ensure_ascii=False)), sort_keys=True, ensure_ascii=False)


def with_env(env, fn):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def build(variant, env=None):
    data = json.load(open(f"data/{STEM}.json", encoding="utf-8"))[:200]
    return with_env(env or {}, lambda: [bpv.build_item(it, variant) for it in data])


def recorded(variant, prefix):
    fs = sorted(glob.glob(f"results/smoke_{STEM}_{variant}_n200_{prefix}-{variant}-n200_n200/*/eval_results_*.jsonl"))
    assert len(fs) == 1, (variant, prefix, fs)
    rows = [json.loads(l) for l in open(fs[0], encoding="utf-8") if l.strip()]
    assert len(rows) == 200, (fs[0], len(rows))
    return {get_user_text(r["input"]): r["input"] for r in rows}


def compare(tag, built, rec, transform=None):
    matched = sum(get_user_text(b) in rec for b in built)
    same = sum(canon(b) == canon(transform(rec[get_user_text(b)]) if transform else rec[get_user_text(b)])
               for b in built if get_user_text(b) in rec)
    ok = matched == same == len(built) == len(rec) == 200
    print(f"{tag:70s} matched={matched} identical={same} {'OK' if ok else 'FAIL'}")
    if not ok:
        FAIL.append(tag)


def fix_249(inp):
    x = json.loads(json.dumps(inp))
    s = x["messages"][0]["content"]
    assert s.count("249") == 2, s.count("249")
    x["messages"][0]["content"] = s.replace("stdout: 249 /", "stdout: 49 /").replace("\\boxed{249}", "\\boxed{49}")
    return x


def main():
    nt = build("no-tool")
    for p in ("maxtok-256-qwen25-7b", "maxtok-512-qwen25-7b", "maxtok-768-qwen25-7b", "r1-7b-s1"):
        compare(f"check1 no-tool vs {p}", nt, recorded("no-tool", p))

    ag = build(AGENTRT, DIRECT_ENV)
    for p in ("maxtok-256-direct", "maxtok-512-direct", "maxtok-768-direct", "compose-direct-selfdebug-s1",
              "r1-7b-direct-s1"):
        compare(f"check2 AgentRT direct vs {p}", ag, recorded(AGENTRT, p))
    direct = sum(1 for b in ag if b.get("agentrt_direct_final_answer"))
    print(f"check2 AgentRT direct: runtime-answered items in the build = {direct}")

    sd = build("self-debug")
    compare("check3 self-debug vs r1-7b-s1 (December, corrected)", sd, recorded("self-debug", "r1-7b-s1"))
    for p in ("maxtok-256-qwen25-7b", "maxtok-512-qwen25-7b", "maxtok-768-qwen25-7b", "e2-7b-s1"):
        compare(f"check3 self-debug vs {p} after 249->49 in the system prompt", sd, recorded("self-debug", p), fix_249)
    sysps = {b["messages"][0]["content"] for b in sd}
    ok = len(sysps) == 1 and all("stdout: 49 /" in s and "\\boxed{49}" in s and "249" not in s for s in sysps)
    print(f"check3 self-debug built system prompt carries 49, not 249: {'OK' if ok else 'FAIL'}")
    if not ok:
        FAIL.append("check3 prompt")

    built_fs = sum("Worked examples" in m.get("content", "") or "249" in m.get("content", "")
                   for b in ag for m in b["messages"] if m.get("role") == "system")
    rec_fs = sum("Worked examples" in m.get("content", "") or "249" in m.get("content", "")
                 for r in recorded(AGENTRT, "compose-direct-selfdebug-s1").values() for m in r["messages"]
                 if m.get("role") == "system")
    kinds = {}
    for b in ag:
        k = (b.get("gate_decision"), b["messages"][0]["content"][:50] if b["messages"][0].get("role") == "system" else "-")
        kinds[k] = kinds.get(k, 0) + 1
    print(f"check4 stack arm: system prompts with few-shot examples or 249 -- built now {built_fs}, "
          f"recorded Sept. compose-direct-selfdebug-s1 {rec_fs}")
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"check4   {v:3d}  gate={k[0]!s:24s} system prompt starts {k[1]!r}")

    for f in ("edgepte/policies/tool_synthesizer.py", "edgepte/policies/tool_gate.py",
              "configs/edgepte_tool_gate_math500_n200.json", "edgepte/runtime/file_log_adapter.py"):
        work = subprocess.run(["git", "hash-object", f], capture_output=True, text=True).stdout.strip()
        head = subprocess.run(["git", "rev-parse", f"HEAD:{f}"], capture_output=True, text=True).stdout.strip()
        ok = work == head and work != ""
        print(f"check5 frozen {f:48s} worktree={work[:8]} HEAD={head[:8]} {'OK' if ok else 'FAIL'}")
        if not ok:
            FAIL.append(f"check5 {f}")

    print("R1_CAPSTACK_BUILD_CHECKS", "PASS" if not FAIL else f"FAIL {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
