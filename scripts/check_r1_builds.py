#!/usr/bin/env python3
"""R1 (INS revision) build checks, run on the Mac before any board run.

1  old arms unchanged: rebuild no-tool / react / strict-json / AgentRT direct for draw 1
   of e2 and e2p and compare every built item with the ``input`` recorded in the
   September eval_results (matched by user-message text).
2  AGENTRT_PARSER_FRONT=1: for every draw of both wordings the runtime-answered set equals
   AgentRT direct's September takeover set, answers identical, every other item identical
   to the plain baseline item.
3  few-shot prompts differ from HEAD only by 249 -> 49; the neutral pair differs only in
   the tool attachment.
Exit code 0 only if all checks pass.
"""
from __future__ import annotations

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
from _run_paths import eval_results  # noqa: E402
from edgepte.policies.tool_gate import get_user_text  # noqa: E402

AGENTRT = "edgepte-learned-runtime-soft-truncate"
DIRECT_ENV = {"AGENTRT_TEMPLATE_PREEXEC": "1", "AGENTRT_PREEXEC_DIRECT_ANSWER": "1"}
FAIL = []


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


def build(stem, seed, variant, env=None):
    data = json.load(open(f"data/{stem}_n200_r0p30_s{seed}.json", encoding="utf-8"))[:200]
    return with_env(env or {}, lambda: [bpv.build_item(it, variant) for it in data])


def recorded(stem, seed, variant, prefix):
    f = eval_results(variant, str(seed), prefix=prefix, stem=stem)
    return {get_user_text(r["input"]): r["input"] for r in map(json.loads, open(f, encoding="utf-8"))}


def check1():
    arms = {
        "e2_mixed": [("no-tool", "e2-7b", None), ("react", "e2-7b", None),
                     ("strict-json", "sjson-unforced", None), (AGENTRT, "e2-7b-direct", DIRECT_ENV)],
        "e2p_mixed": [("no-tool", "e2p-7b", None), ("react", "e2p-7b", None),
                      ("strict-json", "sjsonp-unforced", None), (AGENTRT, "e2p-7b-direct", DIRECT_ENV)],
    }
    for stem, rows in arms.items():
        for variant, prefix, env in rows:
            rec = recorded(stem, 1, variant, prefix)
            built = build(stem, 1, variant, env)
            same = sum(canon(b) == canon(rec[get_user_text(b)]) for b in built if get_user_text(b) in rec)
            matched = sum(get_user_text(b) in rec for b in built)
            ok = same == matched == len(built) == len(rec) == 200
            print(f"check1 {stem} s1 {variant:40s} prefix={prefix:16s} matched={matched} identical={same} {'OK' if ok else 'FAIL'}")
            if not ok:
                FAIL.append(f"check1 {stem} {variant}")


def check2():
    base_prefix = {"e2_mixed": "e2-7b-direct", "e2p_mixed": "e2p-7b-direct"}
    for stem, dprefix in base_prefix.items():
        for seed in (1, 2, 3):
            rec = recorded(stem, seed, AGENTRT, dprefix)
            take = {u: r["agentrt_direct_final_answer"] for u, r in rec.items()
                    if r.get("agentrt_direct_final_answer_source") == "preexec_exact_compute"}
            for variant in ("no-tool", "strict-json", "react", "self-debug"):
                plain = build(stem, seed, variant)
                front = build(stem, seed, variant, {"AGENTRT_PARSER_FRONT": "1"})
                got = {get_user_text(f): f["agentrt_direct_final_answer"] for f in front
                       if f.get("agentrt_direct_final_answer_source") == "preexec_exact_compute"}
                others_same = all(canon(p) == canon(f) for p, f in zip(plain, front)
                                  if get_user_text(f) not in got)
                # runtime-answered items equal AgentRT's item apart from the variant label
                fields_same = all(
                    canon({k: v for k, v in f.items() if k not in {"policy_variant", "agentrt_parser_front"}})
                    == canon({k: v for k, v in rec[u].items() if k != "policy_variant"})
                    for f in front for u in [get_user_text(f)] if u in got)
                ok = set(got) == set(take) and got == take and others_same and fields_same
                print(f"check2 {stem} s{seed} {variant:12s} runtime-answered={len(got)} agentrt-takeover={len(take)} "
                      f"answers-equal={got == take} others-identical={others_same} agentrt-fields-identical={fields_same} "
                      f"{'OK' if ok else 'FAIL'}")
                if not ok:
                    FAIL.append(f"check2 {stem} s{seed} {variant}")


def check3():
    head = subprocess.run(["git", "show", "HEAD:scripts/build_policy_variants.py"], capture_output=True, text=True,
                          check=True).stdout
    import ast
    lit = "{" + head.split("\nPROMPTS = {", 1)[1].split("\n}\n", 1)[0] + "\n}"
    head_prompts = ast.literal_eval(lit)
    for name in ("tool-optional-fewshot", "tool-forced-fewshot", "self-debug"):
        old = head_prompts.get(name, head_prompts["tool-optional-fewshot"] if name == "self-debug" else None)
        new = bpv.PROMPTS[name]
        ok = old.replace("stdout: 249 /", "stdout: 49 /").replace("\\boxed{249}", "\\boxed{49}") == new and old != new \
            and old.count("249") == 2 and "249" not in new
        print(f"check3 {name:22s} differs from HEAD only by 249->49 (2 places): {'OK' if ok else 'FAIL'}")
        if not ok:
            FAIL.append(f"check3 {name}")
    for stem in ("e2_mixed", "e2p_mixed"):
        a, b = build(stem, 1, "neutral-no-tool"), build(stem, 1, "neutral-tool")
        strip = lambda x: {k: v for k, v in x.items() if k not in {"extra_info", "policy_variant"}}
        rest_same = all(canon(strip(x)) == canon(strip(y)) for x, y in zip(a, b))
        ei_rest = all(canon({k: v for k, v in x["extra_info"].items() if k not in {"tools_kwargs", "need_tools_kwargs"}})
                      == canon({k: v for k, v in y["extra_info"].items() if k not in {"tools_kwargs", "need_tools_kwargs"}})
                      for x, y in zip(a, b))
        tools = all(("tools_kwargs" not in x["extra_info"]) and x["extra_info"]["need_tools_kwargs"] is False
                    and y["extra_info"]["need_tools_kwargs"] is True and "python_tool" in y["extra_info"]["tools_kwargs"]
                    for x, y in zip(a, b))
        sysp = all(x["messages"][0]["content"] == bpv.NEUTRAL_PROMPT for x in a + b)
        ok = rest_same and ei_rest and tools and sysp
        print(f"check3 neutral pair {stem} s1: identical except tool attachment={rest_same and ei_rest} "
              f"tools-only-in-neutral-tool={tools} neutral-system-prompt={sysp} {'OK' if ok else 'FAIL'}")
        if not ok:
            FAIL.append(f"check3 neutral {stem}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3"]
    if "1" in which:
        check1()
    if "2" in which:
        check2()
    if "3" in which:
        check3()
    print("R1_BUILD_CHECKS", "PASS" if not FAIL else f"FAIL {FAIL}")
    sys.exit(1 if FAIL else 0)
