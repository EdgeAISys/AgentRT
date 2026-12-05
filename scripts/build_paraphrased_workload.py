#!/usr/bin/env python3
"""Re-render a measured workload in paraphrased wording, changing nothing else.

Mixed workload: every synthetic request is re-rendered from its plan (recovered from
``synthetic_id``) with a template drawn deterministically from a paraphrase bank; the
Math500 half, the ordering, the parameters and the answers are untouched, so a run on
the output differs from the original run only in the surface form of the 60 synthetic
requests. File/log workload: the question before the fenced artifact is re-rendered;
the artifact and the answer are untouched.

    python3 scripts/build_paraphrased_workload.py mixed  --bank heldout --seed 1 --output data/e2p_mixed_n200_r0p30_s1.json
    python3 scripts/build_paraphrased_workload.py filelog --bank heldout --output data/agentrt_fileqa_n100_s20260519_paraphrased.json

Each rewritten item records ``paraphrase_bank`` and ``paraphrase_template`` so a result
row can be traced to the wording it was served in.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_mixed_workload import synthetic_plan, render_generator  # noqa: E402
import paraphrase_bank as mixed_bank  # noqa: E402
import paraphrase_bank_filelog as filelog_bank  # noqa: E402


def rewrite_mixed(items, bank_name: str, rng: random.Random, llm=None):
    bank = {"dev": mixed_bank.DEV, "heldout": mixed_bank.HELDOUT, "llm": mixed_bank.HELDOUT}[bank_name]
    out, n, fallback = [], 0, 0
    for it in items:
        it = copy.deepcopy(it)
        if it.get("data_source") == "synthetic_python_heavy":
            plan = synthetic_plan(int(it["synthetic_id"]))
            assert render_generator(plan) == it["messages"][1]["content"], it["synthetic_id"]
            assert plan["answer"] == it["reward_model"]["ground_truth"]
            choices = (llm or {}).get(int(it["synthetic_id"]), []) if bank_name == "llm" else []
            if choices:
                it["messages"][1]["content"] = choices[0]
                it["paraphrase_bank"] = "llm"
                it["paraphrase_template"] = 0
            else:
                t = rng.randrange(len(bank[plan["kind"]]))
                it["messages"][1]["content"] = mixed_bank.render(plan, bank, t)
                it["paraphrase_bank"] = "heldout" if bank_name == "llm" else bank_name
                it["paraphrase_template"] = t
                fallback += bank_name == "llm"
            n += 1
        out.append(it)
    if bank_name == "llm":
        print(f"  model-written paraphrase unavailable for {fallback} requests; held-out template used")
    return out, n


def rewrite_filelog(items, bank_name: str, rng: random.Random):
    bank = {"dev": filelog_bank.DEV, "heldout": filelog_bank.HELDOUT}[bank_name]
    out, n = [], 0
    for it in items:
        it = copy.deepcopy(it)
        cat = it["category"]
        question, artifact = filelog_bank.split_item(it["messages"][1]["content"])
        params = filelog_bank.params_from_generator(cat, question)
        t = rng.randrange(len(bank[cat]))
        it["messages"][1]["content"] = filelog_bank.render(cat, params, artifact, bank, t)
        it["paraphrase_bank"] = bank_name
        it["paraphrase_template"] = t
        n += 1
        out.append(it)
    return out, n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workload", choices=["mixed", "filelog"])
    ap.add_argument("--bank", choices=["dev", "heldout", "llm"], default="heldout")
    ap.add_argument("--llm-file", default=os.path.join(ROOT, "data", "llm_paraphrases_mixed.json"))
    ap.add_argument("--seed", type=int, default=1, help="mixed: which e2 draw; also the template RNG seed")
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if args.workload == "mixed":
        src = args.input or os.path.join(ROOT, "data", f"e2_mixed_n200_r0p30_s{args.seed}.json")
    else:
        src = args.input or os.path.join(ROOT, "data", "agentrt_fileqa_n100_s20260519.json")
    items = json.load(open(src, encoding="utf-8"))
    rng = random.Random(0xA11CE ^ args.seed)
    if args.workload == "mixed":
        llm = None
        if args.bank == "llm":
            llm = {int(r["id"]): [p["text"] for p in r.get("paraphrases", []) if p.get("valid")]
                   for r in json.load(open(args.llm_file, encoding="utf-8"))}
        out, n = rewrite_mixed(items, args.bank, rng, llm)
    else:
        if args.bank == "llm":
            raise SystemExit("filelog: model-written paraphrases are probed, not run end to end")
        out, n = rewrite_filelog(items, args.bank, rng)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    os.replace(args.output + ".tmp", args.output)
    print(f"{args.output}: {len(out)} rows, {n} re-rendered from bank={args.bank} (source {os.path.basename(src)})")


if __name__ == "__main__":
    main()
