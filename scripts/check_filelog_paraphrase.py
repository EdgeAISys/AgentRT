#!/usr/bin/env python3
"""Coverage and correctness of the file/log adapter on paraphrased requests.

For every request of the file/log workload, keep the artifact and the answer, re-render
the question with every template of a paraphrase bank, run the adapter, and compare its
boxed answer with the ground truth. The generator wording is the regression baseline.

    python3 scripts/check_filelog_paraphrase.py --bank generator|dev|heldout
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from edgepte.runtime.file_log_adapter import execute_file_log_query, infer_category  # noqa: E402
import paraphrase_bank_filelog as bank  # noqa: E402

WORKLOAD = os.path.join(ROOT, "data", "agentrt_fileqa_n100_s20260519.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", choices=["generator", "dev", "heldout", "llm"], default="dev")
    ap.add_argument("--workload", default=WORKLOAD)
    ap.add_argument("--llm-file", default=os.path.join(ROOT, "data", "llm_paraphrases_filelog.json"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    templates = {"dev": bank.DEV, "heldout": bank.HELDOUT}.get(args.bank)
    items = json.load(open(args.workload, encoding="utf-8"))
    llm = None
    if args.bank == "llm":
        llm = {r["id"]: [p["text"] for p in r.get("paraphrases", []) if p.get("valid")]
               for r in json.load(open(args.llm_file, encoding="utf-8"))}
    tally = defaultdict(lambda: defaultdict(int))
    per_t = defaultdict(lambda: defaultdict(int))
    for it in items:
        cat, truth = it["category"], str(it["reward_model"]["ground_truth"])
        problem = it["messages"][1]["content"]
        question, artifact = bank.split_item(problem)
        renders = [("generator", problem)]
        if llm is not None:
            renders = [(f"llm{i}", t + "\n\n" + artifact) for i, t in enumerate(llm.get(items.index(it), []))]
        elif templates:
            if cat not in templates:
                continue
            params = bank.params_from_generator(cat, question)
            renders = [(f"t{i}", bank.render(cat, params, artifact, templates, i)) for i in range(len(templates[cat]))]
        for label, text in renders:
            got_cat = infer_category(text)
            r = execute_file_log_query("", text)
            if got_cat != cat:
                status = "wrong_category"
            elif not r.ok:
                status = "miss"
            elif r.stdout == f"\\boxed{{{truth}}}":
                status = "correct"
            else:
                status = "wrong_answer"
            tally[cat][status] += 1; tally[cat]["n"] += 1
            per_t[(cat, label)][status] += 1; per_t[(cat, label)]["n"] += 1
            if args.verbose or status != "correct":
                print(f"{status:14s} {cat:18s} {label:9s} {r.error[:60]!s:60s} | {question[:70] if label=='generator' else text.split(chr(10))[0][:70]}")
    print(f"\n=== bank={args.bank} ===")
    print(f"{'class':18s} {'n':>4s} {'correct':>8s} {'miss':>5s} {'wrong':>6s}")
    tot = defaultdict(int)
    for cat, c in sorted(tally.items()):
        wrong = c["wrong_category"] + c["wrong_answer"]
        print(f"{cat:18s} {c['n']:4d} {c['correct']:8d} {c['miss']:5d} {wrong:6d}")
        for k in ("n", "correct", "miss", "wrong_category", "wrong_answer"):
            tot[k] += c[k]
    print(f"{'TOTAL':18s} {tot['n']:4d} {tot['correct']:8d} {tot['miss']:5d} {tot['wrong_category']+tot['wrong_answer']:6d}")
    if tot["n"]:
        print(f"coverage (correct) {tot['correct']/tot['n']:.1%}")
    if templates:
        print("\nper template:")
        for (cat, label), c in sorted(per_t.items()):
            print(f"  {cat:18s} {label:4s} {c['correct']:3d}/{c['n']}")


if __name__ == "__main__":
    main()
