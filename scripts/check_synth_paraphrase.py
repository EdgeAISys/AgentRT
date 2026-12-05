#!/usr/bin/env python3
"""Coverage and correctness of the exact-computation parser on paraphrased requests.

For every synthetic plan in the three mixed-workload draws (180 plans, 8 classes), render
the request in the generator's wording and in every template of a paraphrase bank, run
the parser, execute the program it synthesizes, and compare with the plan's answer. Also
report whether the admission gate would have let the request reach the parser at all
(the runtime consults the parser only for admitted requests), and how often the parser
fires on Math500 problems, where it must not.

    python3 scripts/check_synth_paraphrase.py --bank dev        # development bank
    python3 scripts/check_synth_paraphrase.py --bank heldout    # frozen-parser measurement
    python3 scripts/check_synth_paraphrase.py --bank original   # the 10 pre-registered cases

Not a benchmark. A coverage probe whose result belongs next to the coverage claim.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from edgepte.policies.tool_synthesizer import synthesize_python_tool_code  # noqa: E402
from edgepte.policies.tool_gate import decide_tool_gate  # noqa: E402
from build_mixed_workload import synthetic_plan, render_generator  # noqa: E402
import paraphrase_bank as bank  # noqa: E402

GATE_MODEL = os.path.join(ROOT, "configs", "edgepte_tool_gate_math500_n200.json")


def run_code(code: str) -> str | None:
    out = io.StringIO()
    ns = {"__name__": "__synth__"}  # one namespace: the runtime executes the payload as a script
    try:
        with contextlib.redirect_stdout(out):
            exec(code, ns, ns)
    except Exception:
        return None
    lines = [l.strip() for l in out.getvalue().splitlines() if l.strip()]
    return lines[-1] if lines else None


def admitted(text: str) -> bool:
    """Would the runtime consult the parser? The gate admits, or the parser itself fires
    (the deterministic override of the design section, applied in build_policy_variants)."""
    f = decide_tool_gate(text, model_path=GATE_MODEL)
    return bool(f.get("enable_tool")) or synthesize_python_tool_code(text) is not None


def plans_from_draws(draws=("1", "2", "3")):
    for s in draws:
        path = os.path.join(ROOT, "data", f"e2_mixed_n200_r0p30_s{s}.json")
        for it in json.load(open(path, encoding="utf-8")):
            if it.get("data_source") == "synthetic_python_heavy":
                plan = synthetic_plan(int(it["synthetic_id"]))
                assert render_generator(plan) == it["messages"][1]["content"], it["synthetic_id"]
                yield s, it["synthetic_id"], plan


def evaluate(text: str, kind: str, answer: str):
    synth = synthesize_python_tool_code(text)
    if synth is None:
        return "miss", None
    if synth.kind != kind:
        return "wrong_kind", synth.kind
    got = run_code(synth.code)
    return ("correct" if got == answer else "wrong_answer"), got


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", choices=["dev", "heldout", "original", "generator", "llm"], default="dev")
    ap.add_argument("--llm-file", default=os.path.join(ROOT, "data", "llm_paraphrases_mixed.json"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.bank == "llm":
        rows = json.load(open(args.llm_file, encoding="utf-8"))
        tally = defaultdict(lambda: defaultdict(int))
        for r in rows:
            for p in r.get("paraphrases", []):
                if not p.get("valid"):
                    continue
                status, got = evaluate(p["text"], r["kind"], r["answer"])
                adm = admitted(p["text"])
                tally[r["kind"]][status] += 1; tally[r["kind"]]["n"] += 1; tally[r["kind"]]["admitted"] += adm
                if args.verbose or status != "correct" or not adm:
                    print(f"{status:13s} gate={'y' if adm else 'N'} {r['kind']:24s} {p['text'][:100]!r}")
        _report(tally, f"model-written paraphrases ({os.path.basename(args.llm_file)}, valid only)")
        return

    if args.bank == "original":
        rows = [(kind, text, ans) for kind, text, ans in bank.ORIGINAL_PROBE_PARAPHRASES]
        tally = defaultdict(lambda: defaultdict(int))
        for kind, text, ans in rows:
            status, got = evaluate(text, kind, ans)
            tally[kind][status] += 1
            tally[kind]["admitted"] += admitted(text)
            tally[kind]["n"] += 1
            if args.verbose or status != "correct":
                print(f"{status:13s} gate={'y' if admitted(text) else 'N'} {kind:24s} {text[:80]}")
        _report(tally, "original probe paraphrases (pre-registered)")
        return

    templates = {"dev": bank.DEV, "heldout": bank.HELDOUT}.get(args.bank)
    tally = defaultdict(lambda: defaultdict(int))
    per_template = defaultdict(lambda: defaultdict(int))
    for draw, sid, plan in plans_from_draws():
        kind, ans = plan["kind"], plan["answer"]
        renders = [("generator", render_generator(plan))]
        if templates:
            if kind not in templates:
                continue
            renders = [(f"t{i}", bank.render(plan, templates, i)) for i in range(len(templates[kind]))]
        for label, text in renders:
            status, got = evaluate(text, kind, ans)
            tally[kind][status] += 1
            tally[kind]["n"] += 1
            adm = admitted(text)
            tally[kind]["admitted"] += adm
            per_template[(kind, label)][status] += 1
            per_template[(kind, label)]["admitted"] += adm
            per_template[(kind, label)]["n"] += 1
            if args.verbose or status != "correct" or not adm:
                print(f"{status:13s} gate={'y' if adm else 'N'} {kind:24s} {label:10s} {text[:90]}")
    _report(tally, f"bank={args.bank}")
    if templates:
        print("\nper template (correct/n, admitted/n):")
        for (kind, label), c in sorted(per_template.items()):
            print(f"  {kind:24s} {label:4s} {c['correct']:3d}/{c['n']:<3d} adm {c['admitted']:3d}/{c['n']}")

    # False positives: the parser must not fire on Math500 problems.
    fp = 0
    math = json.load(open(os.path.join(ROOT, "data", "math500.json"), encoding="utf-8"))
    for it in math:
        text = it.get("problem") or "\n".join(m.get("content", "") for m in it.get("messages", []) if m.get("role") == "user")
        if synthesize_python_tool_code(text) is not None:
            fp += 1
            if args.verbose:
                print("FALSE POSITIVE:", text[:100])
    print(f"\nMath500 false positives: {fp}/{len(math)}")


def _report(tally, title):
    print(f"\n=== {title} ===")
    print(f"{'class':24s} {'n':>4s} {'correct':>8s} {'miss':>5s} {'wrong':>6s} {'admitted':>9s}")
    tot = defaultdict(int)
    for kind, c in sorted(tally.items()):
        wrong = c["wrong_kind"] + c["wrong_answer"]
        print(f"{kind:24s} {c['n']:4d} {c['correct']:8d} {c['miss']:5d} {wrong:6d} {c['admitted']:9d}")
        for k in ("n", "correct", "miss", "wrong_kind", "wrong_answer", "admitted"):
            tot[k] += c[k]
    wrong = tot["wrong_kind"] + tot["wrong_answer"]
    print(f"{'TOTAL':24s} {tot['n']:4d} {tot['correct']:8d} {tot['miss']:5d} {wrong:6d} {tot['admitted']:9d}")
    if tot["n"]:
        print(f"coverage (correct) {tot['correct']/tot['n']:.1%}   admitted {tot['admitted']/tot['n']:.1%}")


if __name__ == "__main__":
    main()
