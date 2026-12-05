#!/usr/bin/env python3
"""Model-written paraphrases of the exact-computation and file/log requests.

A third source of wording, written by neither the workload generator nor the parser's
authors: the served model (the same Qwen2.5-7B-Instruct the experiments use) rewrites
each request under instructions to keep every number, matrix, fraction and name intact
and to change only the words, structure and notation. Rewrites are validated
mechanically (all integer literals of two or more digits preserved with multiplicity,
no new integer of four or more digits, no fenced block) and the invalid ones are kept in
the file, marked, for audit.

    OPENAI_BASE_URL=http://127.0.0.1:8040/v1 OPENAI_MODEL=Qwen2.5-7B-Instruct \\
      python3 scripts/gen_llm_paraphrases.py mixed   --out data/llm_paraphrases_mixed.json
      python3 scripts/gen_llm_paraphrases.py filelog --out data/llm_paraphrases_filelog.json

Output: a list of {source, id, kind, original, answer, params, paraphrases:[{text, valid, reason}]}.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_mixed_workload import synthetic_plan, render_generator  # noqa: E402
import paraphrase_bank_filelog as flb  # noqa: E402

SYSTEM = (
    "You rewrite requests in different words. Rules: keep every number, matrix, fraction, "
    "identifier and symbol exactly as given, with the same values; change only the wording, "
    "the sentence structure and the notation style (plain text, LaTeX or Unicode math are all "
    "fine); do not solve the request, do not add hints, examples or explanations; output only "
    "the rewritten request, nothing else."
)


def chat(text: str, n: int, temperature: float) -> list[str]:
    base = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8040/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "Qwen2.5-7B-Instruct")
    body = {"model": model, "n": n, "temperature": temperature, "max_tokens": 400,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": "Rewrite this request:\n\n" + text}]}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "EMPTY")})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.load(r)
    return [c["message"]["content"].strip() for c in out["choices"]]


def ints(s: str) -> list[str]:
    return sorted(x for x in re.findall(r"\d+", s) if len(x) >= 2)


def validate_mixed(original: str, para: str) -> tuple[bool, str]:
    if "```" in para:
        return False, "fenced block"
    if ints(original) != ints(para):
        big_new = [x for x in re.findall(r"\d+", para) if len(x) >= 4 and x not in re.findall(r"\d+", original)]
        return False, "integer literals changed" + (f" (new: {big_new[:3]})" if big_new else "")
    if len(para) > 4 * len(original) + 200:
        return False, "too long"
    return True, ""


def validate_filelog(params: dict, para: str) -> tuple[bool, str]:
    if "```" in para:
        return False, "fenced block"
    for k, v in params.items():
        if not re.search(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", para):
            return False, f"{k} {v!r} missing"
    if len(para) > 600:
        return False, "too long"
    return True, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workload", choices=["mixed", "filelog"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    jobs = []
    if args.workload == "mixed":
        for s in ("1", "2", "3"):
            for it in json.load(open(os.path.join(ROOT, "data", f"e2_mixed_n200_r0p30_s{s}.json"), encoding="utf-8")):
                if it.get("data_source") != "synthetic_python_heavy":
                    continue
                plan = synthetic_plan(int(it["synthetic_id"]))
                text = render_generator(plan)
                assert text == it["messages"][1]["content"]
                jobs.append({"source": f"e2_s{s}", "id": it["synthetic_id"], "kind": plan["kind"],
                             "original": text, "answer": plan["answer"], "params": {}})
    else:
        for i, it in enumerate(json.load(open(os.path.join(ROOT, "data", "agentrt_fileqa_n100_s20260519.json"), encoding="utf-8"))):
            q, art = flb.split_item(it["messages"][1]["content"])
            params = flb.params_from_generator(it["category"], q)
            jobs.append({"source": "fileqa", "id": i, "kind": it["category"], "original": q,
                         "answer": str(it["reward_model"]["ground_truth"]), "params": params})

    def work(j):
        try:
            outs = chat(j["original"], args.k, args.temperature)
        except Exception as e:  # keep going; record the failure
            outs, err = [], str(e)
            j["paraphrases"] = []
            j["error"] = err
            return j
        paras = []
        for o in outs:
            ok, why = (validate_mixed(j["original"], o) if args.workload == "mixed"
                       else validate_filelog(j["params"], o))
            paras.append({"text": o, "valid": ok, "reason": why})
        j["paraphrases"] = paras
        return j

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        rows = list(ex.map(work, jobs))
    valid = sum(p["valid"] for r in rows for p in r.get("paraphrases", []))
    total = sum(len(r.get("paraphrases", [])) for r in rows)
    with open(args.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(f"{args.out}: {len(rows)} requests, {total} paraphrases, {valid} valid "
          f"({valid / max(total, 1):.0%}); {sum(1 for r in rows if r.get('error'))} request errors")


if __name__ == "__main__":
    main()
