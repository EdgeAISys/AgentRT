#!/usr/bin/env python3
"""Paired statistics for the late-stage December runs (stages T, E2, E4, M).

Sections
  T   Qwen2.5-7B: component ablation (both wordings), direct / relay / pre-executed routes,
      model-written wording (draws 1-3)
  E2  load sweep at concurrency 16/32/64/128 (generator wording, draw 1)
  E4  DeepMind Mathematics, computation modules (ext_dmmathc, n=300, draws 1-3)
  M   other served models: matched-instruction control, corrected Self-Debugging, no-tool
      anchors, Qwen2.5-1.5B, and the Qwen2.5-7B rows of tab:families / tab:headroom

Run selection for the Qwen2.5-7B main-table arms is make_r1_tables.december_plan (never
re-decided here). Every other run has exactly one configuration on disk; the script resolves
it through _run_paths.eval_results, which refuses an ambiguous match.

Every run must have exactly n rows, n distinct requests equal to the workload file, the
expected model directory, and exactly one row for its variant in the energy CSV; anything
else stops the script. Statistics are those of analyze_paired_requests (cluster bootstrap by
distinct request, 10,000 resamples, seed 0; exact McNemar on the first occurrence; Holm) and
make_r1_text_numbers.tci (mean and 95% Student-t half-width over draws).

    .venv312/bin/python scripts/make_r1_late_numbers.py

Writes analysis_output/late_numbers.md and
analysis_output/late_numbers.json. Reads results/, data/, scripts/ only.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import json
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze_paired_requests as P  # noqa: E402
import make_r1_tables as M  # noqa: E402
import make_r1_text_numbers as T  # noqa: E402
from _run_paths import eval_results  # noqa: E402
from summarize_latency_cdf import percentile  # noqa: E402

RES = os.path.join(ROOT, "results")
NOTES = os.environ.get("AGENTRT_ANALYSIS_OUT", os.path.join(ROOT, "analysis_output"))
MD_PATH = os.path.join(NOTES, "late_numbers.md")
JSON_PATH = os.path.join(NOTES, "late_numbers.json")
OURS = M.OURS
tci = T.tci
CAP = T.CAP

MODEL_DIRS = [("r1-llama31-8b", "Llama-3.1-8B-Instruct"), ("llama31-8b", "Llama-3.1-8B-Instruct"),
              ("r1-qwen38-27b", "Qwen3.8-27B"), ("qwen38-27b", "Qwen3.8-27B"),
              ("r1-mistral-7b", "Mistral-7B-Instruct-v0.3"), ("mistral-7b", "Mistral-7B-Instruct-v0.3"),
              ("r1-qwen3-8b", "Qwen3-8B"), ("qwen3-8b", "Qwen3-8B"),
              ("r1-qwen25-32b", "Qwen2.5-32B-Instruct"), ("qwen25-32b", "Qwen2.5-32B-Instruct"),
              ("r1-gen-1p5b", "Qwen2.5-1.5B-Instruct"), ("gen-1p5b", "Qwen2.5-1.5B-Instruct")]


def model_dir(prefix):
    for k, v in MODEL_DIRS:
        if prefix == k or prefix.startswith(k + "-"):
            return v
    return "Qwen2.5-7B-Instruct"


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
_SRC = {}


def sources(stem, draw, n):
    ck = (stem, draw, n)
    if ck not in _SRC:
        items = json.load(open(os.path.join(ROOT, "data", f"{stem}_n{n}_r0p30_s{draw}.json"), encoding="utf-8"))
        d = {P.key(i.get("messages")): i.get("data_source") for i in items}
        if len(d) != n:
            raise SystemExit(f"data/{stem}_n{n}_r0p30_s{draw}.json: {len(d)} distinct requests, expected {n}")
        if stem.startswith("e2") and set(d.values()) - {"math500", "synthetic_python_heavy"}:
            raise SystemExit(f"{stem} draw {draw}: unexpected data_source {set(d.values())}")
        _SRC[ck] = d
    return _SRC[ck]


_MANIFEST = None
_RUNS = {}
LOADED = []        # every run this script read, for the run list in the output


class Run:
    pass


def load_run(prefix, variant, draw, stem="e2_mixed", n=200, energy_required=True):
    """One run, all checks hard. A missing run raises (eval_results without optional).
    energy_required=False is used for exactly one September reference run (gen-1p5b-unforced, accuracy
    only), which has no energy file on disk; its J/solved is reported as missing."""
    global _MANIFEST
    draw = str(draw)
    ck = (prefix, variant, draw, stem, n)
    if ck in _RUNS:
        return _RUNS[ck]
    path = eval_results(variant, draw, prefix, n=n, root=RES, stem=stem)
    if os.path.basename(os.path.dirname(path)) != model_dir(prefix):
        raise SystemExit(f"{path}: model directory is not {model_dir(prefix)}")
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if len(rows) != n:
        raise SystemExit(f"{path}: {len(rows)} rows, expected {n}")
    rec = P.load(draw, variant, prefix, stem, n)
    src = sources(stem, draw, n)
    if set(rec) != set(src):
        raise SystemExit(f"{path}: request set differs from data/{stem}_n{n}_r0p30_s{draw}.json")
    if any(rec[k]["src"] != src[k] for k in rec):
        raise SystemExit(f"{path}: data_source in log differs from workload file")
    ep = os.path.join(RES, "policy_variants", f"{prefix}-s{draw}_hardware_energy_n{n}.csv")
    if not os.path.exists(ep):
        if energy_required:
            raise SystemExit(f"MISSING ENERGY FILE {ep}")
        e = None
    else:
        erows = [r for r in csv.DictReader(open(ep)) if r["variant"] == variant]
        if len(erows) != 1:
            raise SystemExit(f"{ep}: {len(erows)} rows for variant {variant}, expected exactly 1")
        e = erows[0]
    manifest = None
    if prefix.startswith("r1"):
        if _MANIFEST is None:
            _MANIFEST = M.manifest_status()
        ms = _MANIFEST.get((f"{prefix}-s{draw}", variant, draw), [])
        if sum(1 for m in ms if m[0] == "ok") > 1:
            raise SystemExit(f"DUPLICATE: manifest lists more than one ok run for {prefix}-s{draw} {variant}")
        manifest = [m[0] for m in ms]
    r = Run()
    r.prefix, r.variant, r.draw, r.stem, r.n, r.path = prefix, variant, draw, stem, n, os.path.relpath(path, ROOT)
    r.rec, r.order = rec, list(rec)
    r.raw = {P.key(x.get("messages")): x for x in rows}
    r.src = src
    r.energy = ({"energy_j": float(e["energy_j"]), "duration_s": float(e["duration_s"]), "avg_power_w": float(e["avg_power_w"])}
                if e is not None else None)
    r.solved = sum(v["ok"] for v in rec.values())
    r.neg = [k for k in r.order if src[k] == "math500"]
    r.pos = [k for k in r.order if src[k] != "math500"]
    r.neg_solved = sum(rec[k]["ok"] for k in r.neg)
    r.pos_solved = sum(rec[k]["ok"] for k in r.pos)
    r.tool_calls = sum(v["tool_calls"] for v in rec.values())
    r.manifest = manifest
    r.errors = sum(1 for x in rows if x.get("error"))
    _RUNS[ck] = r
    LOADED.append({"prefix": prefix, "variant": variant, "draw": draw, "stem": stem, "n": n, "path": r.path,
                   "rows": n, "solved": r.solved, "energy_j": r.energy["energy_j"] if r.energy else None, "manifest": manifest,
                   "error_rows": r.errors})
    return r


def jps(r):
    return r.energy["energy_j"] / r.solved if (r.solved and r.energy) else None


# --------------------------------------------------------------------------------------
# Summaries and paired tests
# --------------------------------------------------------------------------------------
def summary(runs, split=True):
    """runs: list of Run (one per draw)."""
    out = {"draws": [r.draw for r in runs], "prefixes": [r.prefix for r in runs],
           "solved_per_draw": [r.solved for r in runs], "n_per_draw": [r.n for r in runs],
           "acc": tci([r.solved / r.n for r in runs]),
           "solved": sum(r.solved for r in runs), "n": sum(r.n for r in runs),
           "j_per_solved": tci([jps(r) for r in runs]) if all(r.solved for r in runs) else None,
           "j_per_solved_per_draw": [jps(r) for r in runs],
           "energy_j_per_draw": [r.energy["energy_j"] for r in runs],
           "pooled_j_per_solved": sum(r.energy["energy_j"] for r in runs) / max(1, sum(r.solved for r in runs)),
           "j_per_request": tci([r.energy["energy_j"] / r.n for r in runs]),
           "calls_per_request": tci([r.tool_calls / r.n for r in runs]),
           "calls_per_draw": [r.tool_calls for r in runs]}
    if split:
        out.update({"neg": tci([r.neg_solved / len(r.neg) for r in runs]) if all(r.neg for r in runs) else None,
                    "pos": tci([r.pos_solved / len(r.pos) for r in runs]) if all(r.pos for r in runs) else None,
                    "neg_solved": sum(r.neg_solved for r in runs), "neg_n": sum(len(r.neg) for r in runs),
                    "pos_solved": sum(r.pos_solved for r in runs), "pos_n": sum(len(r.pos) for r in runs),
                    "neg_solved_per_draw": [r.neg_solved for r in runs], "pos_solved_per_draw": [r.pos_solved for r in runs]})
    return out


def paired(A, B, subset="all", ref="A"):
    """A minus B (lists of Run, same draws), pooled over draws; clusters = distinct requests.
    Iteration follows the reference run's file order, as make_r1_tables.paired_between does."""
    pairs = []
    for a, b in zip(A, B):
        if a.draw != b.draw or a.stem != b.stem:
            raise SystemExit(f"paired: draw/stem mismatch {a.prefix} {a.draw} vs {b.prefix} {b.draw}")
        if set(a.rec) != set(b.rec):
            raise SystemExit(f"paired: request sets differ {a.path} vs {b.path}")
        refr = a if ref == "A" else b
        for k in refr.order:
            if subset != "all" and P.subset_of(a.src[k]) != subset:
                continue
            pairs.append((k, a.rec[k]["ok"], b.rec[k]["ok"]))
    r = P.paired(pairs)
    r["draws"] = [a.draw for a in A]
    r["a_solved"] = sum(int(x[1]) for x in pairs)
    r["b_solved"] = sum(int(x[2]) for x in pairs)
    return r


def paired3(A, B, ref="A"):
    return {s: paired(A, B, s, ref) for s in ("all", "math500", "exact")}


def holm(d, keys, sub="all"):
    hp = P.holm([d[k][sub]["p"] if sub else d[k]["p"] for k in keys])
    for k, h in zip(keys, hp):
        (d[k][sub] if sub else d[k])["holm_p"] = h


def savings(a, b):
    """1 - J/solved(a)/J/solved(b), mean of draws and pooled, in percent."""
    return {"mean_of_draws": 100 * (1 - a["j_per_solved"][0] / b["j_per_solved"][0]),
            "pooled": 100 * (1 - a["pooled_j_per_solved"] / b["pooled_j_per_solved"]),
            "a_mean": a["j_per_solved"][0], "b_mean": b["j_per_solved"][0],
            "a_pooled": a["pooled_j_per_solved"], "b_pooled": b["pooled_j_per_solved"]}


def routing(o):
    """AgentRT run: runtime answers (takeover), exposed by the gate, withheld; by subset."""
    c = collections.Counter()
    for q, r in o.rec.items():
        sub = P.subset_of(o.src[q])
        g = "takeover" if r["takeover"] else ("exposed" if P.exposed(r) else "withheld")
        c[(g, sub)] += 1
        c[(g + "_ok", sub)] += r["ok"]
    return {f"{g}_{s}": c[(g, s)] for g in ("takeover", "takeover_ok", "exposed", "exposed_ok", "withheld", "withheld_ok")
            for s in ("math500", "exact")}


def ceiling_vs(never, arm):
    """Observation 2 against one exposed arm (make_r1_text_numbers.ceiling, per arm)."""
    n = never.n
    s0 = never.solved
    R = sum(1 for q in never.rec if arm.rec[q]["ok"] and not never.rec[q]["ok"])
    K = sum(1 for q in never.rec if never.rec[q]["ok"] and not arm.rec[q]["ok"])
    return {"n": n, "S0": s0, "R": R, "K": K, "arm_solved": arm.solved, "ceiling": (s0 + R) / n, "headroom": K / n}


def headroom_row(nv, best, ours):
    """make_headroom_table.py logic: per draw ceiling (S0+R)/n and headroom K/n against `best`,
    margin = AgentRT accuracy minus best, J/request means of never / best / AgentRT."""
    per = [ceiling_vs(a, b) for a, b in zip(nv, best)]
    return {"draws": [r.draw for r in nv], "per_draw": per,
            "headroom_min": min(p["headroom"] for p in per), "headroom_max": max(p["headroom"] for p in per),
            "ceiling_mean": st.mean(p["ceiling"] for p in per),
            "margin_points": 100 * st.mean(o.solved / o.n - b.solved / b.n for o, b in zip(ours, best)),
            "margin_per_draw": [100 * (o.solved - b.solved) / o.n for o, b in zip(ours, best)],
            "j_per_request": {"never": st.mean(r.energy["energy_j"] / r.n for r in nv),
                              "baseline": st.mean(r.energy["energy_j"] / r.n for r in best),
                              "agentrt": st.mean(r.energy["energy_j"] / r.n for r in ours)},
            "prefixes": {"never": nv[0].prefix, "baseline": [b.prefix for b in best], "agentrt": ours[0].prefix}}


def combined_row(r):
    """The run's row in results/policy_variants/<prefix>-s<d>_<stem>..._combined.tsv (the file
    make_paper_tables.failures read for the September ablation table)."""
    p = os.path.join(RES, "policy_variants", f"{r.prefix}-s{r.draw}_{r.stem}_n{r.n}_r0p30_s{r.draw}_n{r.n}_combined.tsv")
    if not os.path.exists(p):
        raise SystemExit(f"MISSING combined TSV {p}")
    rows = [x for x in csv.DictReader(open(p), delimiter="\t") if x["variant"] == r.variant]
    if len(rows) != 1:
        raise SystemExit(f"{p}: {len(rows)} rows for {r.variant}")
    return rows[0]


def samples_empty(r):
    import glob
    hits = glob.glob(os.path.join(ROOT, os.path.dirname(os.path.dirname(r.path)), "samples_*.csv"))
    if len(hits) != 1:
        raise SystemExit(f"{r.path}: expected one samples csv, found {len(hits)}")
    rows = list(csv.DictReader(open(hits[0])))
    if len(rows) != r.n:
        raise SystemExit(f"{hits[0]}: {len(rows)} rows")
    return int(sum(float(x["empty_stdout"] or 0) for x in rows))


# ======================================================================================
# T. Stage T (Qwen2.5-7B)
# ======================================================================================
def T1_facts():
    return {
        "variants": {
            "edgepte-learned-gate": "admission gate (learned, configs/edgepte_tool_gate_math500_n200.json) + runtime-owned route; "
                                    "no linter/payload repair, no empty-stdout repair, budget disabled (EDGEPTE_BUDGET_ENABLED=0), no output truncation",
            "edgepte-learned-runtime": "same gate and route + payload repair (EDGEPTE_LINTER_MODE=repair, EDGEPTE_EMPTY_STDOUT_REPAIR=1) "
                                       "+ turn budget (EDGEPTE_BUDGET_ENABLED=1, soft_fallback, 1 tool turn / 1 tool call); no truncation",
            OURS: "same as edgepte-learned-runtime + output truncation (stdout 512 chars / 20 lines, stderr 1024 / 40, head_tail)",
        },
        "variant_sources": [
            "scripts/build_policy_variants.py:404-433 GATED_VARIANTS / LEARNED_GATED_VARIANTS contain all three; the gate and route "
            "(build_item 842-946, choose_route_policy 574-662) do not depend on the -runtime / -soft-truncate suffix",
            "scripts/build_policy_variants.py:844-855 learned gate model (default configs/edgepte_tool_gate_math500_n200.json); 869-871 parser override of the gate",
            "scripts/run_policy_variants_5090.sh:83-93 defaults: linter off, empty-stdout repair 0, budget 0, max tool turns/calls 1, no truncation",
            "scripts/run_policy_variants_5090.sh:95-98 lint-repair*|edgepte-runtime*|edgepte-learned-runtime*: linter repair + empty-stdout repair",
            "scripts/run_policy_variants_5090.sh:103-106 budget-soft-fallback|edgepte-runtime*|edgepte-learned-runtime*: budget enabled, soft_fallback",
            "scripts/run_policy_variants_5090.sh:107-112 *truncate*: stdout 512/20, stderr 1024/40",
            "edgepte/runtime/budget.py:29 budget enforced only when EDGEPTE_BUDGET_ENABLED=1; tools/python_tool.py:41-56,272-273,306-313 repair and truncation switches",
        ],
        "prefixes": {
            "-direct": "AGENTRT_TEMPLATE_PREEXEC=1 AGENTRT_PREEXEC_DIRECT_ANSWER=1: runtime executes the parsed payload and returns \\boxed{stdout} itself, no model call "
                       "(scripts/chain_r1_spark2.sh:13, chain_r1_topup_spark2.sh:20,27; build_policy_variants.py:642-643 route, 900-920 direct answer)",
            "-relay": "no extra env (AGENTRT_TEMPLATE_SYNTH default 1, AGENTRT_TEMPLATE_PREEXEC default 0): route tool-forced-template, the schema is exposed and the "
                      "model must call python_tool with the synthesized code given in the system prompt, then copy stdout "
                      "(chain_r1_topup_spark2.sh:33; build_policy_variants.py:600-601, 644-645, 436-447)",
            "-preexec": "AGENTRT_TEMPLATE_PREEXEC=1 only: runtime executes the payload, puts stdout and the required \\boxed line in the system prompt, no schema; "
                        "the model copies it under the 768-token cap (chain_r1_topup_spark2.sh:21,29; build_policy_variants.py:486-500, 946)",
            "-notmpl": "AGENTRT_TEMPLATE_SYNTH=0 (and preexec off): no runtime-owned route; parsed requests fall through to the gate tiers and the model writes the call "
                       "(chain_r1_spark2.sh:16,67; build_policy_variants.py:600, 646-662)",
            "ablate-direct": "r1-ablate-direct / r1p-ablate-direct ran both ablation variants with the -direct env (chain_r1_topup_spark2.sh:25-28, chain_r1_topup_spark1.sh:20-25)",
        },
    }


def T2_ablation():
    out = {}
    for wording, p in (("generator", "r1"), ("held-out", "r1p")):
        stem = M.WORDING_STEM[wording]
        plan = M.december_plan(wording)
        D = ["1", "2", "3", "4", "5"]
        rows = {"gate_only": [load_run(f"{p}-ablate-direct", "edgepte-learned-gate", d, stem) for d in D],
                "runtime": [load_run(f"{p}-ablate-direct", "edgepte-learned-runtime", d, stem) for d in D],
                "full": [load_run(plan["ours"]["prefix"][d], OURS, d, stem) for d in D]}
        res = {"stem": stem, "rows": {}, "paired": {}}
        for k, runs in rows.items():
            s = summary(runs)
            tsv = [combined_row(r) for r in runs]
            s["empty_obs_per_draw_tsv"] = [int(float(x["empty_stdout"])) for x in tsv]
            s["empty_obs_per_draw_samples"] = [samples_empty(r) for r in runs]
            if s["empty_obs_per_draw_tsv"] != s["empty_obs_per_draw_samples"]:
                raise SystemExit(f"{wording} {k}: empty_stdout differs between combined TSV and samples csv")
            s["empty_obs_total"] = sum(s["empty_obs_per_draw_tsv"])
            s["empty_obs_mean"] = st.mean(s["empty_obs_per_draw_tsv"])
            s["calls_per_request_tsv"] = tci([float(x["tool_calls_per_sample"]) for x in tsv])
            for key_ in ("edgepte_linter_repaired", "edgepte_empty_stdout_repaired", "edgepte_budget_interventions", "stdout_truncated"):
                s[key_ + "_per_draw"] = [int(float(x[key_])) for x in tsv]
            res["rows"][k] = s
        res["paired"]["runtime_minus_gate_only"] = paired3(rows["runtime"], rows["gate_only"])
        res["paired"]["full_minus_runtime"] = paired3(rows["full"], rows["runtime"])
        res["paired"]["full_minus_gate_only"] = paired3(rows["full"], rows["gate_only"])
        out[wording] = res
    return out


_CODE_LINE = re.compile(r"exact JSON arguments object:\n(\{.*?\})\n3\. Do not modify", re.S)
_TRUNC = re.compile(r"\[truncated \d+ chars\]")


def last_assistant_text(row):
    asst = [m for m in row.get("messages") or [] if m.get("role") == "assistant"]
    return str(asst[-1].get("content") or "") if asst else ""


def relay_analysis(runs):
    per = {}
    for r in runs:
        c = collections.Counter()
        fails = collections.Counter()
        examples = []
        for q in r.order:
            row = r.raw[q]
            inp = row["input"]
            gd = inp.get("gate_decision")
            ok = r.rec[q]["ok"]
            if gd != "tool-forced-template":
                c[("other_route", r.src[q])] += 1
                if not ok:
                    fails[f"not_template_route:{r.src[q]}"] += 1
                continue
            c[("template", r.src[q])] += 1
            m = _CODE_LINE.search(str(row["messages"][0].get("content") or ""))
            if not m:
                raise SystemExit(f"{r.path}: template route without the payload line")
            code0 = json.loads(m.group(1))["code"]
            calls = [tc for x in row["messages"] if x.get("role") == "assistant" for tc in (x.get("tool_calls") or [])]
            if not calls:
                status = "no_call"
            else:
                try:
                    code1 = json.loads(calls[0]["function"]["arguments"]).get("code")
                except Exception:
                    code1 = None
                if code1 is None:
                    status = "unparsable_args"
                elif code1 == code0:
                    status = "identical"
                elif re.sub(r"\s+", "", code1) == re.sub(r"\s+", "", code0):
                    status = "whitespace_only"
                else:
                    status = "changed"
            c[("script", status, r.src[q])] += 1
            if not ok:
                tool_msgs = [str(x.get("content") or "") for x in row["messages"] if x.get("role") == "tool"]
                if "maximum context length" in str(row.get("error") or ""):
                    why = "context_over_4096_error"
                elif status in ("no_call", "unparsable_args"):
                    why = "no_executed_call"
                elif status == "changed":
                    why = "script_changed"
                elif any(_TRUNC.search(t) for t in tool_msgs):
                    why = "stdout_truncated_by_output_guard"
                else:
                    why = "copy_error_or_other"
                fails[f"template:{why}"] += 1
                examples.append(f"draw {r.draw} {inp.get('agentrt_synth_kind')}: {why}")
        per[r.draw] = {"template_synthetic": c[("template", "synthetic_python_heavy")], "template_math500": c[("template", "math500")],
                       "scripts": {f"{s}_{'exact' if src != 'math500' else 'math500'}": c[("script", s, src)]
                                   for s in ("identical", "whitespace_only", "changed", "no_call", "unparsable_args")
                                   for src in ("synthetic_python_heavy", "math500")},
                       "failed": dict(fails), "failed_total": r.n - r.solved, "examples": examples}
    tot = collections.Counter()
    for v in per.values():
        for k, x in v["scripts"].items():
            tot[k] += x
        tot["template_synthetic"] += v["template_synthetic"]
        tot["template_math500"] += v["template_math500"]
        for k, x in v["failed"].items():
            tot["failed:" + k] += x
    return {"per_draw": per, "total": dict(tot)}


def preexec_analysis(runs):
    tok = T.tokenizer()
    per = {}
    for r in runs:
        fails = collections.Counter()
        c = collections.Counter()
        examples = []
        for q in r.order:
            row = r.raw[q]
            inp = row["input"]
            gd = inp.get("gate_decision")
            ok = r.rec[q]["ok"]
            c[(gd, r.src[q])] += 1
            if gd != "tool-preexec-template":
                if not ok:
                    fails[f"not_preexec_route:{gd}:{r.src[q]}"] += 1
                continue
            if ok:
                continue
            stdout = str(inp.get("agentrt_preexec_stdout") or "")
            need = stdout if stdout.startswith("\\boxed{") else "\\boxed{" + stdout + "}"
            text = last_assistant_text(row)
            ntok = len(tok.encode(text, add_special_tokens=False))
            err = str(row.get("error") or "")
            if "maximum context length" in err:
                why = "prompt_over_4096_context_no_answer"
            elif err:
                why = "request_error"
            elif need in text:
                why = "exact_copy_scored_wrong"
            elif ntok >= CAP - 8:
                why = "cut_at_768_token_cap"
            else:
                why = "wrong_copy"
            fails[f"preexec:{why}"] += 1
            examples.append({"draw": r.draw, "kind": inp.get("agentrt_synth_kind"), "src": r.src[q], "why": why,
                             "stdout_chars": len(stdout), "answer_tokens": ntok,
                             "stdout_equals_ground_truth": stdout.strip() == str(((inp.get("reward_model") or {}).get("ground_truth")) or "").strip()})
        per[r.draw] = {"routes": {f"{g}|{s}": v for (g, s), v in sorted(c.items())}, "failed": dict(fails),
                       "failed_total": r.n - r.solved, "preexec_failures": examples}
    return per


def T3_routes():
    plan = M.december_plan("generator")
    D = ["1", "2", "3", "4", "5"]
    direct = [load_run(plan["ours"]["prefix"][d], OURS, d) for d in D]
    relay = [load_run("r1-7b-relay", OURS, d) for d in D]
    pre = [load_run("r1-7b-preexec", OURS, d) for d in D]
    return {"rows": {"direct": summary(direct), "relay": summary(relay), "preexec": summary(pre)},
            "paired": {"relay_minus_direct": paired3(relay, direct), "preexec_minus_direct": paired3(pre, direct)},
            "relay_failures": relay_analysis(relay), "preexec_failures": preexec_analysis(pre),
            "direct_routing": {r.draw: routing(r) for r in direct}}


T4_ARMS = [("never", "r1l-7b", "no-tool"), ("always", "r1l-7b", "tool-forced"), ("react", "r1l-7b", "react"),
           ("selfdebug", "r1l-7b", "self-debug"), ("unforced", "r1l-sjson-unforced", "strict-json"),
           ("ours", "r1l-7b-direct", OURS)]


def T4_modelwritten():
    D = ["1", "2", "3"]
    runs = {k: [load_run(p, v, d, "e2l_mixed") for d in D] for k, p, v in T4_ARMS}
    rows = {k: summary(v) for k, v in runs.items()}
    base = [k for k, _, _ in T4_ARMS if k != "ours"]
    om = {b: paired3(runs["ours"], runs[b]) for b in base}
    holm(om, base, "all")
    strongest = max(base, key=lambda k: rows[k]["solved"])
    rt = {}
    for o, nv in zip(runs["ours"], runs["never"]):
        x = routing(o)
        rt[o.draw] = x
    ties = [k for k in base if rows[k]["solved"] == rows[strongest]["solved"]]
    return {"rows": rows, "ours_minus": om, "strongest_baseline": strongest, "strongest_ties": ties,
            "strongest_rule": "largest pooled solved count over draws 1-3 among the five baselines",
            "saving_vs_strongest": savings(rows["ours"], rows[strongest]),
            "saving_vs_each": {b: savings(rows["ours"], rows[b]) for b in base},
            "routing": rt}


# ======================================================================================
# E2. Load sweep
# ======================================================================================
LOAD_C = [16, 32, 64, 128]
LOAD_ARMS = [("never", "", "no-tool"), ("always", "", "tool-forced"),
             ("unforced", "-sjson-unforced", "strict-json"), ("ours", "-direct", OURS)]


def serving_times(r):
    return [r.rec[q]["llm_s"] + r.rec[q]["tool_s"] for q in r.order]


def latency_csv(prefix, variant):
    p = os.path.join(RES, "policy_variants", f"{prefix}-s1_latency_n200.csv")
    if not os.path.exists(p):
        return None
    rows = [x for x in csv.DictReader(open(p)) if x["variant"] == variant]
    return rows[0] if len(rows) == 1 else None


def gamma_split(nv, ex):
    g_all, by = [], collections.defaultdict(list)
    partial = 0
    for q in nv.order:
        g = ex.rec[q]["llm_s"] - nv.rec[q]["llm_s"]
        dd = int(ex.rec[q]["ok"]) - int(nv.rec[q]["ok"])
        partial += nv.rec[q]["failed"] + ex.rec[q]["failed"]
        g_all.append(g)
        by[{1: "rescued", 0: "unchanged", -1: "broken"}[dd]].append(g)

    def s(xs):
        if not xs:
            return {"n": 0}
        return {"n": len(xs), "mean_s": st.mean(xs), "median_s": st.median(xs),
                "cheaper": sum(1 for x in xs if x <= 0), "cheaper_share": sum(1 for x in xs if x <= 0) / len(xs)}
    return {"all": s(g_all), **{k: s(by[k]) for k in ("rescued", "unchanged", "broken")}, "partial_time_records": partial}


def E2_load():
    out = {"per_c": {}, "throughput_ratio": {}, "gamma": {}, "vs_main_c32": {}}
    runs = {}
    for c in LOAD_C:
        out["per_c"][c] = {}
        for k, mid, v in LOAD_ARMS:
            pre = f"r1load-c{c}{mid}"
            r = load_run(pre, v, "1")
            runs[(c, k)] = r
            t = serving_times(r)
            lc = latency_csv(pre, v)
            if lc is not None and abs(float(lc["mean_s"]) - st.mean(t)) > 1e-3:
                raise SystemExit(f"{pre} {v}: latency csv mean {lc['mean_s']} differs from jsonl {st.mean(t)}")
            e = r.energy
            out["per_c"][c][k] = {"prefix": pre, "solved": r.solved, "n": r.n, "acc": r.solved / r.n,
                                  "energy_j": e["energy_j"], "j_per_solved": jps(r), "j_per_request": e["energy_j"] / r.n,
                                  "duration_s": e["duration_s"], "throughput_rps": r.n / e["duration_s"],
                                  "avg_power_w": e["avg_power_w"], "serve_mean_s": st.mean(t), "serve_median_s": percentile(t, 50),
                                  "serve_p95_s": percentile(t, 95), "latency_csv_checked": lc is not None}
    for k, _, _ in LOAD_ARMS:
        out["throughput_ratio"][k] = {f"{a}->{b}": out["per_c"][b][k]["throughput_rps"] / out["per_c"][a][k]["throughput_rps"]
                                      for a, b in zip(LOAD_C, LOAD_C[1:])}
    for c in LOAD_C:
        out["gamma"][c] = {k: gamma_split(runs[(c, "never")], runs[(c, k)]) for k in ("always", "unforced", "ours")}
    plan = M.december_plan("generator")
    main = {"never": load_run(plan["never"]["prefix"]["1"], "no-tool", "1"),
            "always": load_run(plan["always"]["prefix"]["1"], "tool-forced", "1"),
            "unforced": load_run(plan["unforced"]["prefix"]["1"], "strict-json", "1"),
            "ours": load_run(plan["ours"]["prefix"]["1"], OURS, "1")}
    for k, m in main.items():
        l = runs[(32, k)]
        out["vs_main_c32"][k] = {"main_prefix": m.prefix, "load_prefix": l.prefix, "main_solved": m.solved, "c32_solved": l.solved,
                                 "c32_right_main_wrong": sum(1 for q in m.order if l.rec[q]["ok"] and not m.rec[q]["ok"]),
                                 "main_right_c32_wrong": sum(1 for q in m.order if m.rec[q]["ok"] and not l.rec[q]["ok"]),
                                 "main_j_per_solved": jps(m), "c32_j_per_solved": jps(l),
                                 "main_duration_s": m.energy["duration_s"], "c32_duration_s": l.energy["duration_s"],
                                 "main_avg_power_w": m.energy["avg_power_w"], "c32_avg_power_w": l.energy["avg_power_w"]}
    out["config"] = {
        "main_default": "PTE_MAX_CONCURRENT=32 and vLLM --max-num-seqs 32: scripts/r1_chain_lib.sh:40 (set_profile, every December profile), "
                        "scripts/spark_env.sh:34 (default 32), scripts/start_vllm_spark.sh:48,131 (max-num-seqs default 32); "
                        "the evaluator turns it into an asyncio.Semaphore (evaluator/base_evaluator.py:1012) via scripts/run_policy_variants_5090.sh:139 "
                        "(whose own fallback, line 22, is 1 but is always overridden on the Sparks). main.tex:318 states 32 concurrent requests.",
        "load_sweep": "profile qwen7b-load (scripts/r1_chain_lib.sh:42): VLLM_MAX_NUM_SEQS=128 for every concurrency level; "
                      "PTE_MAX_CONCURRENT=c per run (scripts/chain_r1_spark2.sh:103-113). So c=32 differs from the main runs in max-num-seqs (128 vs 32).",
        "gamma_definition": "make_r1_text_numbers.quadrants: gamma = total_llm_inference_seconds of the arm minus that of never-expose for the same request "
                            "(time_stats.summary, partial_summary when the summary is missing); 'cheaper' = gamma <= 0. Tool time is not included.",
    }
    return out


# ======================================================================================
# E4. DeepMind Mathematics, computation modules
# ======================================================================================
E4_ARMS = [("never", "r1x-dmmathc-7b", "no-tool"), ("always", "r1x-dmmathc-7b", "tool-forced"),
           ("unforced", "r1x-dmmathc-7b-sjson-unforced", "strict-json"),
           ("pf_unforced", "r1x-dmmathc-7b-pf-sjson-unforced", "strict-json"),
           ("ours", "r1x-dmmathc-7b-direct", OURS)]


def malformed(r):
    """make_r1_text_numbers.classify on the failed requests of one run."""
    c = collections.Counter()
    for q in r.order:
        if r.rec[q]["ok"]:
            continue
        cls, cause = T.classify(r.raw[q])
        c[cls] += 1
        if cause:
            c["unparsed:" + cause] += 1
    return dict(c)


def E4_dmmath():
    D = ["1", "2", "3"]
    stem, n = "ext_dmmathc", 300
    runs = {k: [load_run(p, v, d, stem, n) for d in D] for k, p, v in E4_ARMS}
    rows = {k: summary(v, split=False) for k, v in runs.items()}
    pr = {}
    for b in ("never", "always", "unforced", "pf_unforced"):
        pr[f"ours_minus_{b}"] = paired(runs["ours"], runs[b])
    pr["pf_unforced_minus_unforced"] = paired(runs["pf_unforced"], runs["unforced"])
    pr["unforced_minus_never"] = paired(runs["unforced"], runs["never"], ref="B")
    pr["always_minus_never"] = paired(runs["always"], runs["never"], ref="B")
    mod = lambda src: src.split(":", 1)[1]  # noqa: E731
    take = collections.defaultdict(lambda: [0, 0])
    pf_take = collections.defaultdict(lambda: [0, 0])
    expo = collections.defaultdict(lambda: [0, 0, 0])      # exposed, rescued, broken
    grp = collections.Counter()
    per_mod = collections.defaultdict(lambda: collections.Counter())
    per_draw_route = {}
    for i, d in enumerate(D):
        o, nv, pf = runs["ours"][i], runs["never"][i], runs["pf_unforced"][i]
        c = collections.Counter()
        for q in o.order:
            m = mod(o.src[q])
            if o.rec[q]["takeover"]:
                take[m][0] += 1
                take[m][1] += o.rec[q]["ok"]
                g = "takeover"
            elif P.exposed(o.rec[q]):
                expo[m][0] += 1
                expo[m][1] += (o.rec[q]["ok"] and not nv.rec[q]["ok"])
                expo[m][2] += (nv.rec[q]["ok"] and not o.rec[q]["ok"])
                g = "exposed"
            else:
                g = "withheld"
            c[g] += 1
            c[g + "_ok"] += o.rec[q]["ok"]
            c[g + "_never_ok"] += nv.rec[q]["ok"]
            if pf.rec[q]["takeover"]:
                pf_take[m][0] += 1
                pf_take[m][1] += pf.rec[q]["ok"]
            for k in rows:
                per_mod[m][k] += runs[k][i].rec[q]["ok"]
            per_mod[m]["n"] += 1
        per_draw_route[d] = dict(c)
        pf_set = {q for q in pf.order if pf.rec[q]["takeover"]}
        o_set = {q for q in o.order if o.rec[q]["takeover"]}
        per_draw_route[d]["pf_takeover"] = len(pf_set)
        per_draw_route[d]["pf_takeover_same_set"] = pf_set == o_set
        for g in ("takeover", "exposed", "withheld"):
            grp[g] += c[g]
            grp[g + "_ok"] += c[g + "_ok"]
            grp[g + "_never_ok"] += c[g + "_never_ok"]
    ceil = {}
    for i, d in enumerate(D):
        nv = runs["never"][i]
        ceil[d] = {k: ceiling_vs(nv, runs[k][i]) for k in ("always", "unforced", "pf_unforced")}
        ceil[d]["ours_solved"] = runs["ours"][i].solved
        ceil[d]["ours_rescued"] = sum(1 for q in nv.order if runs["ours"][i].rec[q]["ok"] and not nv.rec[q]["ok"])
        ceil[d]["ours_broken"] = sum(1 for q in nv.order if nv.rec[q]["ok"] and not runs["ours"][i].rec[q]["ok"])
    # overlap with the September DeepMind workload (ext_dmmath, 56 modules)
    sep_q = set()
    sep_mods = set()
    for d in D:
        items = json.load(open(os.path.join(ROOT, "data", f"ext_dmmath_n300_r0p30_s{d}.json"), encoding="utf-8"))
        sep_q |= {P.key(i.get("messages")) for i in items}
        sep_mods |= {i.get("data_source") for i in items}
    ov = {}
    for d in D:
        keys = set(sources(stem, d, n))
        ov[d] = {"requests_also_in_september_draws_1_3": len(keys & sep_q)}
    dec_mods = sorted({mod(s) for d in D for s in sources(stem, d, n).values()})
    return {"rows": rows, "paired": pr,
            "workload": {"builder": "scripts/build_external_workloads.py:95-124 build_dmmath_compute (selection by module name: "
                                    "every arithmetic__* and numbers__* module of DeepMind Mathematics v1.0 interpolate split; "
                                    "n=300 split evenly over modules, remainder to rng.sample(names, rem); per-module rng.sample of questions; "
                                    "rng = random.Random(seed), seed = draw (1,2,3) via --seed, experiment log); main 286-301",
                         "modules": dec_mods, "n_modules": len(dec_mods),
                         "september_modules_covered": sum(1 for m in dec_mods if f"dmmath:{m}" in sep_mods),
                         "overlap": ov,
                         "note": "Same raw files and the same Random(seed) seeds 1-3 as the September ext_dmmath draws, but a different module list and "
                                 "allocation, so the random streams differ; overlap counted on the user text."},
            "takeover_by_module": {m: {"answered": v[0], "correct": v[1]} for m, v in sorted(take.items())},
            "pf_takeover_by_module": {m: {"answered": v[0], "correct": v[1]} for m, v in sorted(pf_take.items())},
            "exposed_by_module": {m: {"exposed": v[0], "rescued_vs_never": v[1], "broken_vs_never": v[2]} for m, v in sorted(expo.items())},
            "route_totals": dict(grp), "route_per_draw": per_draw_route, "ceiling": ceil,
            "per_module": {m: dict(v) for m, v in sorted(per_mod.items())},
            "malformed": {k: {d: malformed(r) for d, r in zip(D, runs[k])} for k in ("always", "unforced", "pf_unforced")},
            "malformed_note": "No September script measures the single-quoted counts of main.tex 'End-to-end evaluation on external benchmarks' "
                              "(searched scripts/ for single-quote/malformed logic: only make_r1_text_numbers.unparsed_cause, written for the "
                              "December matched-instruction control). Counts here use make_r1_text_numbers.classify on the failed requests; "
                              "this is that December definition, not a reproduction of the September 356/486."}


# ======================================================================================
# M. Other models
# ======================================================================================
FAM = [("llama31-8b", "Llama-3.1-8B"), ("qwen38-27b", "Qwen3.8-27B"), ("mistral-7b", "Mistral-7B-v0.3"),
       ("qwen3-8b", "Qwen3-8B"), ("qwen25-32b", "Qwen2.5-32B")]
SEPT_EXPOSING = [("always", "tool-forced", ""), ("react", "react", ""), ("selfdebug", "self-debug", ""),
                 ("forced", "strict-json-guided", ""), ("unforced", "strict-json", "-sjson-unforced")]


class Adapter:
    """Minimal stand-in for make_r1_text_numbers.Wording so neutral_behaviour can run on any model."""
    def __init__(self, runs):
        self.runs = runs

    def raw(self, k, d):
        return self.runs[k][d].raw

    def rec(self, k, d):
        return self.runs[k][d].rec

    def src(self, d):
        return next(iter(self.runs.values()))[d].src


def raw_json_calls(runs_visible):
    """Math500 requests of the visible arm whose last assistant text holds a python_tool call as plain
    JSON that the engine did not parse (Llama's llama3_json format; classify() looks only for <tool_call>)."""
    c = 0
    for r in runs_visible:
        for q in r.neg:
            row = r.raw[q]
            asst = [m for m in row.get("messages") or [] if m.get("role") == "assistant"]
            if any(m.get("tool_calls") for m in asst):
                continue
            if any('"python_tool"' in str(m.get("content") or "") for m in asst):
                c += 1
    return c


def M1_neutral():
    out = {}
    for tag, label in (("llama31-8b", "Llama-3.1-8B"), ("qwen38-27b", "Qwen3.8-27B")):
        D = ["1", "2", "3"]
        hid = [load_run(f"r1-{tag}", "neutral-no-tool", d) for d in D]
        vis = [load_run(f"r1-{tag}", "neutral-tool", d) for d in D]
        W = Adapter({"neutral_hidden": {r.draw: r for r in hid}, "neutral_visible": {r.draw: r for r in vis}})
        beh = T.neutral_behaviour(W, D)
        out[tag] = {"label": label, "hidden": summary(hid), "visible": summary(vis),
                    "visible_minus_hidden": paired3(vis, hid, ref="B"), "behaviour_math500": beh,
                    "raw_json_unparsed_calls_math500": raw_json_calls(vis)}
    return out


def sept_family(tag, draws=("1", "2", "3")):
    runs = {"never": [load_run(tag, "no-tool", d) for d in draws],
            "ours": [load_run(f"{tag}-direct", OURS, d) for d in draws]}
    for k, v, mid in SEPT_EXPOSING:
        runs[k] = [load_run(f"{tag}{mid}", v, d) for d in draws]
    return runs


def M2_selfdebug():
    out = {}
    D = ["1", "2", "3"]
    for tag, label in FAM:
        sep = sept_family(tag)
        dec = [load_run(f"r1-{tag}", "self-debug", d) for d in D]
        means = {k: st.mean(r.solved / r.n for r in sep[k]) for k, _, _ in SEPT_EXPOSING}
        others = {k: v for k, v in means.items() if k != "selfdebug"}
        best_other = max(others, key=others.get)
        dec_mean = st.mean(r.solved / r.n for r in dec)
        res = {"label": label, "december": summary(dec), "september": summary(sep["selfdebug"]),
               "dec_minus_sep": paired3(dec, sep["selfdebug"], ref="B"),
               "september_exposing_means": means, "strongest_september_exposing": max(means, key=means.get),
               "strongest_other_september": best_other, "december_selfdebug_mean": dec_mean,
               "december_selfdebug_is_strongest": dec_mean > others[best_other],
               "december_selfdebug_ties_strongest": dec_mean == others[best_other],
               "september_agentrt_mean": st.mean(r.solved / r.n for r in sep["ours"])}
        if tag == "mistral-7b":
            cand = {**{k: sep[k] for k in others}, "selfdebug_dec": dec}
            cm = {k: st.mean(r.solved / r.n for r in v) for k, v in cand.items()}
            best = max(cm, key=cm.get)
            res["headroom_recomputed"] = {
                "candidates_mean_acc": cm, "strongest": best,
                "row_with_strongest": headroom_row(sep["never"], cand[best], sep["ours"]),
                "row_with_december_selfdebug": headroom_row(sep["never"], dec, sep["ours"]),
                "regression_september_selfdebug": headroom_row(sep["never"], sep["selfdebug"], sep["ours"]),
                "pairing": "never-expose = September mistral-7b no-tool draws 1-3; AgentRT = September mistral-7b-direct draws 1-3; "
                           "baseline = December r1-mistral-7b self-debug draws 1-3 (or the September arm named). Paired by user text within each draw. "
                           "Energy: never and AgentRT from September energy files, December Self-Debugging from the December file."}
        out[tag] = res
    return out


def M3_anchor():
    out = {}
    for tag, label in FAM + [("gen-1p5b", "Qwen2.5-1.5B")]:
        dec = load_run(f"r1-{tag}", "no-tool", "1")
        sep = load_run(tag, "no-tool", "1")
        out[tag] = {"label": label, "dec_solved": dec.solved, "sep_solved": sep.solved,
                    "dec_right_sep_wrong": sum(1 for q in dec.order if dec.rec[q]["ok"] and not sep.rec[q]["ok"]),
                    "sep_right_dec_wrong": sum(1 for q in dec.order if sep.rec[q]["ok"] and not dec.rec[q]["ok"]),
                    "dec_j_per_solved": jps(dec), "sep_j_per_solved": jps(sep),
                    "dec_energy_j": dec.energy["energy_j"], "sep_energy_j": sep.energy["energy_j"],
                    "dec_avg_power_w": dec.energy["avg_power_w"], "sep_avg_power_w": sep.energy["avg_power_w"]}
    return out


def M4_small():
    sept_vars = ["no-tool", "tool-forced", "react", "tool-optional-fewshot", "self-debug", "confidence-gate", "self-route",
                 "strict-json-guided", "prunetir", OURS]
    sep = {v: load_run("gen-1p5b", v, "1") for v in sept_vars}
    sep["strict-json"] = load_run("gen-1p5b-unforced", "strict-json", "1", energy_required=False)
    dec = {v: load_run("r1-gen-1p5b", v, "1") for v in ("no-tool", "tool-optional-fewshot", "self-debug")}
    base = [v for v in sep if v not in ("no-tool", OURS)]
    best = max(base, key=lambda v: sep[v].solved)
    return {"september": {v: {"solved": r.solved, "acc": r.solved / r.n, "j_per_solved": jps(r), "prefix": r.prefix} for v, r in sep.items()},
            "december": {v: {"solved": r.solved, "acc": r.solved / r.n, "j_per_solved": jps(r), "prefix": r.prefix} for v, r in dec.items()},
            "september_strongest_baseline": best, "september_strongest_acc": sep[best].solved / sep[best].n,
            "dec_minus_sep": {v: paired3([dec[v]], [sep[v]], ref="B") for v in dec},
            "s6_quoted": {"agentrt": 0.550, "strongest_baseline": 0.410, "never": 0.340, "forced_schema": 0.160, "unforced_schema": 0.290}}


def M5_qwen7b():
    plan = M.december_plan("generator")
    D = ["1", "2", "3", "4", "5"]

    def arm(k, v):
        return [load_run(plan[k]["prefix"][d], v, d) for d in D]
    runs = {k: arm(k, plan[k]["variant"]) for k in ("never", "always", "react", "selfdebug", "forced", "unforced", "ours", "noroute")}
    runs["relay"] = [load_run("r1-7b-relay", OURS, d) for d in D]
    runs["preexec"] = [load_run("r1-7b-preexec", OURS, d) for d in D]
    exposing = ["always", "react", "selfdebug", "forced", "unforced"]
    means = {k: st.mean(r.solved / r.n for r in runs[k]) for k in exposing}
    best = max(means, key=means.get)
    rows = {k: summary(runs[k]) for k in runs}
    damage = tci([100 * (a.neg_solved / len(a.neg) - b.neg_solved / len(b.neg)) for a, b in zip(runs["never"], runs["always"])])
    return {"rows": rows, "exposing_means": means, "strongest_exposing": best,
            "prefix_used": {k: [r.prefix for r in v] for k, v in runs.items()},
            "headroom": headroom_row(runs["never"], runs[best], runs["ours"]),
            "always_minus_never_math500_paired": paired(runs["always"], runs["never"], "math500", ref="B"),
            "never_minus_always_math500_per_draw_mean": damage,
            "headroom_regression_september": headroom_row(sept_family_7b("never"), sept_family_7b("unforced"), sept_family_7b("ours"))}


def sept_family_7b(k):
    D = ["1", "2", "3"]
    if k == "never":
        return [load_run("e2-7b", "no-tool", d) for d in D]
    if k == "unforced":
        return [load_run("sjson-unforced", "strict-json", d) for d in D]
    return [load_run("e2-7b-direct", OURS, d) for d in D]


# ======================================================================================
# Output
# ======================================================================================
def pm(x, p=3):
    if x is None:
        return "–"
    m, h = x
    return f"{m:.{p}f} ± {h:.{p}f}" if h else f"{m:.{p}f}"


def fx(x, p=1):
    return "cannot recompute (no energy file)" if x is None else f"{x:.{p}f}"


def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def dstr(r):
    return (f"{r['diff']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}], net {r['num']:+d}/{r['n']}, wins/losses {r['wins']}/{r['losses']}, "
            f"p {pstr(r['p'])}" + (f", Holm p {pstr(r['holm_p'])}" if "holm_p" in r else ""))


def row_line(name, s, split=True):
    cells = [name, pm(s["acc"]), f"{s['solved']}/{s['n']}"]
    if split:
        cells += [pm(s.get("neg")), pm(s.get("pos")), f"{s['neg_solved']}/{s['neg_n']}", f"{s['pos_solved']}/{s['pos_n']}"]
    cells += [pm(s["j_per_solved"], 1), f"{s['pooled_j_per_solved']:.1f}", pm(s["calls_per_request"]),
              ", ".join(map(str, s["solved_per_draw"]))]
    return "| " + " | ".join(cells) + " |"


HDR_SPLIT = ("| arm | accuracy | solved/total | Math500 | exact-computation | Math500 solved | exact-computation solved | J/solved | J/solved pooled | calls per request | solved per draw |",
             "|---|---|---|---|---|---|---|---|---|---|---|")
HDR_NOSPLIT = ("| arm | accuracy | solved/total | J/solved | J/solved pooled | calls per request | solved per draw |", "|---|---|---|---|---|---|---|")


def write_md(R):
    L = ["# R1 late-stage numbers (T, E2, E4, M)", "",
         f"- Generated at: {dt.datetime.now():%Y-%m-%d %H:%M:%S}. Generated by `scripts/make_r1_late_numbers.py`; do not edit by hand.",
         "- Accuracy and J/solved are written as \"mean ± 95% t-interval half-width\", computed over draws (`make_r1_text_numbers.tci`). J/solved pooled = sum of energy over draws / sum of solved over draws.",
         "- Paired differences are in points, computed from raw counts. The interval is a cluster bootstrap resampling distinct requests, 10000 times, seed 0. p is the exact McNemar test on first occurrences.",
         "- Every run was checked: row count equals n, the request set equals the workload file, the model directory is right, and the energy file has exactly one row for this variant. Any failure raises an error and stops.", ""]
    # ---------------- T1
    t1 = R["T1"]
    L += ["## T1 Three AgentRT variants and four prefixes", "", "| variant | components on |", "|---|---|"]
    L += [f"| `{k}` | {v} |" for k, v in t1["variants"].items()]
    L += ["", "Sources:"] + [f"- {s}" for s in t1["variant_sources"]] + ["", "| prefix | difference |", "|---|---|"]
    L += [f"| `{k}` | {v} |" for k, v in t1["prefixes"].items()]
    L += ["", "Note: the three variants have exactly the same admission gate and routing; they differ only in the runtime execution guards. All three ablation variants carry the -direct environment variable, so requests the parser can handle are answered directly by the runtime.", ""]
    # ---------------- T2
    L += ["## T2 Component ablation (5 draws)", ""]
    names = {"gate_only": "admission + runtime route only (edgepte-learned-gate)",
             "runtime": "+ turn budget and payload repair (edgepte-learned-runtime)", "full": "+ output guard (full AgentRT)"}
    for w, res in R["T2"].items():
        L += [f"### {w} wording (`{res['stem']}`)", "", *HDR_SPLIT]
        for k, s in res["rows"].items():
            L.append(row_line(names[k], s))
        L += ["", "| arm | empty tool output (per draw, empty_stdout in the combined TSV, consistent with the samples csv) | total | mean per draw | calls per request (TSV) | repair triggered | budget intervention | stdout truncated |", "|---|---|---|---|---|---|---|---|"]
        for k, s in res["rows"].items():
            L.append(f"| {names[k]} | {', '.join(map(str, s['empty_obs_per_draw_tsv']))} | {s['empty_obs_total']} | {s['empty_obs_mean']:.1f} | "
                     f"{pm(s['calls_per_request_tsv'])} | {sum(s['edgepte_linter_repaired_per_draw']) + sum(s['edgepte_empty_stdout_repaired_per_draw'])} | "
                     f"{sum(s['edgepte_budget_interventions_per_draw'])} | {sum(s['stdout_truncated_per_draw'])} |")
        L += ["", "Paired differences (5 draws pooled):", ""]
        for k, d in res["paired"].items():
            for sub in ("all", "math500", "exact"):
                L.append(f"- {k}, {sub}: {dstr(d[sub])}")
        L.append("")
    L += ["Empty tool output is defined as in the September tab:ablation: `make_paper_tables.py` reads the `empty_stdout` column of the combined TSV, and the table shows the mean over draws. "
          "Calls per request here use the number of tool calls in the jsonl turn_record (same as `make_r1_tables`), and the TSV `tool_calls_per_sample` is listed separately (the September table used that one).", ""]
    # ---------------- T3
    t3 = R["T3"]
    L += ["## T3 Runtime direct answer, model relays script, model copies result (generator wording, 5 draws)", "", *HDR_SPLIT]
    for k, nm in (("direct", "AgentRT (runtime answers, r1-7b-direct)"), ("relay", "model relays payload (r1-7b-relay)"),
                  ("preexec", "model copies result (r1-7b-preexec)")):
        L.append(row_line(nm, t3["rows"][k]))
    L += ["", "Paired differences:"]
    for k, d in t3["paired"].items():
        for sub in ("all", "math500", "exact"):
            L.append(f"- {k}, {sub}: {dstr(d[sub])}")
    rl = t3["relay_failures"]
    L += ["", "### Relay route (relay), request by request", "",
          "Script comparison: the code synthesized by the runtime in the system prompt is compared character by character with the code string in the model's first python_tool call.",
          "", "| draw | exact-computation via template | Math500 via template | identical | whitespace only | changed | no call | arguments unparsable | failures | failure reason |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d, v in rl["per_draw"].items():
        s = v["scripts"]
        L.append(f"| {d} | {v['template_synthetic']} | {v['template_math500']} | {s['identical_exact']}+{s['identical_math500']} | "
                 f"{s['whitespace_only_exact']}+{s['whitespace_only_math500']} | {s['changed_exact']}+{s['changed_math500']} | "
                 f"{s['no_call_exact']}+{s['no_call_math500']} | {s['unparsable_args_exact']}+{s['unparsable_args_math500']} | {v['failed_total']} | "
                 + "; ".join(f"{k} {x}" for k, x in sorted(v["failed"].items())) + " |")
    tt = rl["total"]
    L += ["", f"Total: exact-computation via template {tt.get('template_synthetic', 0)} requests (Math500 {tt.get('template_math500', 0)} requests). "
          f"Among exact-computation, the model copied identically in {tt.get('identical_exact', 0)} requests, whitespace only in {tt.get('whitespace_only_exact', 0)} requests, changed the code in {tt.get('changed_exact', 0)} requests, "
          f"and made no call in {tt.get('no_call_exact', 0)} requests. Cell format is \"exact-computation+Math500\".",
          "Failure reasons: script_changed = the model changed the code; stdout_truncated_by_output_guard = code unchanged, but output exceeded 512 characters and was truncated by the output guard, so the model could not answer fully; "
          "copy_error_or_other = code unchanged, output not truncated, answer still wrong; not_template_route = requests not on the template route (mainly Math500).", ""]
    L += ["### Copy-result route (preexec), request by request", "", "| draw | failures | failure reason |", "|---|---|---|"]
    for d, v in t3["preexec_failures"].items():
        L.append(f"| {d} | {v['failed_total']} | " + "; ".join(f"{k} {x}" for k, x in sorted(v["failed"].items())) + " |")
    L += ["", "Requests answered wrongly on the preexec route:"]
    any_ = False
    for d, v in t3["preexec_failures"].items():
        for e in v["preexec_failures"]:
            any_ = True
            L.append(f"- draw {d}, {e['kind']} ({e['src']}): {e['why']}; stdout {e['stdout_chars']} characters, model answer {e['answer_tokens']} tokens; "
                     f"runtime output equals ground truth: {e['stdout_equals_ground_truth']}")
    if not any_:
        L.append("- None.")
    L += ["", "Reason rules: request fails with maximum context length (the system prompt holds two copies of the numbers, stdout and the required answer line, and with the 768 generation cap this exceeds the 4096 context, so the server rejects it and gives no answer) → prompt_over_4096_context_no_answer; answer contains the required \\boxed line → exact_copy_scored_wrong; answer token count ≥ 760 (768 cap minus 8, same as `make_r1_text_numbers.decode_stats`) → cut_at_768_token_cap; otherwise → wrong_copy.", ""]
    # ---------------- T4
    t4 = R["T4"]
    nm4 = {"never": "Never expose", "always": "Always expose", "react": "ReAct", "selfdebug": "Self-Debugging",
           "unforced": "Schema-constrained, unforced", "ours": "AgentRT"}
    L += ["## T4 Model-rewritten wording (e2l_mixed, draws 1–3)", "", *HDR_SPLIT]
    for k, s in t4["rows"].items():
        L.append(row_line(nm4[k], s))
    L += ["", "AgentRT minus each baseline (all requests, Holm over 5 baselines):"]
    for b, d in t4["ours_minus"].items():
        L.append(f"- {nm4[b]}: all {dstr(d['all'])}; Math500 {dstr(d['math500'])}; exact-computation {dstr(d['exact'])}")
    sv = t4["saving_vs_strongest"]
    L += ["", f"Strongest baseline ({t4['strongest_rule']}): {nm4[t4['strongest_baseline']]}. AgentRT's J/solved is lower than it by "
          f"{sv['mean_of_draws']:.1f}% (mean over draws: {sv['a_mean']:.1f} vs {sv['b_mean']:.1f}), and by {sv['pooled']:.1f}% pooled ({sv['a_pooled']:.1f} vs {sv['b_pooled']:.1f})."
          + ("" if len(t4["strongest_ties"]) < 2 else
             " Note: the baselines tied for the most solved are " + ", ".join(nm4[k] for k in t4["strongest_ties"]) + "; saving against each tied baseline: "
             + "; ".join(f"{nm4[k]} mean over draws {t4['saving_vs_each'][k]['mean_of_draws']:.1f}%, pooled {t4['saving_vs_each'][k]['pooled']:.1f}%"
                        f" ({t4['saving_vs_each'][k]['b_mean']:.1f} / {t4['saving_vs_each'][k]['b_pooled']:.1f})" for k in t4["strongest_ties"]) + "."),
          "", "| draw | runtime answer exact-computation (correct) | runtime answer Math500 (correct) | gate exposes tool exact-computation | gate exposes tool Math500 | tools hidden exact-computation | tools hidden Math500 |", "|---|---|---|---|---|---|---|"]
    for d, v in t4["routing"].items():
        L.append(f"| {d} | {v['takeover_exact']} ({v['takeover_ok_exact']}) | {v['takeover_math500']} ({v['takeover_ok_math500']}) | "
                 f"{v['exposed_exact']} | {v['exposed_math500']} | {v['withheld_exact']} | {v['withheld_math500']} |")
    L.append("")
    # ---------------- E2
    e2 = R["E2"]
    L += ["## E2 Load sweep (generator wording, draw 1, 200 requests)", "", f"- Concurrency of the main experiment: {e2['config']['main_default']}",
          f"- Swept configurations: {e2['config']['load_sweep']}", f"- Definition of gamma: {e2['config']['gamma_definition']}", "",
          "| concurrency | arm | solved | accuracy | energy J | J/solved | J/request | duration s | throughput req/s | mean power W | mean service time s | median s | p95 s |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, arms in e2["per_c"].items():
        for k, v in arms.items():
            L.append(f"| {c} | {k} | {v['solved']} | {v['acc']:.3f} | {v['energy_j']:.0f} | {v['j_per_solved']:.1f} | {v['j_per_request']:.1f} | "
                     f"{v['duration_s']:.1f} | {v['throughput_rps']:.3f} | {v['avg_power_w']:.1f} | {v['serve_mean_s']:.2f} | {v['serve_median_s']:.2f} | {v['serve_p95_s']:.2f} |")
    L += ["", "Service time = per-request LLM inference time + tool time (same as `summarize_latency_cdf.py`, checked against the mean in the latency csv).", "",
          "Throughput ratio (next level / previous level):", ""]
    for k, v in e2["throughput_ratio"].items():
        L.append(f"- {k}: " + ", ".join(f"{a} {x:.2f}" for a, x in v.items()))
    L += ["", "### gamma (arm minus never-expose, LLM inference seconds per request)", "",
          "| concurrency | arm | group | requests | mean s | median s | cheaper (gamma<=0) | share |", "|---|---|---|---|---|---|---|---|"]
    for c, arms in e2["gamma"].items():
        for k, g in arms.items():
            for grp in ("all", "rescued", "unchanged", "broken"):
                x = g[grp]
                if not x["n"]:
                    L.append(f"| {c} | {k} | {grp} | 0 | | | | |")
                    continue
                L.append(f"| {c} | {k} | {grp} | {x['n']} | {x['mean_s']:+.2f} | {x['median_s']:+.2f} | {x['cheaper']} | {100 * x['cheaper_share']:.1f}% |")
    L += ["", "### Concurrency 32 versus the same configuration in main table draw 1", "",
          "| arm | main table prefix | main table solved | c32 solved | c32 right, main wrong | main right, c32 wrong | main J/solved | c32 J/solved | main duration s | c32 duration s | main power W | c32 power W |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in e2["vs_main_c32"].items():
        L.append(f"| {k} | `{v['main_prefix']}` | {v['main_solved']} | {v['c32_solved']} | {v['c32_right_main_wrong']} | {v['main_right_c32_wrong']} | "
                 f"{v['main_j_per_solved']:.1f} | {v['c32_j_per_solved']:.1f} | {v['main_duration_s']:.1f} | {v['c32_duration_s']:.1f} | "
                 f"{v['main_avg_power_w']:.1f} | {v['c32_avg_power_w']:.1f} |")
    L += ["", "For always-expose in main table draw 1, per `make_r1_tables.december_plan`, take the R-stage `r1rep-7b` (the A/B1 stage did not run a tool-forced draw 1).", ""]
    # ---------------- E4
    e4 = R["E4"]
    nm5 = {"never": "Never expose", "always": "Always expose", "unforced": "Schema-constrained, unforced",
           "pf_unforced": "Frozen parser, then unforced schema", "ours": "AgentRT"}
    w = e4["workload"]
    L += ["## E4 DeepMind Mathematics computation modules (ext_dmmathc, n=300, draws 1–3)", "",
          f"- Build: {w['builder']}", f"- {w['n_modules']} modules: " + ", ".join(w["modules"]),
          f"- Number of these {w['n_modules']} modules that are also in the September ext_dmmath (56 modules): {w['september_modules_covered']}.",
          "- Overlap with the questions of the three September DMMath draws: " + "; ".join(f"draw {d} {v['requests_also_in_september_draws_1_3']}/300" for d, v in w["overlap"].items()) + ".",
          f"- {w['note']}", "", *HDR_NOSPLIT]
    for k, s in e4["rows"].items():
        L.append(row_line(nm5[k], s, split=False))
    L += ["", "Paired differences (3 draws pooled, all requests count as tool-positive, not split by Math500):"]
    for k, d in e4["paired"].items():
        L.append(f"- {k}: {dstr(d)}")
    rt = e4["route_totals"]
    L += ["", f"AgentRT routing (3 draws total): runtime answers {rt.get('takeover', 0)} requests (correct {rt.get('takeover_ok', 0)}); "
          f"gate exposes tool {rt.get('exposed', 0)} requests (AgentRT correct {rt.get('exposed_ok', 0)}, never-expose correct {rt.get('exposed_never_ok', 0)}); "
          f"tools hidden {rt.get('withheld', 0)} requests (AgentRT correct {rt.get('withheld_ok', 0)}, never-expose correct {rt.get('withheld_never_ok', 0)}).", "",
          "| draw | runtime answer | exposed | correct among exposed | hidden | correct among hidden | parser-first arm takeover | takeover set identical |", "|---|---|---|---|---|---|---|---|"]
    for d, v in e4["route_per_draw"].items():
        L.append(f"| {d} | {v.get('takeover', 0)} (correct {v.get('takeover_ok', 0)}) | {v.get('exposed', 0)} | {v.get('exposed_ok', 0)} | "
                 f"{v.get('withheld', 0)} | {v.get('withheld_ok', 0)} | {v['pf_takeover']} | {v['pf_takeover_same_set']} |")
    L += ["", "Requests answered by the runtime, by module (AgentRT): " + ("; ".join(f"{m} {v['answered']} (correct {v['correct']})" for m, v in e4["takeover_by_module"].items()) or "none"),
          "", "Requests where the gate exposes the tool, by module:", "", "| module | exposed | more correct than never (rescued) | more wrong than never (broken) |", "|---|---|---|---|"]
    for m, v in e4["exposed_by_module"].items():
        L.append(f"| {m} | {v['exposed']} | {v['rescued_vs_never']} | {v['broken_vs_never']} |")
    L += ["", "### Ceiling reachable by exposure alone (Observation 2, same definition as `ceiling`)", "",
          "| draw | reference arm | S0 | R | K | ceiling (S0+R)/n | headroom K/n | AgentRT solved | AgentRT rescued | AgentRT broken |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d, v in e4["ceiling"].items():
        for k in ("always", "unforced", "pf_unforced"):
            c = v[k]
            L.append(f"| {d} | {k} | {c['S0']} | {c['R']} | {c['K']} | {c['ceiling']:.3f} | {c['headroom']:.3f} | {v['ours_solved']} | {v['ours_rescued']} | {v['ours_broken']} |")
    L += ["", "### Accuracy by module (3 draws pooled, for the supplementary material)", "",
          "| module | n | never | always | unforced | parser+unforced | AgentRT |", "|---|---|---|---|---|---|---|"]
    for m, v in e4["per_module"].items():
        L.append(f"| {m} | {v['n']} | " + " | ".join(f"{v[k]}" for k in ("never", "always", "unforced", "pf_unforced", "ours")) + " |")
    L += ["", "### Calls with format errors", "", e4["malformed_note"], ""]
    for k, per in e4["malformed"].items():
        tot = collections.Counter()
        for v in per.values():
            tot.update(v)
        L.append(f"- {k}: failed requests by category, total " + ", ".join(f"{a} {b}" for a, b in sorted(tot.items())))
    L.append("")
    # ---------------- M1
    L += ["## M1 Instruction-alignment control (Llama-3.1-8B, Qwen3.8-27B, draws 1–3)", ""]
    for tag, v in R["M1"].items():
        L += [f"### {v['label']}", "", *HDR_SPLIT, row_line("neutral prompt, tool hidden", v["hidden"]), row_line("neutral prompt, tool visible", v["visible"]), ""]
        for sub in ("math500", "exact", "all"):
            L.append(f"- tools shown minus tools hidden, {sub}: {dstr(v['visible_minus_hidden'][sub])}")
        b = v["behaviour_math500"]
        L += [f"- Behavior of the tools-shown arm on Math500 (`neutral_behaviour`): " + ", ".join(f"{k} {x}" for k, x in sorted(b["classes"].items()))
              + "; correct in the tools-shown arm per class: " + ", ".join(f"{k} {x}" for k, x in sorted(b["visible_right"].items()))
              + "; correct in the tools-hidden arm: " + ", ".join(f"{k} {x}" for k, x in sorted(b["hidden_right"].items())),
              f"- python_tool calls not parsed by the engine and written as plain JSON text (`classify` only recognizes `<tool_call>` and cannot detect these): {v['raw_json_unparsed_calls_math500']} requests", ""]
    # ---------------- M2
    L += ["## M2 Revised-example Self-Debugging (December) versus September", "",
          "| model | December accuracy | December J/solved | December Math500 | December exact-computation | September accuracy | September J/solved | September Math500 | September exact-computation | December minus September (all) | is it the strongest exposing baseline |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, v in R["M2"].items():
        dz, sz = v["december"], v["september"]
        verdict = (f"yes ({v['december_selfdebug_mean']:.3f} > {v['strongest_other_september']} {v['september_exposing_means'][v['strongest_other_september']]:.3f})"
                   if v["december_selfdebug_is_strongest"] else
                   f"no ({v['december_selfdebug_mean']:.3f}, strongest is September {v['strongest_other_september']} {v['september_exposing_means'][v['strongest_other_september']]:.3f})")
        L.append(f"| {v['label']} | {pm(dz['acc'])} | {pm(dz['j_per_solved'], 1)} | {pm(dz['neg'])} | {pm(dz['pos'])} | {pm(sz['acc'])} | "
                 f"{pm(sz['j_per_solved'], 1)} | {pm(sz['neg'])} | {pm(sz['pos'])} | {dstr(v['dec_minus_sep']['all'])} | {verdict} |")
    L += ["", "Solved (per draw): " + "; ".join(f"{v['label']} December {v['december']['solved_per_draw']}, September {v['september']['solved_per_draw']}" for v in R["M2"].values()), "",
          "Scope of comparison: the five exposing baselines of tab:families / tab:headroom (always, ReAct, Self-Debugging, forced schema, unforced schema), by mean accuracy over 3 draws; "
          "December Self-Debugging is compared only with the other four September baselines.", ""]
    mh = R["M2"]["mistral-7b"]["headroom_recomputed"]

    def hrow(nm, h):
        j = h["j_per_request"]
        return (f"| {nm} | {h['headroom_min']:.2f} to {h['headroom_max']:.2f} | {h['ceiling_mean']:.3f} | {h['margin_points']:+.1f} | "
                f"{j['never']:.0f} | {j['baseline']:.0f} | {j['agentrt']:.0f} | "
                + "; ".join(f"d{d_} S0={p['S0']} R={p['R']} K={p['K']} diff {m_:+.1f}" for d_, p, m_ in zip(h["draws"], h["per_draw"], h["margin_per_draw"])) + " |")
    L += ["### Mistral-7B tab:headroom row recomputed", "", mh["pairing"], "",
          "Candidate baselines, mean accuracy: " + ", ".join(f"{k} {x:.3f}" for k, x in mh["candidates_mean_acc"].items()) + f"; strongest: {mh['strongest']}.", "",
          "| baseline used | headroom K/n | ceiling | AgentRT diff | J/req never | J/req baseline | J/req AgentRT | per draw |", "|---|---|---|---|---|---|---|---|",
          hrow("September Self-Debugging (regression, the manuscript has 0.08–0.13, 0.227, +30.2, 57/56/39)", mh["regression_september_selfdebug"]),
          hrow("December Self-Debugging", mh["row_with_december_selfdebug"]),
          hrow(f"Strongest ({mh['strongest']})", mh["row_with_strongest"]), ""]
    # ---------------- M3
    L += ["## M3 no-tool anchor: December draw 1 versus September draw 1", "",
          "| model | December solved | September solved | December right, September wrong | September right, December wrong | December J/solved | September J/solved | December power W | September power W |", "|---|---|---|---|---|---|---|---|---|"]
    for tag, v in R["M3"].items():
        L.append(f"| {v['label']} | {v['dec_solved']} | {v['sep_solved']} | {v['dec_right_sep_wrong']} | {v['sep_right_dec_wrong']} | "
                 f"{v['dec_j_per_solved']:.1f} | {v['sep_j_per_solved']:.1f} | {v['dec_avg_power_w']:.1f} | {v['sep_avg_power_w']:.1f} |")
    L.append("")
    # ---------------- M4
    m4 = R["M4"]
    L += ["## M4 Qwen2.5-1.5B (draw 1)", "", "| variant | September solved | September accuracy | September J/solved | December solved | December accuracy | December J/solved | December minus September |", "|---|---|---|---|---|---|---|---|"]
    for v, s in m4["september"].items():
        d = m4["december"].get(v)
        L.append(f"| {v} | {s['solved']} | {s['acc']:.3f} | {fx(s['j_per_solved'])} | " +
                 (f"{d['solved']} | {d['acc']:.3f} | {fx(d['j_per_solved'])} | {dstr(m4['dec_minus_sep'][v]['all'])} |" if d else " | | | |"))
    L += ["", f"September strongest baseline (most solved in a single draw, excluding never and AgentRT): {m4['september_strongest_baseline']}, {m4['september_strongest_acc']:.3f}. "
          f"Numbers cited in supplementary S6: AgentRT 0.550, strongest baseline 0.410, never 0.340, forced schema 0.160, unforced 0.290.", ""]
    # ---------------- M5
    m5 = R["M5"]
    nm7 = {"never": "Never expose", "always": "Always expose", "react": "ReAct", "selfdebug": "Self-Debugging", "forced": "forced schema",
           "unforced": "unforced schema", "ours": "AgentRT", "relay": "model relays payload", "preexec": "model copies result",
           "noroute": "without runtime-owned route"}
    L += ["## M5 Qwen2.5-7B tab:families / tab:headroom rows (December 5 draws, generator wording)", "",
          "Data taken per `make_r1_tables.december_plan`: " + "; ".join(f"{k} {', '.join(sorted(set(v)))}" for k, v in m5["prefix_used"].items()), "",
          "Exposing baselines, mean accuracy: " + ", ".join(f"{nm7[k]} {x:.3f}" for k, x in m5["exposing_means"].items()) + f"; strongest: {nm7[m5['strongest_exposing']]}.", "", *HDR_SPLIT]
    for k in ("never", "always", m5["strongest_exposing"], "ours", "relay", "preexec", "noroute"):
        L.append(row_line(nm7[k] + (" (strongest)" if k == m5["strongest_exposing"] else ""), m5["rows"][k]))
    L += ["", "| row | headroom K/n | ceiling | AgentRT diff | J/req never | J/req baseline | J/req AgentRT | per draw |", "|---|---|---|---|---|---|---|---|",
          hrow(f"December 5 draws (baseline {nm7[m5['strongest_exposing']]})", m5["headroom"]),
          hrow("September regression (the manuscript has 0.07–0.10, 0.748, +11.0, 64/64/42)", m5["headroom_regression_september"]), ""]
    d = m5["never_minus_always_math500_per_draw_mean"]
    L += [f"- never minus always on Math500 (mean over draws of the point difference ± half-width, same definition as damage in make_family_table): {d[0]:.1f} ± {d[1]:.1f} points. The manuscript currently says 18.1 (September).",
          f"- always minus never, Math500, paired: {dstr(m5['always_minus_never_math500_paired'])}", ""]
    # ---------------- runs
    L += ["## Runs used", "", "Error row = a row in the jsonl with an error field (no answer obtained, counted as wrong).", "",
          "| prefix | variant | draw | rows | solved | error rows | energy J | manifest status | path |", "|---|---|---|---|---|---|---|---|---|"]
    for x in LOADED:
        L.append(f"| `{x['prefix']}` | `{x['variant']}` | {x['draw']} | {x['rows']} | {x['solved']} | {x['error_rows']} | {fx(x['energy_j'], 0)} | "
                 f"{','.join(x['manifest']) if x['manifest'] else '–'} | `{x['path']}` |")
    L += ["", "## How to regenerate", "", "```", ".venv312/bin/python scripts/make_r1_late_numbers.py", "```", ""]
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    return o


def main():
    R = {"T1": T1_facts(), "T2": T2_ablation(), "T3": T3_routes(), "T4": T4_modelwritten(), "E2": E2_load(),
         "E4": E4_dmmath(), "M1": M1_neutral(), "M2": M2_selfdebug(), "M3": M3_anchor(), "M4": M4_small(), "M5": M5_qwen7b()}
    os.makedirs(os.path.dirname(JSON_PATH), exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(jsonable({"generated": dt.datetime.now().isoformat(timespec="seconds"), "runs": LOADED, **R}), f, indent=1, ensure_ascii=False)
    write_md(R)
    print(f"runs read: {len(LOADED)}")
    print("wrote", os.path.relpath(MD_PATH, ROOT))
    print("wrote", os.path.relpath(JSON_PATH, ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
