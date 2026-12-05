#!/usr/bin/env python3
"""Convert external corpora into the messages/reward_model format the evaluator reads.

The corpora were chosen by a rule fixed before any of them was inspected (public, not
constructed by us, automatically scorable answers, released before 2026-05, not seen while
the parsers were developed), and the parsers were frozen at commit 34a4ce2 before this
script was written. Sampling is seeded and uniform across a dataset's own modules or
splits, so no module or question is selected by how the parsers behave on it.

Raw files live outside the repository (RAW, default ~/agentrt_external_raw). Outputs:

  data/external/<corpus>_census*.json      census inputs (scripts/coverage_census.py)
  data/ext_<corpus>_n<N>_r0p30_s<seed>.json end-to-end workloads (run_policy_variants)

Corpora:
  dmmath   DeepMind Mathematics v1.0, interpolate test split, 56 modules
  toolqa   ToolQA questions (easy/hard); artifact variants: none, or a seeded
           question-independent 30-row sample of the dataset's table as a fenced block
  tabmwp   TabMWP test1k, table rendered as a fenced CSV block
  wtq      WikiTableQuestions random-split-1-dev, table as a fenced CSV block
  sharegpt ShareGPT (Vicuna unfiltered) first human turn, seeded sample
  oasst1   OASST1 ready messages, root prompter turns, seeded sample
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.getenv("AGENTRT_EXTERNAL_RAW", os.path.expanduser("~/agentrt_external_raw")))
OUT_CENSUS = ROOT / "data" / "external"
OUT_E2E = ROOT / "data"

SYSTEM = ("You are a Mathematical Problem Solving Master. Your task is to solve mathematical "
          "problems accurately by integrating natural language reasoning with Python code")
SYSTEM_DATA = ("You are a systems data-analysis assistant. Answer the question from the data "
               "provided in the request.")
EXTRA = {"tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}}, "need_tools_kwargs": True}


def item(user: str, answer, source: str, category: str, system: str = SYSTEM, **meta) -> dict:
    d = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
         "reward_model": {"ground_truth": str(answer)}, "extra_info": EXTRA,
         "data_source": source, "category": category}
    d.update(meta)
    return d


def dump(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"wrote {path} ({len(items)} items)")


# ----------------------------------------------------------------------------- dmmath
def dmmath_modules() -> dict[str, list[tuple[str, str]]]:
    d = RAW / "dmmath" / "mathematics_dataset-v1.0" / "interpolate"
    mods = {}
    for f in sorted(d.glob("*.txt")):
        lines = f.read_text(encoding="utf-8").splitlines()
        mods[f.stem] = list(zip(lines[0::2], lines[1::2]))
    return mods


def build_dmmath(per_module: int, e2e_n: int, seed: int) -> None:
    mods = dmmath_modules()
    rng = random.Random(seed)
    census, e2e = [], []
    names = sorted(mods)
    # uniform allocation of e2e_n over modules: floor each, remainder to a seeded choice
    base, rem = divmod(e2e_n, len(names))
    extra = set(rng.sample(names, rem))
    for name in names:
        qa = mods[name]
        idx = rng.sample(range(len(qa)), per_module + base + 1)
        for i in idx[:per_module]:
            q, a = qa[i]
            census.append(item(q, a, f"dmmath:{name}", name))
        k = base + (1 if name in extra else 0)
        for i in idx[per_module:per_module + k]:
            q, a = qa[i]
            e2e.append(item(q, a, f"dmmath:{name}", name))
    rng.shuffle(e2e)
    dump(census, OUT_CENSUS / f"dmmath_census_s{seed}.json")
    dump(e2e, OUT_E2E / f"ext_dmmath_n{e2e_n}_r0p30_s{seed}.json")


def build_dmmath_compute(e2e_n: int, seed: int) -> None:
    """R1 E4: computation-heavy DeepMind Mathematics workload, end to end only.

    Modules are chosen by name only (every ``arithmetic__*`` and ``numbers__*`` module),
    never by parser coverage or results; sampling is uniform per module as in
    build_dmmath. Writes no census file, and a new stem (ext_dmmathc) so nothing existing
    is overwritten.
    """
    mods = {k: v for k, v in dmmath_modules().items()
            if k.startswith("arithmetic__") or k.startswith("numbers__")}
    assert mods, "no arithmetic__/numbers__ modules found"
    rng = random.Random(seed)
    names = sorted(mods)
    base, rem = divmod(e2e_n, len(names))
    extra = set(rng.sample(names, rem))
    e2e = []
    for name in names:
        qa = mods[name]
        k = base + (1 if name in extra else 0)
        for i in rng.sample(range(len(qa)), k):
            q, a = qa[i]
            e2e.append(item(q, a, f"dmmath:{name}", name))
    rng.shuffle(e2e)
    assert len(e2e) == e2e_n, len(e2e)
    out = OUT_E2E / f"ext_dmmathc_n{e2e_n}_r0p30_s{seed}.json"
    assert not out.exists(), f"refusing to overwrite {out}"
    dump(e2e, out)
    print("modules:", len(names), names)


# ----------------------------------------------------------------------------- toolqa
TOOLQA_TABLES = {
    "flight": ("flights/Combined_Flights_2022.csv", "csv"),
    "coffee": ("coffee/coffee_price.csv", "csv"),
    "airbnb": ("airbnb/Airbnb_Open_Data.csv", "csv"),
    "yelp": ("yelp/yelp_academic_dataset_business.json", "json"),
    "agenda": ("agenda/agenda_descriptions_merged.jsonl", "json"),
    "scirex": ("scirex/Preprocessed_Scirex.jsonl", "json"),
}


def _sample_rows_csv(path: Path, k: int, rng: random.Random) -> str:
    with open(path, encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n")
        # reservoir over the first 200k lines keeps the flights table affordable
        rows: list[str] = []
        for n, line in enumerate(fh):
            if n >= 200_000:
                break
            line = line.rstrip("\n")
            if len(rows) < k:
                rows.append(line)
            else:
                j = rng.randint(0, n)
                if j < k:
                    rows[j] = line
    return "\n".join([header] + rows)


def _sample_rows_json(path: Path, k: int, rng: random.Random) -> str:
    recs = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for n, line in enumerate(fh):
            if n >= 50_000:
                break
            line = line.strip()
            if not line:
                continue
            if len(recs) < k:
                recs.append(line)
            else:
                j = rng.randint(0, n)
                if j < k:
                    recs[j] = line
    out = []
    for r in recs:
        try:
            o = json.loads(r)
            o = {kk: (v if isinstance(v, (int, float, str, bool)) or v is None else json.dumps(v)[:80]) for kk, v in o.items()}
            o = {kk: (v[:120] if isinstance(v, str) else v) for kk, v in o.items()}
            out.append(o)
        except Exception:
            continue
    return json.dumps(out, ensure_ascii=False)


def build_toolqa(rows: int, seed: int) -> None:
    rng = random.Random(seed)
    qdir = RAW / "ToolQA" / "data" / "questions"
    corp = RAW / "toolqa_corpus" / "external_corpus"
    samples: dict[str, str] = {}
    for ds, (rel, kind) in TOOLQA_TABLES.items():
        p = corp / rel
        if not p.exists():
            continue
        samples[ds] = (_sample_rows_csv if kind == "csv" else _sample_rows_json)(p, rows, rng)
        print(f"toolqa sample {ds}: {len(samples[ds])} chars")
    plain, art = [], []
    for split in ("easy", "hard"):
        for f in sorted((qdir / split).glob("*.jsonl")):
            ds = f.stem.split("-")[0]
            ds = {"genda": "agenda"}.get(ds, ds)
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                o = json.loads(line)
                q, a = o["question"], o["answer"]
                plain.append(item(q, a, f"toolqa:{split}:{ds}", f"{split}/{ds}", SYSTEM_DATA, qid=o.get("qid")))
                if ds in samples:
                    lang = TOOLQA_TABLES[ds][1]
                    user = (f"{q}\n\nThe {ds} table (a sample of its rows):\n```{lang}\n{samples[ds]}\n```")
                    art.append(item(user, a, f"toolqa:{split}:{ds}", f"{split}/{ds}", SYSTEM_DATA, qid=o.get("qid")))
    dump(plain, OUT_CENSUS / "toolqa_census_plain.json")
    dump(art, OUT_CENSUS / f"toolqa_census_artifact_s{seed}.json")


# ----------------------------------------------------------------------------- tabmwp
def tabmwp_table_csv(table: str) -> str:
    rows = [[c.strip() for c in line.split("|")] for line in table.splitlines() if line.strip()]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().strip()


def build_tabmwp(e2e_n: int, seed: int) -> None:
    d = json.loads((RAW / "tabmwp_test1k.json").read_text(encoding="utf-8"))
    rng = random.Random(seed)
    census = []
    for pid, p in d.items():
        title = p.get("table_title")
        head = f"Table: {title}\n" if title and title != "None" else ""
        q = p["question"]
        if p.get("choices") and p["choices"] != "None":
            q += "\nChoices: " + "; ".join(p["choices"])
        unit = p.get("unit")
        ans = p["answer"] if not unit or unit == "None" else p["answer"]
        user = f"{head}```csv\n{tabmwp_table_csv(p['table'])}\n```\n{q}"
        census.append(item(user, ans, "tabmwp", p.get("ques_type", "free_text"), SYSTEM_DATA,
                           pid=pid, ans_type=p.get("ans_type"), unit=unit))
    dump(census, OUT_CENSUS / "tabmwp_census.json")
    e2e = rng.sample(census, min(e2e_n, len(census)))
    dump(e2e, OUT_E2E / f"ext_tabmwp_n{len(e2e)}_r0p30_s{seed}.json")


# ----------------------------------------------------------------------------- wtq
def build_wtq(max_rows: int) -> None:
    base = RAW / "wtq" / "WikiTableQuestions"
    tsv = (base / "data" / "random-split-1-dev.tsv").read_text(encoding="utf-8").splitlines()
    census, dropped = [], 0
    for line in tsv[1:]:
        qid, utt, ctx, target = line.split("\t")[:4]
        table = (base / ctx).read_text(encoding="utf-8", errors="replace").strip()
        nrows = table.count("\n")
        if nrows > max_rows:
            dropped += 1
            continue
        user = f"```csv\n{table}\n```\n{utt}"
        census.append(item(user, target, "wtq:dev", "dev", SYSTEM_DATA, qid=qid, rows=nrows))
    print(f"wtq: kept {len(census)}, dropped {dropped} tables over {max_rows} rows")
    dump(census, OUT_CENSUS / "wtq_census.json")


# ----------------------------------------------------------------------------- traffic
def build_sharegpt(n: int, seed: int) -> None:
    convs = json.loads((RAW / "sharegpt_v3.json").read_text(encoding="utf-8"))
    firsts = []
    for c in convs:
        msgs = c.get("conversations") or []
        if msgs and msgs[0].get("from") == "human" and msgs[0].get("value", "").strip():
            firsts.append((c.get("id"), msgs[0]["value"].strip()))
    rng = random.Random(seed)
    pick = rng.sample(firsts, min(n, len(firsts)))
    census = [item(t, "", "sharegpt", "first_turn", SYSTEM_DATA, cid=cid) for cid, t in pick]
    print(f"sharegpt: {len(firsts)} first turns, sampled {len(census)}")
    dump(census, OUT_CENSUS / f"sharegpt_census_n{len(census)}_s{seed}.json")


def build_oasst1(n: int, seed: int) -> None:
    roots = []
    with gzip.open(RAW / "oasst1_ready_messages.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            o = json.loads(line)
            if o.get("parent_id") is None and o.get("role") == "prompter" and o.get("text", "").strip():
                roots.append((o["message_id"], o.get("lang"), o["text"].strip()))
    rng = random.Random(seed)
    pick = rng.sample(roots, min(n, len(roots)))
    census = [item(t, "", "oasst1", lang or "?", SYSTEM_DATA, mid=mid) for mid, lang, t in pick]
    print(f"oasst1: {len(roots)} root prompts, sampled {len(census)}")
    dump(census, OUT_CENSUS / f"oasst1_census_n{len(census)}_s{seed}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=["dmmath", "dmmath-compute", "toolqa", "tabmwp", "wtq", "sharegpt", "oasst1", "all"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-module", type=int, default=100)
    ap.add_argument("--e2e-n", type=int, default=300)
    ap.add_argument("--rows", type=int, default=30, help="toolqa: rows in the question-independent sample")
    ap.add_argument("--max-rows", type=int, default=60, help="wtq: drop tables longer than this")
    ap.add_argument("--traffic-n", type=int, default=20000)
    a = ap.parse_args()
    todo = ["dmmath", "toolqa", "tabmwp", "wtq", "sharegpt", "oasst1"] if a.corpus == "all" else [a.corpus]
    for c in todo:
        if c == "dmmath":
            build_dmmath(a.per_module, a.e2e_n, a.seed)
        elif c == "dmmath-compute":
            build_dmmath_compute(a.e2e_n, a.seed)
        elif c == "toolqa":
            build_toolqa(a.rows, a.seed)
        elif c == "tabmwp":
            build_tabmwp(a.e2e_n, a.seed)
        elif c == "wtq":
            build_wtq(a.max_rows)
        elif c == "sharegpt":
            build_sharegpt(a.traffic_n, a.seed)
        elif c == "oasst1":
            build_oasst1(a.traffic_n, a.seed)


if __name__ == "__main__":
    main()
