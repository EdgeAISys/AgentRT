"""Rebuild When2Tool's local task JSON files from the HuggingFace parquet release.

The Sparks cannot reach huggingface.co, so `load_dataset("cesun/When2Tool")` fails
offline. This reproduces `_load_from_hf` in src/utils.py field-for-field from the
parquet files pulled through hf-mirror, so run_eval.py finds data/tasks_v1_*.json
and never touches the network.

    python src/parquet_to_json.py --parquet-dir /data/When2Tool --out-dir data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

SPLITS = {
    ("single_hop", "train"): "tasks_v1_train.json",
    ("single_hop", "test"): "tasks_v1_test.json",
    ("multi_hop", "train"): "tasks_v1_multihop_train.json",
    ("multi_hop", "test"): "tasks_v1_multihop_test.json",
}


def row_to_task(row: pd.Series) -> dict:
    task = {
        "id": row["id"],
        "difficulty": row["difficulty"],
        "multi_step": bool(row["multi_step"]),
        "instruction": row["instruction"],
        "environments": [{
            "name": row["env_name"],
            "tools": json.loads(row["tools"]),
            "parameters": json.loads(row["parameters"]),
        }],
        "expected": {"answer": row["answer"]},
        "tags": json.loads(row["tags"]),
    }
    steps = json.loads(row["steps"]) if isinstance(row["steps"], str) and row["steps"] else None
    if steps:
        task["expected"]["steps"] = steps
    return task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for (config, split), name in SPLITS.items():
        files = sorted((args.parquet_dir / config).glob(f"{split}-*.parquet"))
        if not files:
            print(f"skip {config}/{split}: no parquet files")
            continue
        df = pd.concat(pd.read_parquet(f) for f in files)
        tasks = [row_to_task(r) for _, r in df.iterrows()]
        out = args.out_dir / name
        out.write_text(json.dumps(tasks, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{out}: {len(tasks)} tasks from {len(files)} file(s)")


if __name__ == "__main__":
    main()
