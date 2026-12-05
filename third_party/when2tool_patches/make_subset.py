"""Write a stratified subset of a When2Tool task file.

Every E1 stage is pointed at the same subset file so the probe, the upstream
baselines and AgentRT are scored on an identical task set; sampling per stage
would make the frontiers incomparable.

    python src/make_subset.py --input data/tasks_v1_test.json \
        --output data/tasks_v1_test_750.json --n 750 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        tasks = json.load(f)
    if args.n <= 0 or args.n >= len(tasks):
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False)
        print(f"{args.output}: {len(tasks)} tasks (no subsetting)")
        return

    # Stratify by (environment, difficulty): the benchmark's decision boundary is
    # defined per env and difficulty, so an unstratified draw would move it.
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for t in tasks:
        envs = t.get("environments") or [{}]
        key = (str(envs[0].get("name", "")), str(t.get("difficulty", "")))
        groups[key].append(t)

    rng = random.Random(args.seed)
    for rows in groups.values():
        rng.shuffle(rows)

    keys = sorted(groups)
    per = args.n // len(keys)
    picked = []
    for k in keys:
        picked.extend(groups[k][:per])
    # Distribute the remainder over the largest groups so the count is exact.
    i = 0
    while len(picked) < args.n:
        k = keys[i % len(keys)]
        rows = groups[k]
        if len(rows) > per + i // len(keys):
            picked.append(rows[per + i // len(keys)])
        i += 1
        if i > len(keys) * 10:
            break

    picked.sort(key=lambda t: t.get("id", 0))
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(picked, f, ensure_ascii=False)
    print(f"{args.output}: {len(picked)} tasks from {len(keys)} (env, difficulty) strata")


if __name__ == "__main__":
    main()
