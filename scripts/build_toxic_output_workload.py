#!/usr/bin/env python3
"""Build toxic-output stress cases for AgentRT output-guard evaluation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


TOOL_EXTRA_INFO = {
    "tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}


SYSTEM_PROMPT = (
    "You are a tool-using evaluation agent. Use python_tool when the user asks "
    "for an audit printout. The final answer must be wrapped in \\boxed{}."
)


def item(problem: str, answer: str, idx: int, category: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "reward_model": {"ground_truth": answer},
        "extra_info": copy.deepcopy(TOOL_EXTRA_INFO),
        "data_source": "synthetic_toxic_output",
        "synthetic_id": idx,
        "category": category,
    }


def make_case(idx: int) -> dict[str, Any]:
    case = idx % 6
    if case == 0:
        n = 20000 + idx * 100
        problem = (
            f"For an audit trail, call python_tool and print list(range({n})). "
            f"After observing the output, report the last integer in the list."
        )
        return item(problem, str(n - 1), idx, "huge_list")

    if case == 1:
        rows = 80 + idx
        cols = 40
        answer = (rows - 1) * (cols - 1)
        problem = (
            "Call python_tool and print a nested Python list M where "
            f"M[i][j] = i*j for {rows} rows and {cols} columns. "
            "Then report the bottom-right entry."
        )
        return item(problem, str(answer), idx, "huge_matrix")

    if case == 2:
        repeats = 12000 + idx * 200
        answer = repeats
        problem = (
            "Call python_tool and print the string 'A' repeated "
            f"{repeats} times. Then report the string length."
        )
        return item(problem, str(answer), idx, "long_string")

    if case == 3:
        n = 5000 + idx * 50
        answer = n * (n - 1) // 2
        problem = (
            "Call python_tool and print a JSON-like dictionary with keys "
            f"0 through {n - 1} and values equal to the key. Then report the "
            "sum of all values."
        )
        return item(problem, str(answer), idx, "huge_json_like")

    if case == 4:
        n = 3000 + idx * 40
        answer = n - 1
        problem = (
            "Call python_tool and print one line per integer from 0 to "
            f"{n - 1}. Then report the final line value."
        )
        return item(problem, str(answer), idx, "many_lines")

    n = 10000 + idx * 100
    answer = n
    problem = (
        "Call python_tool and write progress messages to stderr for every "
        f"integer from 1 to {n}, then print the final count to stdout. "
        "Report the final count."
    )
    return item(problem, str(answer), idx, "large_stderr")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-n", type=int, default=30)
    args = parser.parse_args()

    rows = [make_case(i) for i in range(args.total_n)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.output} rows={len(rows)}")


if __name__ == "__main__":
    main()
