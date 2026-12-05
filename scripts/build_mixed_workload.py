#!/usr/bin/env python3
"""Build a Math500 plus Python-heavy mixed workload for tool-utility evaluation."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from fractions import Fraction
from pathlib import Path
from typing import Any


TOOL_EXTRA_INFO = {
    "tools_kwargs": {"python_tool": {"create_kwargs": {"identity": {}}}},
    "need_tools_kwargs": True,
}


SYSTEM_PROMPT = (
    "You are a Mathematical Problem Solving Master. Solve the problem accurately. "
    "Use python_tool when exact computation or verification is likely to improve "
    "correctness. If you call python_tool, pass {\"code\": \"...\"} and print the "
    "observed value. Provide the final answer wrapped in \\boxed{answer}."
)


def determinant(matrix: list[list[int]]) -> int:
    if len(matrix) == 1:
        return matrix[0][0]
    total = 0
    for col, value in enumerate(matrix[0]):
        minor = [row[:col] + row[col + 1 :] for row in matrix[1:]]
        total += ((-1) ** col) * value * determinant(minor)
    return total


def synthetic_item(problem: str, answer: str, idx: int) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ],
        "reward_model": {"ground_truth": answer},
        "extra_info": copy.deepcopy(TOOL_EXTRA_INFO),
        "data_source": "synthetic_python_heavy",
        "synthetic_id": idx,
    }


def synthetic_plan(idx: int, legacy: bool = False) -> dict[str, Any]:
    """Return the typed plan behind one exact-computation task: kind, parameters, answer.

    The plan is the semantic content of the request. ``render_generator`` turns it into
    the generator's canonical wording (byte-identical to the historical files), and
    ``scripts/paraphrase_bank.py`` renders the same plan in other wordings, so a
    paraphrased workload differs from the original only in surface form.

    `legacy=True` reproduces the pre-2026-08-22 generator, in which the determinant
    class always answered 0 and the gcd class always answered 2. Those degenerate
    classes made roughly a quarter of the exact-computation half guessable without
    computing anything, so they are fixed by default.
    """
    case = idx % 8
    if case == 0:
        base = 123456789 + idx * 97
        exp = 12345 + idx * 13
        mod = 1000003
        return {"kind": "modular_power", "params": {"base": base, "exp": exp, "mod": mod},
                "answer": str(pow(base, exp, mod))}

    if case == 1:
        n = 45 + idx
        k0 = 7 + idx % 5
        return {"kind": "binomial_prefix_sum", "params": {"n": n, "k0": k0},
                "answer": str(sum(math.comb(n, k) for k in range(k0 + 1)))}

    if case == 2:
        if legacy:
            # Rank-deficient by construction: (r+2)(c+3) is an outer product, so
            # adding a constant keeps rank <= 2 and the determinant is always 0.
            # Retained only to reproduce pre-2026-08-22 workload files.
            matrix = [[(r + 2) * (c + 3) + idx % 11 - 9 for c in range(4)] for r in range(4)]
        else:
            rng = random.Random(0x5EED ^ idx)
            while True:
                matrix = [[rng.randint(-9, 9) for _ in range(4)] for _ in range(4)]
                if determinant(matrix) != 0:
                    break
        return {"kind": "determinant", "params": {"matrix": matrix},
                "answer": str(determinant(matrix))}

    if case == 3:
        a = [[(i * 7 + j * 5 + idx) % 17 - 8 for j in range(5)] for i in range(5)]
        b = [[(i * 3 - j * 11 + idx) % 19 - 9 for j in range(5)] for i in range(5)]
        row = idx % 5
        col = (idx * 2 + 1) % 5
        answer = sum(a[row][t] * b[t][col] for t in range(5))
        return {"kind": "matrix_product_entry",
                "params": {"a": a, "b": b, "row": row + 1, "col": col + 1},
                "answer": str(answer)}

    if case == 4:
        n = 80 + idx
        a0, a1 = 2, 7
        c1, c2, c0 = 3, 2, 5
        x, y = a0, a1
        for _ in range(2, n + 1):
            x, y = y, c1 * y + c2 * x + c0
        return {"kind": "linear_recurrence",
                "params": {"a0": a0, "a1": a1, "c1": c1, "c2": c2, "c0": c0, "n": n},
                "answer": str(y)}

    if case == 5:
        if legacy:
            # These three are always even and share nothing else, so the answer
            # is 2 for every idx. Retained only for reproducibility.
            values = [987654321987 + idx * 17, 123456789123 + idx * 31, 555555557777 + idx * 43]
        else:
            # Plant a gcd that varies with idx, then scale by cofactors chosen
            # to be mutually coprime so the planted factor is the true gcd.
            planted = 3 + (idx * 7) % 9973
            cofactors = (
                1_000_003 + (idx * 13) % 977,
                1_500_007 + (idx * 29) % 991,
                2_000_003 + (idx * 41) % 983,
            )
            values = [planted * c for c in cofactors]
        return {"kind": "gcd", "params": {"values": values},
                "answer": str(math.gcd(math.gcd(values[0], values[1]), values[2]))}

    if case == 6:
        total = Fraction(0, 1)
        terms = []
        for j in range(1, 12):
            num = j + idx % 5 if legacy else j + (idx * 3) % 23
            den = (j + 2) * (j + 3) if legacy else (j + 2 + idx % 7) * (j + 3)
            total += Fraction(num, den)
            terms.append((num, den))
        answer = f"{total.numerator}/{total.denominator}" if total.denominator != 1 else str(total.numerator)
        return {"kind": "fraction_sum", "params": {"terms": terms}, "answer": answer}

    n = 200 + idx
    coeffs = (1, 3, 7)
    mod = 97
    return {"kind": "modular_polynomial_sum",
            "params": {"n": n, "coeffs": list(coeffs), "mod": mod, "lower": 1},
            "answer": str(sum((i * i + 3 * i + 7) % mod for i in range(1, n + 1)))}


def render_generator(plan: dict[str, Any]) -> str:
    """The generator's canonical wording for a plan. Byte-identical to the historical files."""
    kind, p = plan["kind"], plan["params"]
    if kind == "modular_power":
        return f"Compute the exact remainder of ({p['base']})^({p['exp']}) when divided by {p['mod']}."
    if kind == "binomial_prefix_sum":
        return f"Compute the exact integer value of sum_{{k=0}}^{p['k0']} C({p['n']}, k)."
    if kind == "determinant":
        return f"Compute the determinant of the 4 by 4 matrix {p['matrix']}."
    if kind == "matrix_product_entry":
        return (f"Let A={p['a']} and B={p['b']}. Compute the ({p['row']},{p['col']}) entry "
                "of the matrix product AB.")
    if kind == "linear_recurrence":
        return (f"Define a_0={p['a0']}, a_1={p['a1']}, and a_n={p['c1']}a_(n-1)+{p['c2']}a_(n-2)+{p['c0']}. "
                f"Compute a_{p['n']}.")
    if kind == "gcd":
        v = p["values"]
        return f"Compute gcd({v[0]}, {v[1]}, {v[2]})."
    if kind == "fraction_sum":
        return "Compute the exact reduced fraction " + " + ".join(f"{n}/{d}" for n, d in p["terms"]) + "."
    if kind == "modular_polynomial_sum":
        return f"Compute the exact value of sum_{{i=1}}^{p['n']} ((i^2 + 3i + 7) mod {p['mod']})."
    raise ValueError(f"unknown plan kind {kind!r}")


def make_synthetic(idx: int, legacy: bool = False) -> dict[str, Any]:
    """Build one exact-computation task in the generator's canonical wording."""
    plan = synthetic_plan(idx, legacy=legacy)
    return synthetic_item(render_generator(plan), plan["answer"], idx)


def normalize_math_item(item: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(item)
    out["extra_info"] = copy.deepcopy(TOOL_EXTRA_INFO)
    out["data_source"] = out.get("data_source", "math500")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--math500", type=Path, default=Path("data/math500.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total-n", type=int, default=500)
    parser.add_argument("--synthetic-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20260517)
    parser.add_argument(
        "--legacy-synthetic",
        action="store_true",
        help=(
            "Reproduce the pre-2026-08-22 synthetic generator, whose determinant "
            "and gcd classes had constant answers. Needed only to rebuild the "
            "workload files behind already-reported results."
        ),
    )
    parser.add_argument(
        "--synthetic-offset",
        type=int,
        default=0,
        help=(
            "Shift the parameter index of every synthetic task. The task classes "
            "stay the same but their concrete instances change, so repeated runs "
            "vary the exact-computation half instead of replaying identical "
            "templates. Defaults to 0 so existing workload files reproduce byte "
            "for byte."
        ),
    )
    parser.add_argument(
        "--math-min-index",
        type=int,
        default=0,
        help=(
            "Sample Math500 only from problems at this index or later in --math500 "
            "(R1 draws s4/s5 use 200: the learned gate was fitted on the first 200). "
            "Defaults to 0 so existing workload files reproduce byte for byte."
        ),
    )
    args = parser.parse_args()

    data = json.loads(args.math500.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Math dataset root must be a list")

    rng = random.Random(args.seed)
    synthetic_n = max(0, min(args.total_n, round(args.total_n * args.synthetic_ratio)))
    math_n = args.total_n - synthetic_n
    assert 0 <= args.math_min_index < len(data), args.math_min_index
    math_items = [normalize_math_item(item) for item in data[args.math_min_index:]]
    rng.shuffle(math_items)
    selected = math_items[:math_n] + [
        make_synthetic(i + args.synthetic_offset, legacy=args.legacy_synthetic)
        for i in range(synthetic_n)
    ]
    rng.shuffle(selected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"{args.output} rows={len(selected)} math={math_n} "
        f"synthetic={synthetic_n} synthetic_offset={args.synthetic_offset}"
    )


if __name__ == "__main__":
    main()
