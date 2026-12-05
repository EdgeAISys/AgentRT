#!/usr/bin/env python3
"""Audit the synthetic exact-computation workload and the sidecar that serves it.

Two properties have to hold before the mixed-workload numbers mean anything:

  1. *Answer diversity.* Every task class must produce varying answers. Before
     2026-08-22 the determinant class always answered 0 (its matrix was an
     outer product plus a constant, hence rank <= 2) and the gcd class always
     answered 2, so roughly a quarter of the exact-computation half was
     guessable without computing anything.

  2. *Sidecar honesty.* The exact-compute sidecar must parse the task class,
     not memorise those degenerate answers. The check re-derives every answer
     by executing the synthesised payload and comparing against ground truth.

Run with --legacy to audit the pre-fix generator and see the failure it caught.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edgepte.policies.tool_synthesizer import synthesize_python_tool_code

CLASS_NAMES = {
    0: "modular power",
    1: "binomial prefix sum",
    2: "determinant",
    3: "matrix product entry",
    4: "linear recurrence",
    5: "gcd",
    6: "exact fraction sum",
    7: "modular polynomial sum",
}
NUM_CLASSES = len(CLASS_NAMES)


def load_workload_builder():
    path = ROOT / "scripts" / "build_mixed_workload.py"
    spec = importlib.util.spec_from_file_location("build_mixed_workload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_payload(code: str) -> str:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(code, "<sidecar>", "exec"), {"__name__": "__main__"})
    return buffer.getvalue().strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=int, default=40,
                        help="instances audited per task class")
    parser.add_argument("--legacy", action="store_true",
                        help="audit the pre-fix generator instead")
    parser.add_argument("--min-distinct-ratio", type=float, default=0.5,
                        help="minimum distinct answers per audited class")
    args = parser.parse_args()

    builder = load_workload_builder()
    failures: list[str] = []

    print(f"auditing {args.instances} instances/class "
          f"({'legacy' if args.legacy else 'current'} generator)\n")
    print(f"{'class':<24}{'distinct':>10}{'sidecar ok':>13}")

    for cls in range(NUM_CLASSES):
        indices = [cls + k * NUM_CLASSES for k in range(args.instances)]
        items = [builder.make_synthetic(i, legacy=args.legacy) for i in indices]
        answers = {item["reward_model"]["ground_truth"] for item in items}

        solved = 0
        for item in items:
            question = item["messages"][-1]["content"]
            truth = item["reward_model"]["ground_truth"]
            synthesized = synthesize_python_tool_code(question)
            if not synthesized:
                failures.append(f"class {cls} ({CLASS_NAMES[cls]}): sidecar did not match")
                break
            try:
                produced = run_payload(synthesized.code)
            except Exception as exc:  # noqa: BLE001 - surfaced as an audit failure
                failures.append(f"class {cls}: payload raised {type(exc).__name__}: {exc}")
                break
            if produced != truth:
                failures.append(
                    f"class {cls}: sidecar produced {produced!r}, ground truth {truth!r}"
                )
                break
            solved += 1

        distinct_ratio = len(answers) / len(items)
        if distinct_ratio < args.min_distinct_ratio:
            failures.append(
                f"class {cls} ({CLASS_NAMES[cls]}): only {len(answers)} distinct "
                f"answers over {len(items)} instances -- answers are guessable"
            )

        print(f"{CLASS_NAMES[cls]:<24}{len(answers):>4}/{len(items):<5}"
              f"{solved:>6}/{len(items):<6}")

    print()
    if failures:
        print(f"FAILED ({len(failures)} problem(s)):")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("PASSED: every class varies its answers and the sidecar re-derives all of them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
