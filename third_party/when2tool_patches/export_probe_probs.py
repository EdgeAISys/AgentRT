"""Export the trained probe's P(tool_necessary) per test task as JSON.

The combined policy needs the probe's necessity answer in a form AgentRT can read
(``--agentrt_necessity``). This reuses ``run_probe_eval.load_probe`` and the same tensors
the probe was trained and evaluated on, so the numbers here are the numbers the
Probe&Prefill sweep acts on.

File layout comes from ``extract_features.py``, which writes the hidden states as a bare
tensor of shape [n_tasks, n_layers, hidden_dim] in ``{split}_hidden_{mode}.pt`` and the
per-task metadata, including the task id, separately in ``{split}_labels_{mode}.json``
under ``task_meta``. Row i of the tensor corresponds to entry i of ``task_meta``.

    python src/export_probe_probs.py --probe_dir probe_data/Qwen3-4B-Instruct-2507 \
        --output outputs/e1/probe_probs.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_probe_eval import load_probe  # noqa: E402


def _as_matrix(hidden: torch.Tensor, layer) -> np.ndarray:
    if layer == "all":
        return hidden.reshape(hidden.shape[0], -1).numpy()
    if hidden.dim() == 3:
        return hidden[:, layer, :].numpy()
    return hidden.numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default="no_reasoning")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    hidden_path = os.path.join(args.probe_dir, f"{args.split}_hidden_{args.mode}.pt")
    labels_path = os.path.join(args.probe_dir, f"{args.split}_labels_{args.mode}.json")
    for p in (hidden_path, labels_path):
        if not os.path.exists(p):
            raise SystemExit(
                f"missing {p}; run extract_features.py for split={args.split} first "
                f"(present: {sorted(os.listdir(args.probe_dir)) if os.path.isdir(args.probe_dir) else 'no dir'})"
            )

    clf, scaler, layer = load_probe(args.probe_dir, mode=args.mode)
    hidden = torch.load(hidden_path, map_location="cpu", weights_only=True)
    meta = json.load(open(labels_path))["task_meta"]
    if len(meta) != hidden.shape[0]:
        raise SystemExit(
            f"row mismatch: {hidden.shape[0]} hidden rows vs {len(meta)} metadata entries; "
            "the tensor and the metadata must come from the same extraction run"
        )

    probs = 1.0 / (1.0 + np.exp(-(scaler.transform(_as_matrix(hidden, layer)) @ clf.coef_[0]
                                  + clf.intercept_[0])))
    out = {int(m["id"]): float(p) for m, p in zip(meta, probs)}

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f)
    # A degenerate probe (all one side) would make the combined policy equivalent to
    # AgentRT alone or to never-expose, so report the spread rather than only the count.
    print(f"wrote {args.output}: {len(out)} tasks, layer={layer}, "
          f"p in [{probs.min():.3f}, {probs.max():.3f}], mean {probs.mean():.3f}, "
          f"above 0.5: {(probs >= 0.5).sum()}/{len(probs)}")


if __name__ == "__main__":
    main()
