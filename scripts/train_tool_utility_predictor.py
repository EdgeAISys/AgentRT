#!/usr/bin/env python3
"""Train a tiny logistic tool-utility predictor from per-sample CSV features."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


DEFAULT_FEATURES = [
    "char_len",
    "digit_count",
    "operator_count",
    "latex_marker_count",
    "keyword_hit_count",
    "high_utility_hit_count",
]


def load_dataset(path: Path, label_column: str, features: list[str]) -> tuple[list[list[float]], list[int]]:
    x_rows: list[list[float]] = []
    y_rows: list[int] = []
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get(label_column)
            if label in {None, ""}:
                continue
            x_rows.append([float(row.get(feature) or 0.0) for feature in features])
            y_rows.append(int(float(label)))
    return x_rows, y_rows


def train_with_sklearn(x_rows: list[list[float]], y_rows: list[int]) -> tuple[list[float], float, str]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(x_rows, y_rows)
    scaler = clf.named_steps["standardscaler"]
    model = clf.named_steps["logisticregression"]

    coef = model.coef_[0]
    scale = scaler.scale_
    mean = scaler.mean_
    raw_weights = coef / scale
    raw_bias = model.intercept_[0] - sum((coef / scale) * mean)
    return [float(weight) for weight in raw_weights], float(raw_bias), "sklearn"


def train_with_gd(x_rows: list[list[float]], y_rows: list[int]) -> tuple[list[float], float, str]:
    n = len(x_rows)
    dims = len(x_rows[0])
    means = [sum(row[j] for row in x_rows) / n for j in range(dims)]
    scales = []
    for j in range(dims):
        variance = sum((row[j] - means[j]) ** 2 for row in x_rows) / n
        scales.append(math.sqrt(variance) or 1.0)

    z_rows = [[(row[j] - means[j]) / scales[j] for j in range(dims)] for row in x_rows]
    pos_rate = min(max(sum(y_rows) / n, 1e-4), 1 - 1e-4)
    weights = [0.0] * dims
    bias = math.log(pos_rate / (1 - pos_rate))
    lr = 0.1
    l2 = 1e-4

    for epoch in range(2500):
        grad_w = [0.0] * dims
        grad_b = 0.0
        for x_row, y in zip(z_rows, y_rows):
            logit = bias + sum(w * x for w, x in zip(weights, x_row))
            pred = 1.0 / (1.0 + math.exp(-max(min(logit, 40.0), -40.0)))
            err = pred - y
            grad_b += err
            for j, value in enumerate(x_row):
                grad_w[j] += err * value
        step = lr / math.sqrt(1 + epoch / 100)
        bias -= step * grad_b / n
        for j in range(dims):
            weights[j] -= step * (grad_w[j] / n + l2 * weights[j])

    raw_weights = [weights[j] / scales[j] for j in range(dims)]
    raw_bias = bias - sum(weights[j] * means[j] / scales[j] for j in range(dims))
    return raw_weights, raw_bias, "python_gd"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--label-column", default="tool_utility_label")
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    x_rows, y_rows = load_dataset(args.features_csv, args.label_column, args.features)
    if not x_rows:
        raise SystemExit(f"No labeled rows found in {args.features_csv} using {args.label_column}")

    if len(set(y_rows)) < 2:
        raise SystemExit(
            f"Need both positive and negative labels to train a gate; got labels={sorted(set(y_rows))}"
        )
    try:
        raw_weights, raw_bias, trainer = train_with_sklearn(x_rows, y_rows)
    except Exception as exc:
        print(f"[train_tool_utility_predictor] sklearn unavailable, using python_gd fallback: {exc}")
        raw_weights, raw_bias, trainer = train_with_gd(x_rows, y_rows)

    output = {
        "type": "linear_logistic_tool_gate",
        "threshold": args.threshold,
        "bias": float(raw_bias),
        "weights": {feature: float(weight) for feature, weight in zip(args.features, raw_weights)},
        "label_column": args.label_column,
        "training_rows": len(x_rows),
        "positive_rows": int(sum(y_rows)),
        "trainer": trainer,
    }
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.output_model.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(args.output_model)


if __name__ == "__main__":
    main()
