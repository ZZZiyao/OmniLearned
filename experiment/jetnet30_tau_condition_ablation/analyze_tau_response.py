"""Paired, class-balanced uncertainty for the six JetNet30 tau scans."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "outputs" / "generation"
DEST = HERE / "outputs" / "response_analysis"
CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
MODELS = ("B0", "band", "R1/3", "W2")
METRICS = ("slope_error", "absolute_error", "bias")
BOOTSTRAPS = 5000
PERMUTATIONS = 10000


def anchor_metrics(case: str) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]]]:
    axis = case.split("_", 1)[0]
    condition_column = 2 if axis == "tau21" else 3
    observable_column = 6 if axis == "tau21" else 7
    with np.load(SOURCE / f"{case}.npz", allow_pickle=False) as data:
        rows = np.unique(data["row"])
        if len(rows) != 150:
            raise ValueError(f"Expected 150 anchors for {case}; got {len(rows)}")
        points = int(np.max(data["point"])) + 1
        draws = int(np.max(data["draw"])) + 1
        if (points, draws) != (5, 4):
            raise ValueError(f"Unexpected scan dimensions for {case}: {points}, {draws}")
        labels = None
        result = {}
        for model in MODELS:
            selected = data["model"] == model
            if np.count_nonzero(selected) != len(rows) * draws * points:
                raise ValueError(f"Incomplete {model} generation for {case}")
            order = np.lexsort((data["point"][selected], data["draw"][selected], data["row"][selected]))
            ordered_rows = data["row"][selected][order].reshape(len(rows), draws, points)
            ordered_draws = data["draw"][selected][order].reshape(len(rows), draws, points)
            ordered_points = data["point"][selected][order].reshape(len(rows), draws, points)
            ordered_labels = data["label"][selected][order].reshape(len(rows), draws, points)
            if not np.array_equal(ordered_rows, np.broadcast_to(rows[:, None, None], ordered_rows.shape)):
                raise ValueError(f"Unpaired anchor rows for {case}/{model}")
            if not np.array_equal(ordered_draws, np.broadcast_to(np.arange(draws)[None, :, None], ordered_draws.shape)):
                raise ValueError(f"Unpaired noise draws for {case}/{model}")
            if not np.array_equal(ordered_points, np.broadcast_to(np.arange(points)[None, None, :], ordered_points.shape)):
                raise ValueError(f"Incomplete scan points for {case}/{model}")
            model_labels = ordered_labels[:, 0, 0]
            if not np.array_equal(ordered_labels, np.broadcast_to(model_labels[:, None, None], ordered_labels.shape)):
                raise ValueError(f"Inconsistent labels for {case}/{model}")
            if labels is None:
                labels = model_labels
            elif not np.array_equal(labels, model_labels):
                raise ValueError(f"Labels differ across models for {case}")
            x = data["conditions"][selected][order, condition_column].reshape(len(rows), draws, points)
            y = data["observables"][selected][order, observable_column].reshape(len(rows), draws, points)
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"Non-finite tau response for {case}/{model}")
            centered_x = x - x.mean(axis=2, keepdims=True)
            denominator = np.square(centered_x).sum(axis=2)
            if np.any(denominator <= 0):
                raise ValueError(f"Degenerate condition scan for {case}/{model}")
            slope = (centered_x * (y - y.mean(axis=2, keepdims=True))).sum(axis=2) / denominator
            result[model] = {
                "slope_error": np.abs(1 - slope).mean(axis=1),
                "absolute_error": np.abs(y - x).mean(axis=(1, 2)),
                "bias": (y - x).mean(axis=(1, 2)),
            }
    if set(np.unique(labels)) != set(range(5)) or any(np.count_nonzero(labels == label) != 30 for label in range(5)):
        raise ValueError(f"Unexpected per-class anchor counts in {case}")
    return labels, result


def paired_summary(labels: np.ndarray, baseline: np.ndarray, candidate: np.ndarray, rng: np.random.Generator) -> dict:
    class_deltas = [(candidate - baseline)[labels == label] for label in range(5)]
    class_baseline = [baseline[labels == label] for label in range(5)]
    class_candidate = [candidate[labels == label] for label in range(5)]
    observed = float(np.mean([values.mean() for values in class_deltas]))
    samples = np.mean([
        rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
        for values in class_deltas
    ], axis=0)
    signs = np.mean([
        (rng.choice((-1, 1), size=(PERMUTATIONS, len(values))) * values).mean(axis=1)
        for values in class_deltas
    ], axis=0)
    p = (1 + int(np.count_nonzero(np.abs(signs) >= abs(observed)))) / (PERMUTATIONS + 1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "baseline_mean": float(np.mean([values.mean() for values in class_baseline])),
        "candidate_mean": float(np.mean([values.mean() for values in class_candidate])),
        "delta": observed,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "paired_sign_flip_p": float(p),
        "class_deltas": [float(values.mean()) for values in class_deltas],
        "anchors_per_class": [int(len(values)) for values in class_deltas],
    }


def holm(pvalues: list[float]) -> list[float]:
    ordered = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for i, index in enumerate(ordered):
        running = max(running, min(1.0, (len(pvalues) - i) * pvalues[index]))
        adjusted[index] = running
    return adjusted.tolist()


def main() -> None:
    rng = np.random.default_rng(20261206)
    records = []
    for case in CASES:
        labels, values = anchor_metrics(case)
        for model in MODELS[1:]:
            for metric in METRICS:
                record = {
                    "case": case,
                    "axis": case.split("_", 1)[0],
                    "model": model,
                    "metric": metric,
                    **paired_summary(labels, values["B0"][metric], values[model][metric], rng),
                }
                records.append(record)
    primary = [record for record in records if record["model"] == "band" and record["metric"] == "slope_error"]
    for record, adjusted in zip(primary, holm([record["paired_sign_flip_p"] for record in primary]), strict=True):
        record["holm_p_six_bands"] = adjusted
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "paired_results.json").write_text(json.dumps({
        "design": "30 held-out anchors per class and band; 4 shared-noise draws per anchor; 5 scan points; 10-step midpoint EMA",
        "unit": "anchor (draws averaged before resampling)",
        "aggregation": "equal weight for each of five jet classes",
        "difference": "candidate minus B0; negative slope_error and absolute_error differences are better",
        "interval": f"{BOOTSTRAPS} class-stratified paired bootstrap draws",
        "p_value": f"{PERMUTATIONS} paired anchor sign-flip permutations, two-sided; Holm adjustment across six band-vs-B0 slope-error tests",
        "results": records,
    }, indent=2) + "\n")
    columns = ("case", "axis", "model", "metric", "baseline_mean", "candidate_mean", "delta", "ci95_low", "ci95_high", "paired_sign_flip_p", "holm_p_six_bands")
    with (DEST / "paired_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    for record in primary:
        print(f"{record['case']}: band - B0 slope error = {record['delta']:+.3f}, 95% CI [{record['ci95_low']:+.3f}, {record['ci95_high']:+.3f}], Holm p={record['holm_p_six_bands']:.4g}")


if __name__ == "__main__":
    main()
