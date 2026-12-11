"""Matched, descriptive distribution distances for JetNet30 tau-band models."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance


HERE = Path(__file__).resolve().parent
QUALITY = HERE / "outputs" / "quality"
SELECTIONS = HERE / "outputs" / "selections"
DEST = HERE / "outputs" / "generation_quality_analysis"
CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
JET = ("jet_pt", "jet_mass", "jet_width", "jet_ptd", "multiplicity", "mass_over_pt", "tau21", "tau32")
PARTICLE = ("delta_eta", "delta_phi", "log_pt", "log_energy")
MODELS = ("B0", "band", "R1/3", "W2")


def load(sample: str) -> dict[str, np.ndarray]:
    name = {"R1/3": "random_third", "W2": "cond_mlp_x2"}.get(sample, sample)
    with np.load(QUALITY / f"observables_{name}.npz", allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def normalized_w1(test: np.ndarray, generated: np.ndarray) -> tuple[float, float]:
    test = test[np.isfinite(test)]
    finite = generated[np.isfinite(generated)]
    if not len(test) or not len(finite):
        return float("nan"), float("nan")
    q25, q75 = np.quantile(test, (0.25, 0.75))
    scale = float(q75 - q25)
    if scale <= 0:
        raise ValueError("Test observable has no interquartile range")
    return float(wasserstein_distance(test, finite) / scale), float(len(finite) / len(generated))


def total_variation(test: np.ndarray, generated: np.ndarray) -> float:
    if test.sum() <= 0 or generated.sum() <= 0:
        raise ValueError("Empty particle histogram")
    return float(0.5 * np.abs(test / test.sum() - generated / generated.sum()).sum())


def main() -> None:
    data = {sample: load(sample) for sample in ("test", "B0", "R1/3", "W2", *CASES)}
    if not np.array_equal(data["test"]["rows"], np.arange(len(data["test"]["rows"]))):
        raise ValueError("Test cache is not in source-row order")
    records = []
    for case_index, case in enumerate(CASES):
        rows = np.load(SELECTIONS / case / "test.npy", allow_pickle=False).astype(np.int64)
        if not np.array_equal(data[case]["rows"], rows):
            raise ValueError(f"Band cache has wrong rows: {case}")
        test_labels = data["test"]["labels"][rows]
        for model in MODELS:
            sample = case if model == "band" else model
            indices = np.arange(len(rows)) if model == "band" else rows
            if not np.array_equal(data[sample]["labels"][indices], test_labels):
                raise ValueError(f"Labels differ for {case}/{model}")
        for cls in range(5):
            selected = rows[test_labels == cls]
            local = np.flatnonzero(test_labels == cls)
            for feature_index, feature in enumerate(JET):
                if feature == "multiplicity":
                    continue  # copied directly from test condition
                reference = data["test"]["observables"][selected, feature_index]
                scores = {}
                validity = {}
                for model in MODELS:
                    sample = case if model == "band" else model
                    indices = local if model == "band" else selected
                    scores[model], validity[model] = normalized_w1(
                        reference, data[sample]["observables"][indices, feature_index]
                    )
                for model in MODELS[1:]:
                    records.append({
                        "case": case, "class": cls, "kind": "jet", "feature": feature,
                        "model": model, "test_events": len(selected),
                        "distance": scores[model], "B0_distance": scores["B0"],
                        "delta_vs_B0": scores[model] - scores["B0"],
                        "valid_fraction": validity[model],
                        "B0_valid_fraction": validity["B0"],
                    })
            for feature_index, feature in enumerate(PARTICLE):
                reference = data["test"]["particle_hist"][case_index, cls, feature_index]
                scores = {}
                for model in MODELS:
                    sample = case if model == "band" else model
                    scores[model] = total_variation(
                        reference, data[sample]["particle_hist"][case_index, cls, feature_index]
                    )
                for model in MODELS[1:]:
                    records.append({
                        "case": case, "class": cls, "kind": "particle", "feature": feature,
                        "model": model, "test_events": len(selected),
                        "distance": scores[model], "B0_distance": scores["B0"],
                        "delta_vs_B0": scores[model] - scores["B0"],
                        "valid_fraction": "", "B0_valid_fraction": "",
                    })
    DEST.mkdir(parents=True, exist_ok=True)
    columns = ("case", "class", "kind", "feature", "model", "test_events", "distance", "B0_distance", "delta_vs_B0", "valid_fraction", "B0_valid_fraction")
    with (DEST / "distances.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    summary = []
    for case in CASES:
        target = case.split("_", 1)[0]
        for model in MODELS[1:]:
            for kind, subset in (
                ("jet", [r for r in records if r["case"] == case and r["model"] == model and r["kind"] == "jet"]),
                ("particle", [r for r in records if r["case"] == case and r["model"] == model and r["kind"] == "particle"]),
                ("target_tau", [r for r in records if r["case"] == case and r["model"] == model and r["feature"] == target]),
                ("other_jet", [r for r in records if r["case"] == case and r["model"] == model and r["kind"] == "jet" and r["feature"] != target]),
            ):
                differences = np.asarray([r["delta_vs_B0"] for r in subset], dtype=float)
                if not np.isfinite(differences).all():
                    raise ValueError(f"Non-finite distance for {case}/{model}/{kind}")
                summary.append({
                    "case": case, "model": model, "feature_group": kind,
                    "cells": len(subset), "better_than_B0": int(np.count_nonzero(differences < 0)),
                    "worse_than_B0": int(np.count_nonzero(differences > 0)),
                    "mean_delta": float(differences.mean()),
                    "median_delta": float(np.median(differences)),
                    "mean_B0_distance": float(np.mean([r["B0_distance"] for r in subset])),
                    "mean_model_distance": float(np.mean([r["distance"] for r in subset])),
                })
    with (DEST / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (DEST / "method.json").write_text(json.dumps({
        "comparison": "matching class and held-out tau band; B0 and band evaluated on identical source rows",
        "jet_distance": "1D Wasserstein distance divided by test interquartile range; multiplicity excluded because copied from condition",
        "particle_distance": "total variation between fixed-bin histograms; four stored particle features",
        "interpretation": "negative delta means closer to matched test distribution; descriptive one-dimensional distances, no uncertainty or multivariate claim",
    }, indent=2) + "\n")
    for item in summary:
        if item["model"] == "band":
            print(f"{item['case']:13s} {item['feature_group']:10s}: {item['better_than_B0']:2d}/{item['cells']:2d} closer, mean delta {item['mean_delta']:+.4f}")


if __name__ == "__main__":
    main()
