"""Compare the four full-test generation runs using class-wise 1D W1 distances.

Jet observables use exact cached per-jet values. Particle W1 uses the cached
fixed-bin histograms, so it is approximate and excludes out-of-range tails.
Each W1 is divided by the corresponding test IQR to make unlike variables
comparable. Multiplicity is excluded because it is copied from test conditions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from plot_jetnet30_generated import JET, PARTICLE, SAMPLES


ROOT = Path("experiment/jetnet30_generation_comparison/outputs")
PARTICLE_NAMES = [name for name, _, _ in PARTICLE]
JET_NAMES = [name for name, _ in JET if name not in ("multiplicity", "tau21", "tau32")]
TAU_NAMES = ["tau21", "tau32"]
METHODS = [key for key in SAMPLES if key != "test"]


def histogram_quantile(counts, edges, quantile):
    cumulative = np.r_[0, np.cumsum(counts, dtype=np.float64)]
    cumulative /= cumulative[-1]
    return float(np.interp(quantile, cumulative, edges))


def histogram_w1(left, right, edges):
    left = left.astype(np.float64) / left.sum()
    right = right.astype(np.float64) / right.sum()
    return float(np.sum(np.abs(np.cumsum(left - right)[:-1]) * np.diff(edges)[:-1]))


def main():
    caches = {}
    for key in SAMPLES:
        with np.load(ROOT / f"observables_{key}.npz") as saved:
            caches[key] = {name: saved[name] for name in saved.files}
    reference = caches["test"]
    results = {key: {"label": SAMPLES[key][0], "classes": {}} for key in METHODS}

    for class_id in range(5):
        test_mask = reference["labels"] == class_id
        for key in METHODS:
            generated = caches[key]
            if int(np.sum(generated["labels"] == class_id)) != int(test_mask.sum()):
                raise ValueError(f"Class {class_id} count mismatch in {key}")
            results[key]["classes"][str(class_id)] = {}

        for feature_index, (name, _, edges) in enumerate(PARTICLE):
            test_counts = reference["particle_hist"][class_id + 1, feature_index, : len(edges) - 1]
            test_iqr = histogram_quantile(test_counts, edges, 0.75) - histogram_quantile(test_counts, edges, 0.25)
            for key in METHODS:
                gen_counts = caches[key]["particle_hist"][class_id + 1, feature_index, : len(edges) - 1]
                distance = histogram_w1(test_counts, gen_counts, edges)
                results[key]["classes"][str(class_id)][name] = {
                    "w1": distance,
                    "w1_over_test_iqr": distance / test_iqr,
                    "test_in_range": int(test_counts.sum()),
                    "generated_in_range": int(gen_counts.sum()),
                }

        for feature_index, (name, _) in enumerate(JET):
            if name == "multiplicity":
                continue
            test_values = reference["observables"][test_mask, feature_index]
            if not np.isfinite(test_values).all():
                raise ValueError(f"Nonfinite test values for {name} class {class_id}")
            test_iqr = float(np.quantile(test_values, 0.75) - np.quantile(test_values, 0.25))
            for key in METHODS:
                generated = caches[key]
                gen_values = generated["observables"][generated["labels"] == class_id, feature_index]
                if not np.isfinite(gen_values).all():
                    raise ValueError(f"Nonfinite generated values for {name} class {class_id} in {key}")
                distance = float(wasserstein_distance(test_values, gen_values))
                results[key]["classes"][str(class_id)][name] = {
                    "w1": distance,
                    "w1_over_test_iqr": distance / test_iqr,
                    "test_count": int(len(test_values)),
                    "generated_count": int(len(gen_values)),
                }

    families = {"particle": PARTICLE_NAMES, "jet": JET_NAMES, "tau": TAU_NAMES}
    for key in METHODS:
        scores = results[key]["classes"]
        results[key]["scores"] = {
            family: float(np.mean([scores[str(class_id)][name]["w1_over_test_iqr"]
                                    for class_id in range(5) for name in names]))
            for family, names in families.items()
        }
        results[key]["scores"]["all"] = float(np.mean(list(results[key]["scores"].values())))
        results[key]["scores"]["mass_w1_gev"] = float(np.mean(
            [scores[str(class_id)]["jet_mass"]["w1"] for class_id in range(5)]
        ))

    report = {
        "description": "Class-wise Wasserstein-1 distance from full test data; lower is better",
        "normalization": "Each feature divided by that class's test IQR; each class has equal weight",
        "particle_approximation": "Fixed-bin W1 on in-range cached histograms; excludes a small number of tails",
        "jet_observables": "Exact W1 from per-jet cached values, including all finite values",
        "excluded": "multiplicity: copied from test condition",
        "score_all": "Equal mean of particle, jet, and tau family scores; descriptive, not a standard JetNet metric",
        "methods": results,
    }
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# JetNet30 full-test generation metrics",
        "",
        "Lower W1 is better. Particle W1 is binned and excludes the small out-of-range tails; jet and tau W1 use all per-jet values. Each W1/IQR is normalized by the test IQR of the same feature and class. Scores average five classes equally. Multiplicity is excluded because it is copied from test.",
        "",
        "| Method | Particle mean W1/IQR | Jet mean W1/IQR | Tau mean W1/IQR | Equal-family mean | Jet mass W1 (GeV) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in METHODS:
        s = results[key]["scores"]
        lines.append(f"| {SAMPLES[key][0]} | {s['particle']:.5f} | {s['jet']:.5f} | {s['tau']:.5f} | {s['all']:.5f} | {s['mass_w1_gev']:.4f} |")
    lines.extend(["", "The equal-family mean is a custom summary, not an official JetNet score. Inspect each family and variable before choosing a method.", ""])
    (ROOT / "metrics.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
