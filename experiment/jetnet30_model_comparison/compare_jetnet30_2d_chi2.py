"""Exploratory two-sample Pearson chi-square for JetNet30 2D histograms.

Scores are descriptive. Sparse cells, matched test conditions, and correlated
particles invalidate a naive chi-square p-value, especially for spatial maps.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
from compare_jetnet30_generation_chi2 import two_sample_chi2


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_model_comparison/outputs"
OUTPUT = RESULTS / "plots/chi2_2d"
SAMPLES = (
    "test",
    "conditional",
    "unconditional",
    "conditional_finetune",
    "unconditional_finetune",
)
MASS_CLASSES = {"2": ("top", 7), "3": ("W", 6), "4": ("Z", 6)}
MASS_GRIDS = (10, 20, 40)
SPATIAL_GRIDS = (10, 20, 40, 80)


def load_observables(key):
    with np.load(RESULTS / f"observables_{key}.npz") as saved:
        return {name: saved[name] for name in ("observables", "labels", "rows")}


def compare_histograms(histograms):
    reference = histograms["test"].ravel()
    results = {}
    p = reference / reference.sum()
    for key in SAMPLES[1:]:
        generated = histograms[key].ravel()
        q = generated / generated.sum()
        pooled = p + q
        used = pooled > 0
        result = two_sample_chi2(reference, generated)
        result["triangular_distance"] = float(
            np.sum((p[used] - q[used]) ** 2 / pooled[used])
        )
        results[key] = result
    return results


def mass_results():
    samples = {key: load_observables(key) for key in SAMPLES}
    test = samples["test"]
    for key in SAMPLES[1:]:
        for field in ("labels", "rows"):
            if not np.array_equal(samples[key][field], test[field]):
                raise ValueError(f"{key} does not match Test {field}")
    summary = json.loads((RESULTS / "plots/mass_substructure_2d/summary.json").read_text())
    output = {}
    for class_id, (name, tau_column) in MASS_CLASSES.items():
        case = summary["classes"][class_id]
        ranges = (case["mass_range_GeV"], case["tau_range"])
        selected = test["labels"] == int(class_id)
        output[class_id] = {"name": name, "grids": {}}
        for bins in MASS_GRIDS:
            histograms = {}
            for key in SAMPLES:
                values = samples[key]["observables"][selected][:, [1, tau_column]]
                finite = np.isfinite(values).all(axis=1)
                histograms[key] = np.histogram2d(
                    values[finite, 0], values[finite, 1],
                    bins=bins, range=ranges,
                )[0].astype(np.int64)
            output[class_id]["grids"][str(bins)] = compare_histograms(histograms)
    return output


def spatial_results():
    with np.load(RESULTS / "plots/aligned_eta_phi/histograms.npz") as saved:
        histograms = {key: saved[key] for key in SAMPLES}
    output = {}
    for class_id in range(5):
        output[str(class_id)] = {"grids": {}}
        for bins in SPATIAL_GRIDS:
            factor = 80 // bins
            rebinned = {
                key: hist[class_id].reshape(bins, factor, bins, factor).sum(axis=(1, 3))
                for key, hist in histograms.items()
            }
            output[str(class_id)]["grids"][str(bins)] = compare_histograms(rebinned)
    return output


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {
        "definition": "Two-sample Pearson chi-square homogeneity with expected counts from pooled Test and model bin counts",
        "ndf": "Number of bins with nonzero pooled counts minus one",
        "mass_window": "Same Test 0.5th to 99.5th percentile axis limits as the mass-substructure figures",
        "spatial_window": "Aligned Delta-eta and Delta-phi in [-0.5, 0.5] on both axes, as in the spatial figures",
        "sparse_bin_definition": "A pooled nonempty bin is sparse when either sample's expected count is below five",
        "triangular_distance": "Sum (p_i-q_i)^2/(p_i+q_i) over nonempty bins, with p and q normalized separately inside the plot window",
        "interpretation": "Descriptive shape diagnostic only; no calibrated p-value, especially for within-jet correlated spatial particles and matched generation conditions",
        "mass": mass_results(),
        "spatial": spatial_results(),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Exploratory JetNet30 two-dimensional chi-square",
        "",
        "Two-sample Pearson homogeneity statistic: the pooled Test+model count in each bin sets its expected counts. Ndf is the number of pooled nonempty bins minus one. No p-values are reported. Scores compare shapes only within the same class, plot family, and grid size.",
        "",
    ]
    for family in ("mass", "spatial"):
        lines.extend([f"## {family.title()}", ""])
        grids = MASS_GRIDS if family == "mass" else SPATIAL_GRIDS
        for bins in grids:
            lines.extend([
                f"### {bins} x {bins} bins",
                "",
                "| Class | Conditional | Unconditional | Conditional + FT | Unconditional + FT |",
                "| --- | ---: | ---: | ---: | ---: |",
            ])
            for class_id, case in report[family].items():
                scores = case["grids"][str(bins)]
                values = [f"{scores[key]['chi2_per_ndf']:.2f}" for key in SAMPLES[1:]]
                lines.append(f"| {class_id} | " + " | ".join(values) + " |")
            lines.append("")
        lines.extend([
            "### Triangular distance, 20 x 20 bins",
            "",
            "| Class | Conditional | Unconditional | Conditional + FT | Unconditional + FT |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for class_id, case in report[family].items():
            scores = case["grids"]["20"]
            values = [f"{scores[key]['triangular_distance']:.5f}" for key in SAMPLES[1:]]
            lines.append(f"| {class_id} | " + " | ".join(values) + " |")
        lines.append("")
    lines.extend([
        "The JSON also records in-window sample counts, ndf, and the number of nonempty bins whose expected count is below five. Grid-size changes indicate binning sensitivity. Spatial particle counts are correlated within jets, so the statistic has no standard chi-square sampling interpretation here.",
        "",
    ])
    (OUTPUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
