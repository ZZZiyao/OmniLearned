"""Exact binned 2D Wasserstein-1 distances for the JetNet30 comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import wasserstein_distance_nd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_model_comparison/outputs"
OUTPUT = RESULTS / "plots/wasserstein_2d"
SAMPLES = (
    "test",
    "conditional",
    "unconditional",
    "conditional_finetune",
    "unconditional_finetune",
)
MASS_CLASSES = {"2": ("top", 7), "3": ("W", 6), "4": ("Z", 6)}
CLASS_NAMES = ("gluon", "light quark", "top quark", "W boson", "Z boson")


def bin_centers(edges):
    return (edges[:-1] + edges[1:]) / 2


def support(x_edges, y_edges, scale):
    x, y = np.meshgrid(bin_centers(x_edges) / scale[0],
                       bin_centers(y_edges) / scale[1], indexing="ij")
    return np.column_stack((x.ravel(), y.ravel()))


def distance(test, model, positions):
    test = test.ravel()
    model = model.ravel()
    if test.sum() == 0 or model.sum() == 0:
        raise ValueError("Empty histogram")
    used_test = test > 0
    used_model = model > 0
    return float(wasserstein_distance_nd(
        positions[used_test], positions[used_model],
        u_weights=test[used_test], v_weights=model[used_model],
    ))


def load_observables():
    samples = {}
    for key in SAMPLES:
        with np.load(RESULTS / f"observables_{key}.npz") as saved:
            samples[key] = {field: saved[field] for field in ("observables", "labels", "rows")}
    reference = samples["test"]
    for key in SAMPLES[1:]:
        for field in ("labels", "rows"):
            if not np.array_equal(samples[key][field], reference[field]):
                raise ValueError(f"{key} does not match Test {field}")
    return samples


def mass_results(samples, bins):
    summary = json.loads((RESULTS / "plots/mass_substructure_2d/summary.json").read_text())
    reference = samples["test"]
    output = {}
    for class_id, (name, tau_column) in MASS_CLASSES.items():
        selected = reference["labels"] == int(class_id)
        test_values = reference["observables"][selected][:, [1, tau_column]]
        test_values = test_values[np.isfinite(test_values).all(axis=1)]
        scale = np.quantile(test_values, 0.75, axis=0) - np.quantile(test_values, 0.25, axis=0)
        if np.any(scale <= 0):
            raise ValueError(f"Nonpositive Test IQR for class {class_id}")
        case = summary["classes"][class_id]
        edges = (
            np.linspace(*case["mass_range_GeV"], bins + 1),
            np.linspace(*case["tau_range"], bins + 1),
        )
        positions = support(*edges, scale)
        histograms = {}
        for key in SAMPLES:
            values = samples[key]["observables"][selected][:, [1, tau_column]]
            values = values[np.isfinite(values).all(axis=1)]
            histograms[key] = np.histogram2d(values[:, 0], values[:, 1], bins=edges)[0]
        output[class_id] = {"name": name, "test_iqr": scale.tolist(), "distances": {}}
        for key in SAMPLES[1:]:
            start = time.monotonic()
            value = distance(histograms["test"], histograms[key], positions)
            output[class_id]["distances"][key] = value
            print(f"mass {bins}x{bins} class {class_id} {key}: {value:.6f} ({time.monotonic()-start:.1f}s)", flush=True)
    return output


def spatial_results(bins):
    if 80 % bins:
        raise ValueError("Spatial bin count must divide 80")
    with np.load(RESULTS / "plots/aligned_eta_phi/histograms.npz") as saved:
        histograms = {key: saved[key] for key in SAMPLES}
    edges = np.linspace(-0.5, 0.5, bins + 1)
    positions = support(edges, edges, np.ones(2))
    factor = 80 // bins
    output = {}
    for class_id, name in enumerate(CLASS_NAMES):
        counts = {
            key: hist[class_id].reshape(bins, factor, bins, factor).sum(axis=(1, 3))
            for key, hist in histograms.items()
        }
        output[str(class_id)] = {"name": name, "distances": {}}
        for key in SAMPLES[1:]:
            start = time.monotonic()
            value = distance(counts["test"], counts[key], positions)
            output[str(class_id)]["distances"][key] = value
            print(f"spatial {bins}x{bins} class {class_id} {key}: {value:.6f} ({time.monotonic()-start:.1f}s)", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, nargs="+", default=[10, 20])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples = load_observables()
    report = {
        "definition": "Exact 2D Wasserstein-1 between normalized in-window histograms, with Euclidean distance between bin centers",
        "mass_scale": "Divide each axis by its class-specific Test IQR before computing Euclidean ground distance",
        "spatial_scale": "Aligned Delta-eta and Delta-phi are used directly; distance is in angular-coordinate units",
        "mass_window": "Same Test 0.5th to 99.5th percentile limits as the mass-substructure figures",
        "spatial_window": "[-0.5, 0.5] on both axes as in the aligned spatial figures",
        "grids": {},
    }
    for bins in args.bins:
        if bins < 2 or 80 % bins:
            raise ValueError("Bin count must be at least two and divide 80")
        report["grids"][str(bins)] = {
            "mass": mass_results(samples, bins),
            "spatial": spatial_results(bins),
        }
        (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Exact binned 2D Wasserstein-1",
        "",
        "Euclidean optimal transport between weighted 2D bin centers. Histograms are normalized within their plot windows. Mass and tau are divided by the class-specific Test IQR; aligned Delta-eta and Delta-phi use their original units. Lower is closer to Test. Compare within a plot family and class; the mass and spatial units differ.",
        "",
    ]
    for bins, grid in report["grids"].items():
        for family in ("mass", "spatial"):
            lines += [f"## {family.title()}, {bins} x {bins} bins", "",
                      "| Class | Conditional | Unconditional | Conditional + FT | Unconditional + FT |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for class_id, result in grid[family].items():
                values = [f"{result['distances'][key]:.5f}" for key in SAMPLES[1:]]
                lines.append(f"| {class_id} ({result['name']}) | " + " | ".join(values) + " |")
            lines.append("")
    (OUTPUT / "summary.md").write_text("\n".join(lines))
    print(f"Wrote {OUTPUT / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
