"""Compare matched JetNet30 mass-substructure distributions in two dimensions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, TwoSlopeNorm
import numpy as np
from scipy.stats import spearmanr

from jetnet30_2d_metrics import dependence_histogram, js_divergence


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_model_comparison/outputs"
OUTPUT = RESULTS / "plots/mass_substructure_2d"
SAMPLES = (
    ("test", "Test"),
    ("conditional", "Conditional"),
    ("unconditional", "Unconditional"),
    ("conditional_finetune", "Conditional + FT"),
    ("unconditional_finetune", "Unconditional + FT"),
)
CASES = (
    (2, "top", 7, r"$\tau_{32}$"),
    (3, "W", 6, r"$\tau_{21}$"),
    (4, "Z", 6, r"$\tau_{21}$"),
)
NUM_BINS = 40
DEPENDENCE_BINS = 20


def load_sample(name):
    with np.load(RESULTS / f"observables_{name}.npz") as saved:
        return {key: saved[key] for key in ("observables", "rows", "labels")}


def save_figure(fig, stem):
    for suffix in ("png", "pdf"):
        target = OUTPUT / f"{stem}.{suffix}"
        fig.savefig(target, dpi=180)
        print(f"Wrote {target}")
    plt.close(fig)


def make_density_figure(case, edges, probabilities):
    class_id, class_name, _, tau_label = case
    xedges, yedges = edges
    extent = (xedges[0], xedges[-1], yedges[0], yedges[-1])
    maximum = max(float(p.max()) for p in probabilities.values())
    fig, axes = plt.subplots(1, len(SAMPLES), figsize=(18, 4.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, (name, label) in zip(axes, SAMPLES):
        image = ax.imshow(
            probabilities[name].T, origin="lower", extent=extent, aspect="auto",
            cmap="magma", norm=PowerNorm(gamma=0.5, vmin=0, vmax=maximum),
        )
        ax.set_title(label.replace(" + FT", "\n+ FT"))
        ax.set_xlabel("Jet mass [GeV]")
    axes[0].set_ylabel(tau_label)
    fig.colorbar(image, ax=axes, label="Fraction of jets per bin", shrink=0.78)
    fig.suptitle(f"Class {class_id} ({class_name}): jet mass vs. {tau_label}")
    save_figure(fig, f"class_{class_id}_mass_tau_density")


def make_difference_figure(case, edges, probabilities):
    class_id, class_name, _, tau_label = case
    xedges, yedges = edges
    extent = (xedges[0], xedges[-1], yedges[0], yedges[-1])
    generated = SAMPLES[1:]
    differences = {name: probabilities[name] - probabilities["test"] for name, _ in generated}
    maximum = max(float(np.abs(delta).max()) for delta in differences.values())
    fig, axes = plt.subplots(1, len(generated), figsize=(15, 4.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, (name, label) in zip(axes, generated):
        image = ax.imshow(
            differences[name].T, origin="lower", extent=extent, aspect="auto",
            cmap="coolwarm", norm=TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum),
        )
        ax.set_title(label)
        ax.set_xlabel("Jet mass [GeV]")
    axes[0].set_ylabel(tau_label)
    fig.colorbar(image, ax=axes, label="Model - test fraction per bin", shrink=0.78)
    fig.suptitle(f"Class {class_id} ({class_name}): 2D difference from test")
    save_figure(fig, f"class_{class_id}_mass_tau_difference")


def main():
    samples = {name: load_sample(name) for name, _ in SAMPLES}
    reference = samples["test"]
    for name, sample in samples.items():
        for key in ("rows", "labels"):
            if not np.array_equal(reference[key], sample[key]):
                raise ValueError(f"{name} does not match test {key}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "description": "Common 40x40 bins from the 0.5%-99.5% test quantiles; JS is descriptive, lower is closer",
        "dependence_js_bits": "20x20 JS after rank-transforming each sample's mass and tau axes; exact ties are randomly ordered with a fixed class seed; lower is closer",
        "classes": {},
    }
    for case in CASES:
        class_id, class_name, tau_column, _ = case
        selected = reference["labels"] == class_id
        test_values = reference["observables"][selected][:, [1, tau_column]]
        test_finite = np.isfinite(test_values).all(axis=1)
        lower = np.quantile(test_values[test_finite], 0.005, axis=0)
        upper = np.quantile(test_values[test_finite], 0.995, axis=0)
        edges = (np.linspace(lower[0], upper[0], NUM_BINS + 1), np.linspace(lower[1], upper[1], NUM_BINS + 1))

        counts = {}
        dependence = {}
        metrics = {}
        for name, _ in SAMPLES:
            values = samples[name]["observables"][selected][:, [1, tau_column]]
            finite = np.isfinite(values).all(axis=1)
            counts[name] = np.histogram2d(values[finite, 0], values[finite, 1], bins=edges)[0]
            dependence[name] = dependence_histogram(values, bins=DEPENDENCE_BINS, seed=class_id)
            metrics[name] = {
                "jets": int(len(values)),
                "finite_jets": int(finite.sum()),
                "jets_in_plot_window": int(counts[name].sum()),
                "mass_tau_spearman": float(spearmanr(values[finite, 0], values[finite, 1]).statistic),
            }

        probabilities = {name: hist / hist.sum() for name, hist in counts.items()}
        for name in probabilities:
            metrics[name]["js_bits"] = js_divergence(probabilities["test"], probabilities[name])
            metrics[name]["dependence_js_bits"] = js_divergence(dependence["test"], dependence[name])
        summary["classes"][str(class_id)] = {
            "name": class_name,
            "tau": "tau32" if tau_column == 7 else "tau21",
            "mass_range_GeV": [float(edges[0][0]), float(edges[0][-1])],
            "tau_range": [float(edges[1][0]), float(edges[1][-1])],
            "samples": metrics,
        }
        make_density_figure(case, edges, probabilities)
        make_difference_figure(case, edges, probabilities)
        print(class_name, " ".join(f"{name}: JS={metrics[name]['js_bits']:.3f}, dependence JS={metrics[name]['dependence_js_bits']:.3f}, rho={metrics[name]['mass_tau_spearman']:.3f}" for name, _ in SAMPLES))

    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
