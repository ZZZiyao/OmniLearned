"""Compare JetNet30 constituent maps after leading-particle alignment.

For each jet, the highest-pT particle is translated to the origin. The second
highest-pT particle is rotated onto +Delta-phi (the vertical axis). A reflection
about that axis places the third highest-pT particle in the +Delta-eta half-plane.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
from jetnet30_2d_metrics import dependence_histogram, js_divergence
from plot_jetnet30_generated import input_files
from plot_jetnet30_models import SAMPLES


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "experiment/jetnet30_model_comparison/outputs/plots/aligned_eta_phi"
CLASS_NAMES = ("gluon", "light quark", "top quark", "W boson", "Z boson")
EDGES = np.linspace(-0.5, 0.5, 81)
CHUNK_SIZE = 2048
DEPENDENCE_BINS = 20


def align_particles(data, counts):
    """Return aligned eta/phi arrays, valid-particle mask, and aligned-jet mask."""
    size, width, _ = data.shape
    valid = np.arange(width)[None, :] < counts[:, None]
    if np.any(~np.isfinite(data[:, :, 2][valid])):
        raise ValueError("A valid particle has non-finite log pT")
    log_pt = np.where(valid, data[:, :, 2], -np.inf)
    order = np.argsort(-log_pt, axis=1, kind="stable")[:, :3]
    row = np.arange(size)

    lead_eta = data[row, order[:, 0], 0]
    lead_phi = data[row, order[:, 0], 1]
    eta = data[:, :, 0] - lead_eta[:, None]
    phi_difference = data[:, :, 1] - lead_phi[:, None]
    phi = np.arctan2(np.sin(phi_difference), np.cos(phi_difference))

    second_eta = eta[row, order[:, 1]]
    second_phi = phi[row, order[:, 1]]
    distance = np.hypot(second_eta, second_phi)
    aligned = (counts >= 3) & np.isfinite(distance) & (distance > 1e-12)
    safe_distance = np.where(aligned, distance, 1.0)

    # R(pi/2 - atan2(second_phi, second_eta)) puts particle 2 on +y.
    cosine = second_phi / safe_distance
    sine = second_eta / safe_distance
    x = eta * cosine[:, None] - phi * sine[:, None]
    y = eta * sine[:, None] + phi * cosine[:, None]

    # Reflection keeps particle 2 on +y and puts particle 3 on the +x side.
    third_x = x[row, order[:, 2]]
    x *= np.where(third_x < 0, -1.0, 1.0)[:, None]

    # These anchors are mathematically zero. Remove rotation roundoff before
    # ranking coordinates, where tiny signed errors would become false structure.
    x[row, order[:, 0]] = 0.0
    y[row, order[:, 0]] = 0.0
    x[row, order[:, 1]] = 0.0

    if np.any(aligned):
        chosen = row[aligned]
        if (
            np.max(np.abs(x[chosen, order[aligned, 0]])) > 1e-10
            or np.max(np.abs(y[chosen, order[aligned, 0]])) > 1e-10
            or np.max(np.abs(x[chosen, order[aligned, 1]])) > 1e-10
            or np.min(y[chosen, order[aligned, 1]]) <= 0
            or np.min(x[chosen, order[aligned, 2]]) < -1e-10
        ):
            raise AssertionError("Leading-particle alignment failed")
    return x, y, valid, aligned


def process_sample(key):
    _, _, expected_solver, expected_steps = SAMPLES[key]
    hist = np.zeros((5, len(EDGES) - 1, len(EDGES) - 1), np.int64)
    jets = np.zeros(5, np.int64)
    aligned_jets = np.zeros(5, np.int64)
    particles = np.zeros(5, np.int64)
    coordinates = [[] for _ in CLASS_NAMES]
    for path in input_files(key, SAMPLES):
        with h5py.File(path) as source:
            if expected_solver is not None and (
                source.attrs.get("solver") != expected_solver
                or source.attrs.get("nsteps") != expected_steps
            ):
                raise ValueError(f"Unexpected solver or nsteps in {path}")
            for start in range(0, len(source["data"]), CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, len(source["data"]))
                data = np.asarray(source["data"][start:stop], np.float64)
                labels = np.asarray(source["pid"][start:stop], np.int8)
                global_features = np.asarray(source["global"][start:stop], np.float32)
                counts = np.rint(global_features[:, -1] * 100).astype(np.int64)
                if np.any((counts < 0) | (counts > data.shape[1])):
                    raise ValueError(f"Invalid particle count in {path} rows {start}:{stop}")
                if np.any((labels < 0) | (labels >= 5)):
                    raise ValueError(f"Invalid jet class in {path} rows {start}:{stop}")
                x, y, valid, aligned = align_particles(data, counts)
                finite = np.isfinite(x) & np.isfinite(y)
                for class_id in range(5):
                    class_jets = labels == class_id
                    jets[class_id] += class_jets.sum()
                    aligned_jets[class_id] += (class_jets & aligned).sum()
                    selected = class_jets[:, None] & aligned[:, None] & valid & finite
                    particles[class_id] += selected.sum()
                    selected_x = x[selected]
                    selected_y = y[selected]
                    coordinates[class_id].append(np.column_stack((selected_x, selected_y)))
                    hist[class_id] += np.histogram2d(selected_x, selected_y, bins=(EDGES, EDGES))[0].astype(np.int64)
        print(f"{key}: processed {path.name}", flush=True)

    rank_correlation = np.empty(5, np.float64)
    dependence = np.empty((5, DEPENDENCE_BINS, DEPENDENCE_BINS), np.float64)
    for class_id in range(5):
        values = np.concatenate(coordinates[class_id])
        rank_correlation[class_id] = spearmanr(values[:, 0], values[:, 1]).statistic
        dependence[class_id] = dependence_histogram(
            values, bins=DEPENDENCE_BINS, seed=class_id
        )
        coordinates[class_id].clear()
    return hist, jets, aligned_jets, particles, rank_correlation, dependence


def draw_class(class_id, histograms):
    probabilities = {key: histograms[key][class_id] / histograms[key][class_id].sum() for key in SAMPLES}
    maximum = max(float(probability.max()) for probability in probabilities.values())
    fig, axes = plt.subplots(1, len(SAMPLES), figsize=(18, 4.3), sharex=True, sharey=True, constrained_layout=True)
    for ax, (key, sample) in zip(axes, SAMPLES.items()):
        image = ax.imshow(
            np.maximum(probabilities[key].T, 1e-6),
            origin="lower",
            extent=(EDGES[0], EDGES[-1], EDGES[0], EDGES[-1]),
            aspect="equal",
            cmap="magma",
            norm=LogNorm(vmin=1e-6, vmax=maximum),
        )
        label = sample[0].replace(" + fine-tune", "\n+ fine-tune")
        ax.set_title(label)
        ax.axhline(0, color="white", linewidth=0.5, alpha=0.5)
        ax.axvline(0, color="white", linewidth=0.5, alpha=0.5)
        ax.set_xlabel(r"Aligned $\Delta\eta$")
    axes[0].set_ylabel(r"Aligned $\Delta\phi$")
    fig.colorbar(image, ax=axes, label="Fraction of particles per bin (log scale)", shrink=0.78)
    fig.suptitle(
        f"Class {class_id} ({CLASS_NAMES[class_id]}): leading at origin, second on +y, third on +x side"
    )
    for extension in ("png", "pdf"):
        target = OUTPUT / f"class_{class_id}_aligned_eta_phi.{extension}"
        fig.savefig(target, dpi=180)
        print(f"Wrote {target}")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    histograms = {}
    counts = {}
    rank_correlations = {}
    dependence_histograms = {}
    for key in SAMPLES:
        hist, jets, aligned_jets, particles, rank_correlation, dependence = process_sample(key)
        histograms[key] = hist
        counts[key] = (jets, aligned_jets, particles)
        rank_correlations[key] = rank_correlation
        dependence_histograms[key] = dependence

    reference_jets = counts["test"][0]
    for key in SAMPLES:
        if not np.array_equal(counts[key][0], reference_jets):
            raise ValueError(f"{key} class counts differ from test")

    metrics = {key: {} for key in SAMPLES}
    for class_id in range(5):
        test = histograms["test"][class_id].astype(np.float64)
        test /= test.sum()
        for key in SAMPLES:
            jets, aligned_jets, particles = counts[key]
            model = histograms[key][class_id].astype(np.float64)
            in_range = int(model.sum())
            model /= model.sum()
            metrics[key][str(class_id)] = {
                "jets": int(jets[class_id]),
                "aligned_jets": int(aligned_jets[class_id]),
                "particles": int(particles[class_id]),
                "particles_in_plot_window": in_range,
                "js_bits": js_divergence(test, model),
                "eta_phi_spearman": float(rank_correlations[key][class_id]),
                "dependence_js_bits": js_divergence(
                    dependence_histograms["test"][class_id], dependence_histograms[key][class_id]
                ),
            }
        draw_class(class_id, histograms)
        print(
            f"Class {class_id}: "
            + ", ".join(f"{key}={metrics[key][str(class_id)]['js_bits']:.4f}" for key in SAMPLES if key != "test"),
            flush=True,
        )

    np.savez_compressed(OUTPUT / "histograms.npz", **histograms)
    (OUTPUT / "summary.json").write_text(
        json.dumps(
            {
                "alignment": "Leading particle at (0,0); second at +Delta-phi; third in +Delta-eta half-plane",
                "pT_rank": "Descending log pT among true particles; padding excluded using global multiplicity",
                "histogram_edges": [float(EDGES[0]), float(EDGES[-1]), len(EDGES) - 1],
                "js": "Two-sample Jensen-Shannon divergence in bits on normalized in-window particle histograms; lower is closer",
                "rank_correlation": "Spearman correlation of all finite aligned particle Delta-eta and Delta-phi coordinates, pooled by jet class; leading-particle origin ties included",
                "dependence_js_bits": "20x20 JS after rank-transforming both aligned coordinates within each sample and class; exact ties are independently randomly ordered with a fixed class seed; all finite aligned particles included; lower is closer",
                "samples": metrics,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
