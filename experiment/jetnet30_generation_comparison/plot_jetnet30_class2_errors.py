"""Plot all class-2 (top-jet) observables with per-bin statistical errors.

Reads the validated full-test caches from plot_jetnet30_generated.py. Error
bands are sqrt(count) divided by the in-range total and bin width. Ratio bands
use independent Poisson error propagation, so they are descriptive and do not
include correlations from shared jet conditions or histogram normalization.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_jetnet30_generated import COLORS, JET, PARTICLE, SAMPLES, jet_edges


ROOT = Path("experiment/jetnet30_generation_comparison/outputs")
OUTPUT = ROOT / "plots/class_2/errors"
CLASS_ID = 2


def plot_with_errors(name, title, edges, counts, wide=False):
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    test = np.asarray(counts["test"], dtype=np.float64)
    n_test = test.sum()
    if wide:
        fig, (top, ratio_axis) = plt.subplots(
            1, 2, figsize=(14, 6.2),
            gridspec_kw={"width_ratios": [2, 1]}, constrained_layout=True,
        )
    else:
        fig, (top, ratio_axis) = plt.subplots(
            2, 1, figsize=(7.4, 5.8), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True,
        )

    for key in SAMPLES:
        count = np.asarray(counts[key], dtype=np.float64)
        if name == "multiplicity" and key != "test" and not np.array_equal(count, test):
            raise ValueError(f"Multiplicity should be copied from test for {key}")
        total = count.sum()
        density = count / (total * widths)
        error = np.sqrt(count) / (total * widths)
        color = COLORS[key]
        top.stairs(density, edges, color=color, lw=2 if key == "test" else 1.4, label=SAMPLES[key][0])
        top.fill_between(
            edges, np.r_[np.maximum(density - error, 0), max(density[-1] - error[-1], 0)],
            np.r_[density + error, density[-1] + error[-1]],
            step="post", color=color, alpha=0.18 if key == "test" else 0.09, lw=0,
        )
        if key == "test":
            continue
        valid = (test >= 20) & (count > 0)
        ratio = np.full(len(count), np.nan)
        ratio_error = np.full(len(count), np.nan)
        ratio[valid] = (count[valid] / total) / (test[valid] / n_test)
        if name == "multiplicity":
            ratio_error[valid] = 0.0  # Same matched test condition, not independent samples.
        else:
            ratio_error[valid] = ratio[valid] * np.sqrt(1 / count[valid] + 1 / test[valid])
        ratio_axis.plot(centers, ratio, color=color, lw=1.1)
        ratio_axis.fill_between(
            centers, np.maximum(ratio - ratio_error, 0), ratio + ratio_error,
            color=color, alpha=0.11, lw=0,
        )

    top.set(title=f"Top-quark jets (class 2): {title}", ylabel="Density")
    if wide:
        top.set(xlabel=title)
    ratio_axis.set(xlabel=title, ylabel="Gen / test", ylim=(0, 2.5))
    ratio_axis.axhline(1, color="#555555", lw=0.9, ls="--")
    for axis in (top, ratio_axis):
        axis.grid(alpha=0.18)
    top.legend(ncol=2, fontsize=11 if wide else 8)
    if wide:
        for axis in (top, ratio_axis):
            axis.title.set_fontsize(14)
            axis.xaxis.label.set_fontsize(13)
            axis.yaxis.label.set_fontsize(13)
            axis.tick_params(labelsize=11)
    for suffix in ("png", "pdf"):
        stem = f"{name}_wide" if wide else name
        fig.savefig(OUTPUT / f"{stem}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = {}
    for key in SAMPLES:
        with np.load(ROOT / f"observables_{key}.npz") as cached:
            data[key] = {name: cached[name] for name in cached.files}

    reference = data["test"]
    sorted_test_rows = np.sort(reference["rows"])
    for key in list(SAMPLES)[1:]:
        generated = data[key]
        order = np.argsort(generated["rows"])
        if not np.array_equal(generated["rows"][order], sorted_test_rows):
            raise ValueError(f"Source rows do not match test for {key}")
        if not np.array_equal(generated["labels"][order], reference["labels"]):
            raise ValueError(f"Class labels do not match test for {key}")

    for index, (name, title, edges) in enumerate(PARTICLE):
        counts = {key: data[key]["particle_hist"][CLASS_ID + 1, index, : len(edges) - 1] for key in SAMPLES}
        plot_with_errors(name, title, edges, counts)
        plot_with_errors(name, title, edges, counts, wide=True)
    for index, (name, title) in enumerate(JET):
        edges = jet_edges(index, data, CLASS_ID)
        counts = {}
        for key in SAMPLES:
            sample = data[key]
            values = sample["observables"][sample["labels"] == CLASS_ID, index]
            counts[key] = np.histogram(values[np.isfinite(values)], bins=edges)[0]
        plot_with_errors(name, title, edges, counts)
        plot_with_errors(name, title, edges, counts, wide=True)
    print(f"Wrote {len(PARTICLE) + len(JET)} standard and wide error-band plots to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
