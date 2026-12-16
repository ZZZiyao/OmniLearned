"""Paired-bootstrap chi-square intervals and uncertainty-aware distribution overlays."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from plot_distribution_chi2 import MODELS, OBSERVABLES, COLORS, bin_edges, histogram, chi_square


def plotted_counts(counts: np.ndarray, edges: np.ndarray, discrete: bool):
    """Return bin centers, marginal density and its approximate 95% interval."""
    total = counts.sum()
    probability = counts / total
    error = 1.96 * np.sqrt(probability * (1 - probability) / total)
    if discrete:
        return np.arange(31), probability, np.maximum(0, probability - error), probability + error
    centers = (edges[1:-2] + edges[2:-1]) / 2
    widths = np.diff(edges[1:-1])
    return (centers, probability[1:-1] / widths,
            np.maximum(0, probability[1:-1] - error[1:-1]) / widths,
            (probability[1:-1] + error[1:-1]) / widths)


def bootstrap_chi2(original: np.ndarray, reconstructed: np.ndarray,
                   edges: np.ndarray, ndf: int, seed: int, draws: int):
    """Resample paired original/reconstructed histogram bins jointly."""
    paired = np.isfinite(original) & np.isfinite(reconstructed)
    a, b = original[paired], reconstructed[paired]
    bins = len(edges) - 1
    ai = np.searchsorted(edges, a, side="right") - 1
    bi = np.searchsorted(edges, b, side="right") - 1
    if not ((ai >= 0) & (ai < bins) & (bi >= 0) & (bi < bins)).all():
        raise ValueError("Nonfinite or out-of-range paired bin")
    joint = np.bincount(ai * bins + bi, minlength=bins * bins).reshape(bins, bins)
    count = len(a)
    if count == 0 or ndf < 1:
        raise ValueError("Too few paired events for bootstrap")
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(count, joint.ravel() / count, size=draws)
    samples = samples.reshape(draws, bins, bins)
    original_bins = samples.sum(axis=2)
    reconstructed_bins = samples.sum(axis=1)
    pooled = original_bins + reconstructed_bins
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pooled > 0,
                         (original_bins - reconstructed_bins) ** 2 / pooled, 0.0)
    chi2 = terms.sum(axis=1)
    return np.quantile(chi2 / ndf, (0.025, 0.975)), np.quantile(chi2 / (2 * count), (0.025, 0.975)), count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=300)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.bootstrap_draws < 100:
        parser.error("bootstrap-draws must be at least 100")

    reference = None
    reconstructed = {}
    for model in MODELS:
        with np.load(args.evaluation_root / model / "paired_observables.npz") as data:
            if reference is None:
                reference = (data["original"].copy(), data["label"].copy(), data["row_id"].copy())
            elif not (np.array_equal(data["original"], reference[0], equal_nan=True)
                      and np.array_equal(data["label"], reference[1])
                      and np.array_equal(data["row_id"], reference[2])):
                raise ValueError(f"{model} evaluation has different test jets")
            reconstructed[model] = data["reconstructed"].copy()
    original, labels, _ = reference
    args.output_dir.mkdir(parents=True)
    records = []

    for group_index, group in enumerate(("all", *range(5))):
        selected = np.ones(len(labels), bool) if group == "all" else labels == group
        with PdfPages(args.output_dir / f"distributions_uncertainty_{group}.pdf") as pdf:
            for observable_index, (name, index) in enumerate(OBSERVABLES):
                target = original[selected, index]
                edges = bin_edges(target, name)
                target_counts, original_invalid = histogram(target, edges)
                discrete = name == "multiplicity"
                fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=False)
                table_rows = []
                for model_index, (model, color) in enumerate(zip(MODELS, COLORS, strict=True)):
                    ax = axes.ravel()[model_index]
                    values = reconstructed[model][selected, index]
                    counts, reconstructed_invalid = histogram(values, edges)
                    chi2, ndf, shape = chi_square(target_counts, counts)
                    interval, shape_interval, paired_events = bootstrap_chi2(
                        target, values, edges, ndf,
                        20261214 + group_index * 100 + observable_index * 10 + model_index,
                        args.bootstrap_draws,
                    )
                    x, p, p_low, p_high = plotted_counts(target_counts, edges, discrete)
                    _, q, q_low, q_high = plotted_counts(counts, edges, discrete)
                    ax.fill_between(x, p_low, p_high, color="black", alpha=0.16, step="mid")
                    ax.fill_between(x, q_low, q_high, color=color, alpha=0.18, step="mid")
                    ax.plot(x, p, color="black", lw=1.8, label="original")
                    ax.plot(x, q, color=color, lw=1.4, label="reconstructed")
                    ax.set(title=model, xlabel=name,
                           ylabel="Probability" if discrete else "Probability density")
                    ax.grid(alpha=0.2)
                    if model_index == 0:
                        ax.legend(fontsize=8)
                    table_rows.append((model, f"{chi2 / ndf:.1f} [{interval[0]:.1f}, {interval[1]:.1f}]",
                                       f"{shape:.4f}", str(ndf)))
                    records.append({
                        "class": group, "observable": name, "model": model,
                        "events": int(selected.sum()), "paired_finite_events": paired_events,
                        "original_invalid": original_invalid,
                        "reconstructed_invalid": reconstructed_invalid,
                        "chi2": chi2, "ndf": ndf, "chi2_per_ndf": chi2 / ndf,
                        "chi2_per_ndf_ci95_low": float(interval[0]),
                        "chi2_per_ndf_ci95_high": float(interval[1]),
                        "chi2_shape": shape,
                        "chi2_shape_ci95_low": float(shape_interval[0]),
                        "chi2_shape_ci95_high": float(shape_interval[1]),
                        "bootstrap_draws": args.bootstrap_draws,
                    })
                fig.suptitle(f"{name}: original vs reconstructed, {'all classes' if group == 'all' else f'class {group}'}\n"
                             "Shaded bands: marginal 95% binomial intervals; χ² intervals: paired bootstrap")
                fig.tight_layout(rect=(0, 0.20, 1, 0.94), h_pad=2.0)
                table_axis = fig.add_axes((0.19, 0.02, 0.62, 0.16))
                table_axis.axis("off")
                table = table_axis.table(
                    cellText=table_rows,
                    colLabels=("Model", "χ²/ndf [paired bootstrap 95% CI]", "χ² shape", "ndf"),
                    cellLoc="center", loc="center",
                )
                table.auto_set_font_size(False)
                table.set_fontsize(8)
                table.scale(1, 1.25)
                pdf.savefig(fig)
                plt.close(fig)

    with (args.output_dir / "chi2_uncertainty.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "METHOD.md").write_text(
        "# Uncertainty definition\n\n"
        "All distributions are from the primary predicted-mask evaluation.\n"
        "All six models use the same original-jet-derived bins within each class\n"
        "and observable; bin definitions and χ² formula are in the earlier\n"
        "distribution_chi2/METHOD.md. Each plot has original and reconstructed\n"
        "marginal 95% normal-approximation binomial uncertainty bands.\n\n"
        f"For χ²/ndf and χ² shape distance, {args.bootstrap_draws} paired bootstrap\n"
        "replicates draw from the observed joint original/reconstructed bin\n"
        "contingency table using a multinomial sample of the same number of\n"
        "paired jets. The reported 95% interval is the 2.5th–97.5th percentile.\n"
        "The ndf is fixed to the observed number of nonempty pooled bins minus one.\n\n"
        "These intervals cover finite test-sample variation conditional on\n"
        "the trained model and fixed validation-chosen mask threshold. They do\n"
        "not include training-seed variability or uncertainty from threshold\n"
        "selection. Original and reconstructed jets are paired, so no ordinary\n"
        "independent-sample chi-square p-value is reported.\n"
    )
    print(args.output_dir / "chi2_uncertainty.csv", flush=True)


if __name__ == "__main__":
    main()
