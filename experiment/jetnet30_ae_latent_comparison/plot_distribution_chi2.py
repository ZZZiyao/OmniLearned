"""Overlay original/reconstructed JetNet30 observables and compute histogram chi-square."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("AE_2x2", "AE_2x4", "AE_2x8", "AE_4x2", "AE_4x4", "AE_4x8")
OBSERVABLES = (("jet_pt", 0), ("jet_mass", 1), ("multiplicity", 4),
               ("tau21", 6), ("tau32", 7))
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown")


def bin_edges(original: np.ndarray, name: str) -> np.ndarray:
    if name == "multiplicity":
        return np.arange(-0.5, 31.5, 1.0)
    finite = original[np.isfinite(original)]
    if not len(finite):
        raise ValueError(f"No finite original {name}")
    lo, hi = np.quantile(finite, (0.005, 0.995))
    if not hi > lo:
        lo, hi = lo - 0.5, hi + 0.5
    # 60 bins: underflow, 58 visible linear bins, overflow.
    return np.r_[-np.inf, np.linspace(lo, hi, 59), np.inf]


def histogram(values: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, int]:
    finite = values[np.isfinite(values)]
    counts = np.histogram(finite, bins=edges)[0]
    if counts.sum() != len(finite):
        raise ValueError("Histogram failed to include every finite event")
    return counts, len(values) - len(finite)


def chi_square(a: np.ndarray, b: np.ndarray) -> tuple[float, int, float]:
    """Two-sample Pearson chi2 and sample-size-independent shape chi2 distance."""
    na, nb = int(a.sum()), int(b.sum())
    if na == 0 or nb == 0:
        return float("nan"), 0, float("nan")
    pooled = a + b
    used = pooled > 0
    expected_a = na * pooled[used] / (na + nb)
    expected_b = nb * pooled[used] / (na + nb)
    pearson = float(((a[used] - expected_a) ** 2 / expected_a
                     + (b[used] - expected_b) ** 2 / expected_b).sum())
    probability_a, probability_b = a / na, b / nb
    shape = float(0.5 * (((probability_a[used] - probability_b[used]) ** 2)
                         / (probability_a[used] + probability_b[used])).sum())
    return pearson, max(0, int(used.sum()) - 1), shape


def visible_density(counts: np.ndarray, edges: np.ndarray, discrete: bool):
    if discrete:
        return np.arange(31), counts / counts.sum()
    centers = (edges[1:-2] + edges[2:-1]) / 2
    widths = np.diff(edges[1:-1])
    return centers, counts[1:-1] / (counts.sum() * widths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    reconstructed = {}
    reference = None
    for model in MODELS:
        with np.load(args.evaluation_root / model / "paired_observables.npz") as data:
            if reference is None:
                reference = (data["original"].copy(), data["label"].copy(),
                             data["row_id"].copy())
            elif not (np.array_equal(data["original"], reference[0], equal_nan=True)
                      and np.array_equal(data["label"], reference[1])
                      and np.array_equal(data["row_id"], reference[2])):
                raise ValueError(f"{model} was not evaluated on the same test jets")
            reconstructed[model] = data["reconstructed"].copy()
    original, labels, _ = reference
    args.output_dir.mkdir(parents=True)

    records = []
    for group in ("all", *range(5)):
        selected = np.ones(len(labels), bool) if group == "all" else labels == group
        fig, axes = plt.subplots(3, 2, figsize=(16, 16), constrained_layout=True)
        axes = axes.ravel()
        for column, (name, index) in enumerate(OBSERVABLES):
            ax = axes[column]
            target = original[selected, index]
            edges = bin_edges(target, name)
            target_counts, target_invalid = histogram(target, edges)
            x, density = visible_density(target_counts, edges, name == "multiplicity")
            ax.plot(x, density, color="black", lw=2.4, label="original")
            for model, color in zip(MODELS, COLORS, strict=True):
                values = reconstructed[model][selected, index]
                counts, invalid = histogram(values, edges)
                chi2, ndf, shape = chi_square(target_counts, counts)
                x, density = visible_density(counts, edges, name == "multiplicity")
                ax.plot(x, density, color=color, lw=1.2, label=model)
                records.append({
                    "class": group, "observable": name, "model": model,
                    "events": int(selected.sum()),
                    "original_valid": int(target_counts.sum()),
                    "reconstructed_valid": int(counts.sum()),
                    "original_invalid": target_invalid,
                    "reconstructed_invalid": invalid,
                    "bins_used": ndf + 1,
                    "chi2": chi2, "ndf": ndf,
                    "chi2_per_ndf": chi2 / ndf if ndf else float("nan"),
                    "chi2_shape": shape,
                    "display_low": float(edges[1]) if name != "multiplicity" else 0,
                    "display_high": float(edges[-2]) if name != "multiplicity" else 30,
                    "original_underflow": int(target_counts[0]) if name != "multiplicity" else 0,
                    "original_overflow": int(target_counts[-1]) if name != "multiplicity" else 0,
                    "reconstructed_underflow": int(counts[0]) if name != "multiplicity" else 0,
                    "reconstructed_overflow": int(counts[-1]) if name != "multiplicity" else 0,
                })
            ax.set(title=name, xlabel=name, ylabel="Probability density" if name != "multiplicity" else "Probability")
            ax.grid(alpha=0.2)
        axes[-1].axis("off")
        axes[-1].legend(*axes[0].get_legend_handles_labels(), loc="center left", fontsize=10)
        axes[-1].text(0, 0.05,
            "Continuous plots show the original 0.5–99.5% range.\n"
            "Underflow and overflow enter χ² and are recorded in CSV.\n"
            "All six models use the same bins within each class and observable.",
            transform=axes[-1].transAxes, fontsize=9)
        fig.suptitle(f"Original vs reconstructed — {'all classes' if group == 'all' else f'class {group}'}")
        fig.savefig(args.output_dir / f"distributions_{group}.pdf")
        plt.close(fig)

    with (args.output_dir / "chi2.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.output_dir / "METHOD.md").write_text(
        "# Histogram χ² method\n\n"
        "The primary input is the predicted-mask test evaluation. Original and\n"
        "reconstructed histograms use the same bins for all six models within\n"
        "each class and observable. Multiplicity has integer bins 0–30. Each\n"
        "continuous observable has 58 linear bins between the original 0.5th\n"
        "and 99.5th percentiles, plus underflow and overflow bins. Invalid\n"
        "values are excluded from histograms and reported in chi2.csv.\n\n"
        "For bin counts O_i and R_i, E_Oi=N_O(O_i+R_i)/(N_O+N_R) and\n"
        "E_Ri=N_R(O_i+R_i)/(N_O+N_R). The two-sample Pearson statistic is\n"
        "χ²=Σ[(O_i−E_Oi)²/E_Oi+(R_i−E_Ri)²/E_Ri], over nonempty pooled\n"
        "bins; ndf is the number of such bins minus one. Also report the\n"
        "sample-size-independent shape distance 0.5 Σ(p_i−q_i)²/(p_i+q_i),\n"
        "where p and q are normalized bin probabilities (range 0–1).\n\n"
        "The jets are paired original/reconstruction observations, so the\n"
        "usual independent-sample chi-square p-value is not valid. Use χ²/ndf\n"
        "and the shape distance only as descriptive distribution comparisons.\n"
    )
    print(args.output_dir / "chi2.csv", flush=True)


if __name__ == "__main__":
    main()
