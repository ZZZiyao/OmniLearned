"""Draw original plus all six AE reconstructions on the same axes."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from plot_distribution_chi2 import MODELS, OBSERVABLES, COLORS, bin_edges, histogram
from plot_distribution_uncertainty import plotted_counts


HERE = Path(__file__).resolve().parent
ANALYSIS = HERE / "analysis_50ep"
EVAL = Path("/pscratch/sd/x/xziyao/omnilearned_ae_eval_refined")
OUTPUT = ANALYSIS / "all_model_overlays"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    chi_path = ANALYSIS / "distribution_chi2_uncertainty" / "chi2_uncertainty.csv"
    with chi_path.open(newline="") as stream:
        chi = {(r["class"], r["observable"], r["model"]): r for r in csv.DictReader(stream)}

    reference = None
    reconstructed = {}
    for model in MODELS:
        with np.load(EVAL / model / "paired_observables.npz") as data:
            if reference is None:
                reference = (data["original"].copy(), data["label"].copy(), data["row_id"].copy())
            elif not (np.array_equal(data["original"], reference[0], equal_nan=True)
                      and np.array_equal(data["label"], reference[1])
                      and np.array_equal(data["row_id"], reference[2])):
                raise ValueError(f"Mismatched test jets for {model}")
            reconstructed[model] = data["reconstructed"].copy()
    assert reference is not None
    original, labels, _ = reference

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.18})
    for group in ("all", "0", "1", "2", "3", "4"):
        selected = np.ones(len(labels), dtype=bool) if group == "all" else labels == int(group)
        with PdfPages(OUTPUT / f"overlays_{group}.pdf") as pdf:
            for name, index in OBSERVABLES:
                values = original[selected, index]
                edges = bin_edges(values, name)
                original_counts, _ = histogram(values, edges)
                discrete = name == "multiplicity"

                fig = plt.figure(figsize=(12, 7.5))
                ax = fig.add_axes((0.09, 0.36, 0.84, 0.49))
                x, y, _, _ = plotted_counts(original_counts, edges, discrete)
                ax.plot(x, y, color="black", lw=2.6, label="Original", zorder=10)
                rows = []
                for model, color in zip(MODELS, COLORS, strict=True):
                    counts, _ = histogram(reconstructed[model][selected, index], edges)
                    curve_x, curve_y, _, _ = plotted_counts(counts, edges, discrete)
                    ax.plot(curve_x, curve_y, color=color, lw=1.65, label=model)
                    result = chi[(group, name, model)]
                    rows.append((model,
                                 f'{float(result["chi2_per_ndf"]):.1f}',
                                 f'[{float(result["chi2_per_ndf_ci95_low"]):.1f}, '
                                 f'{float(result["chi2_per_ndf_ci95_high"]):.1f}]',
                                 f'{float(result["chi2_shape"]):.4f}'))

                ax.set_xlim(float(np.min(x)), float(np.max(x)))
                ax.set_xlabel(name)
                ax.set_ylabel("Probability" if discrete else "Probability density")
                ax.spines[["top", "right"]].set_visible(False)
                fig.suptitle(f'{name} | {"all classes" if group == "all" else "class " + group}', y=0.99, fontsize=16)
                fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
                           bbox_to_anchor=(0.5, 0.95), ncol=4, fontsize=9, frameon=False)

                table_ax = fig.add_axes((0.17, 0.065, 0.66, 0.25))
                table_ax.axis("off")
                table = table_ax.table(cellText=rows,
                                       colLabels=("Model", "χ²/ndf", "Paired bootstrap 95% CI", "χ² shape"),
                                       cellLoc="center", loc="center")
                table.auto_set_font_size(False)
                table.set_fontsize(8.5)
                table.scale(1, 1.30)
                fig.text(0.5, 0.022,
                         "Curves: empirical distributions with shared bins. Tail bins enter χ² but are outside the plotted range.",
                         ha="center", fontsize=8, color="0.4")
                pdf.savefig(fig)
                plt.close(fig)
        print(OUTPUT / f"overlays_{group}.pdf", flush=True)


if __name__ == "__main__":
    main()
