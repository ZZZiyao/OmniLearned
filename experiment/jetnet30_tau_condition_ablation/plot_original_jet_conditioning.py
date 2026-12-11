"""Compare generated tau with the exact original test jet supplying conditions."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "quality"
CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
MODELS = ("B0", "band", "R1/3", "W2")
LABELS = {"B0": "B0", "band": "Band", "R1/3": "R1/3", "W2": "W2"}
COLORS = {"B0": "#0072B2", "band": "#D55E00", "R1/3": "#CC79A7", "W2": "#009E73"}


def source_errors(data: dict, case: str, selected: np.ndarray, conditions: np.ndarray) -> tuple[dict, list[dict]]:
    axis = case.split("_", 1)[0]
    cond_col, obs_col = (2, 6) if axis == "tau21" else (3, 7)
    original_condition = conditions[selected, cond_col].astype(np.float64)
    original_observable = data["test"]["observables"][selected, obs_col].astype(np.float64)
    original_labels = data["test"]["labels"][selected]
    if not np.isfinite(original_condition).all() or not np.isfinite(original_observable).all():
        raise ValueError(f"Non-finite original tau for {case}")
    results = {}
    records = []
    for model in MODELS:
        sample = case if model == "band" else model
        rows = np.arange(len(selected)) if model == "band" else selected
        if not np.array_equal(data[sample]["labels"][rows], original_labels):
            raise ValueError(f"Source jet labels do not match {case}/{model}")
        generated = data[sample]["observables"][rows, obs_col].astype(np.float64)
        if not np.isfinite(generated).all():
            raise ValueError(f"Non-finite generated tau for {case}/{model}")
        delta = generated - original_condition
        results[model] = {}
        for cls in range(5):
            chosen = original_labels == cls
            absolute = np.abs(delta[chosen])
            reference_delta = np.abs(generated[chosen] - original_observable[chosen])
            if not chosen.any():
                raise ValueError(f"Empty class {cls} in {case}")
            results[model][cls] = absolute
            records.append({
                "case": case, "class": cls, "model": LABELS[model],
                "source_jets": int(chosen.sum()),
                "median_absolute_tau_error_vs_condition": float(np.median(absolute)),
                "p90_absolute_tau_error_vs_condition": float(np.quantile(absolute, 0.9)),
                "mean_absolute_tau_error_vs_condition": float(absolute.mean()),
                "mean_signed_tau_error_vs_condition": float(delta[chosen].mean()),
                "median_absolute_tau_error_vs_recomputed_original": float(np.median(reference_delta)),
                "mean_absolute_condition_vs_recomputed_original": float(np.mean(np.abs(
                    original_condition[chosen] - original_observable[chosen]
                ))),
            })
    return results, records


def append_original_jet_pages(pdf, data: dict, rows_by_case: dict[str, np.ndarray],
                              test_conditions: np.ndarray) -> int:
    from matplotlib import pyplot as plt

    by_case = {}
    records = []
    for case in CASES:
        result, current = source_errors(data, case, rows_by_case[case], test_conditions)
        by_case[case] = result
        records.extend(current)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "paired_original_jet_tau_errors.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    for axis, page in (("tau32", 24), ("tau21", 25)):
        cases = [case for case in CASES if case.startswith(axis)]
        fig, panels = plt.subplots(1, 3, figsize=(13.333, 7.5), sharex=True,
                                   sharey=True, facecolor="white")
        axis_label = r"$\tau_{32}$" if axis == "tau32" else r"$\tau_{21}$"
        fig.suptitle(f"Original-jet conditions: absolute {axis_label} error in generated jets",
                     fontsize=19, weight="bold", y=0.96)
        xmax = max(float(np.quantile(values, 0.99)) for case in cases
                   for model in MODELS for values in by_case[case][model].values())
        grid = np.linspace(0, xmax, 250)
        table_rows = []
        for ax, case in zip(panels, cases, strict=True):
            ax.set_title(case.split("_", 1)[1].capitalize(), fontsize=14)
            medians = []
            for model in MODELS:
                groups = by_case[case][model]
                cdf = np.mean([
                    np.searchsorted(np.sort(groups[cls]), grid, side="right") / len(groups[cls])
                    for cls in range(5)
                ], axis=0)
                ax.plot(grid, cdf, color=COLORS[model], linewidth=1.8, label=LABELS[model])
                medians.append(np.mean([np.median(groups[cls]) for cls in range(5)]))
            table_rows.append([case.split("_", 1)[1].capitalize(), *(f"{value:.3f}" for value in medians)])
            ax.grid(alpha=0.2)
            ax.set_xlabel(rf"$|{axis_label[1:-1]}^{{\rm gen}}-{axis_label[1:-1]}^{{\rm input}}|$")
        panels[0].set_ylabel("Fraction of test jets below error threshold\n(equal class weight)")
        handles, labels = panels[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.85),
                   ncol=4, frameon=False, fontsize=10)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.40, wspace=0.12)
        table_ax = fig.add_axes((0.21, 0.115, 0.58, 0.155))
        table_ax.axis("off")
        table = table_ax.table(cellText=table_rows,
                               colLabels=("Tau band", "B0", "Band", "R1/3", "W2"),
                               cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1, 1.4)
        for column in range(5):
            table[0, column].set_facecolor("#DCE7F1")
            table[0, column].set_text_props(weight="bold")
        fig.text(0.21, 0.29, "Mean of five class median absolute errors:", fontsize=10, weight="bold")
        fig.text(0.05, 0.065, "Each source test jet supplies its exact five conditions and class; one generated draw per model. Curves average five class CDFs equally.",
                 fontsize=9, color="#555555")
        fig.text(0.05, 0.035, "This tests conditional agreement of observables, not recovery of the original particle configuration. Full per-class scores: outputs/quality/paired_original_jet_tau_errors.csv.",
                 fontsize=8.5, color="#555555")
        fig.text(0.985, 0.025, str(page), ha="right", fontsize=9, color="#888888")
        pdf.savefig(fig)
        plt.close(fig)
    return 2
