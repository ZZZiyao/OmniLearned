"""Append paired tau-response diagnostics to the compact quality PDF.

Each scan uses the same 30 test anchors per class, four shared-noise draws,
and five in-band condition values for all four models. Bootstrap resampling
uses anchors as units and gives equal weight to the five jet classes.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "outputs" / "generation"
DEST = HERE / "outputs" / "response_analysis"
CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
MODELS = ("B0", "band", "R1/3", "W2")
DISPLAY = {"B0": "B0", "band": "Band", "R1/3": "R1/3", "W2": "W2"}
COLORS = {"B0": "#0072B2", "band": "#D55E00", "R1/3": "#CC79A7", "W2": "#009E73"}
CLASSES = ("gluon", "light quark", "top quark", "W boson", "Z boson")
BOOTSTRAPS = 2000


def load_scan(case: str) -> dict:
    axis = case.split("_", 1)[0]
    column = 2 if axis == "tau21" else 3
    target = 6 if axis == "tau21" else 7
    other = 7 if target == 6 else 6
    with np.load(SOURCE / f"{case}.npz", allow_pickle=False) as raw:
        rows = np.unique(raw["row"])
        if len(rows) != 150:
            raise ValueError(f"Expected 150 response anchors for {case}")
        result = {"case": case}
        reference = None
        for model in MODELS:
            selected = raw["model"] == model
            if np.count_nonzero(selected) != 150 * 4 * 5:
                raise ValueError(f"Incomplete {case}/{model} response scan")
            order = np.lexsort((raw["point"][selected], raw["draw"][selected], raw["row"][selected]))
            shape = (150, 4, 5)
            observed_rows = raw["row"][selected][order].reshape(shape)
            draws = raw["draw"][selected][order].reshape(shape)
            points = raw["point"][selected][order].reshape(shape)
            labels = raw["label"][selected][order].reshape(shape)
            conditions = raw["conditions"][selected][order].reshape(*shape, 5)
            observables = raw["observables"][selected][order].reshape(*shape, -1)
            if not np.array_equal(observed_rows, np.broadcast_to(rows[:, None, None], shape)):
                raise ValueError(f"Unpaired rows in {case}/{model}")
            if not np.array_equal(draws, np.broadcast_to(np.arange(4)[None, :, None], shape)):
                raise ValueError(f"Unpaired draws in {case}/{model}")
            if not np.array_equal(points, np.broadcast_to(np.arange(5)[None, None, :], shape)):
                raise ValueError(f"Missing scan point in {case}/{model}")
            anchor_labels = labels[:, 0, 0]
            if not np.array_equal(labels, np.broadcast_to(anchor_labels[:, None, None], shape)):
                raise ValueError(f"Inconsistent class labels in {case}/{model}")
            if any(np.count_nonzero(anchor_labels == cls) != 30 for cls in range(5)):
                raise ValueError(f"Expected 30 anchors per class in {case}/{model}")
            if not np.isfinite(conditions).all() or not np.isfinite(observables[..., [target, other]]).all():
                raise ValueError(f"Non-finite response in {case}/{model}")
            if reference is None:
                reference = conditions
                result["labels"] = anchor_labels
            elif not np.array_equal(reference, conditions) or not np.array_equal(result["labels"], anchor_labels):
                raise ValueError(f"Models lack matched conditions or classes in {case}")
            x = conditions[..., column].astype(np.float64)
            y = observables[..., target].astype(np.float64)
            other_y = observables[..., other].astype(np.float64)
            dx = x - x.mean(axis=2, keepdims=True)
            denominator = np.square(dx).sum(axis=2)
            span = x[..., -1] - x[..., 0]
            if np.any(denominator <= 0) or np.any(span <= 0):
                raise ValueError(f"Degenerate requested-tau scan in {case}/{model}")
            target_slope = (dx * (y - y.mean(axis=2, keepdims=True))).sum(axis=2) / denominator
            other_slope = (dx * (other_y - other_y.mean(axis=2, keepdims=True))).sum(axis=2) / denominator
            result[model] = {
                "target_slope": target_slope.mean(axis=1),
                "off_target_abs_slope": np.abs(other_slope).mean(axis=1),
                "curve": ((y - y[..., 2:3]) / span[..., None]).mean(axis=1),
            }
            if model == "B0":
                result["requested_curve"] = ((x - x[..., 2:3]) / span[..., None]).mean(axis=1)
    return result


def bootstrap_mean(values: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Equal-class mean and class-stratified anchor bootstrap interval."""
    groups = [values[labels == cls] for cls in range(5)]
    observed = float(np.mean([group.mean() for group in groups]))
    samples = np.mean([
        group[rng.integers(0, len(group), size=(BOOTSTRAPS, len(group)))].mean(axis=1)
        for group in groups
    ], axis=0)
    lo, hi = np.quantile(samples, (0.025, 0.975))
    return observed, float(lo), float(hi)


def bootstrap_class(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    observed = float(values.mean())
    samples = values[rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))].mean(axis=1)
    lo, hi = np.quantile(samples, (0.025, 0.975))
    return observed, float(lo), float(hi)


def make_summaries(scans: dict[str, dict]) -> tuple[dict, dict]:
    rng = np.random.default_rng(20261207)
    metrics = {}
    curves = {}
    metric_rows = []
    curve_rows = []
    for case in CASES:
        scan = scans[case]
        labels = scan["labels"]
        metrics[case] = {}
        curves[case] = {}
        for model in MODELS:
            metrics[case][model] = {}
            for metric in ("target_slope", "off_target_abs_slope"):
                values = scan[model][metric]
                by_class = {cls: bootstrap_class(values[labels == cls], rng) for cls in range(5)}
                overall = bootstrap_mean(values, labels, rng)
                metrics[case][model][metric] = {"classes": by_class, "overall": overall}
                for cls, estimate in [*by_class.items(), ("all", overall)]:
                    metric_rows.append({
                        "case": case, "class": cls, "model": model, "metric": metric,
                        "mean": estimate[0], "ci95_low": estimate[1], "ci95_high": estimate[2],
                    })
            curves[case][model] = []
            for point in range(5):
                requested = float(np.mean([
                    scan["requested_curve"][labels == cls, point].mean() for cls in range(5)
                ]))
                estimate = bootstrap_mean(scan[model]["curve"][:, point], labels, rng)
                curves[case][model].append((requested, *estimate))
                curve_rows.append({
                    "case": case, "model": model, "point": point,
                    "requested_change_per_span": requested,
                    "generated_change_mean": estimate[0],
                    "ci95_low": estimate[1], "ci95_high": estimate[2],
                })
    DEST.mkdir(parents=True, exist_ok=True)
    for filename, records in (
        ("interpretability_summary.csv", metric_rows),
        ("response_curve_summary.csv", curve_rows),
    ):
        with (DEST / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return metrics, curves


def append_interpretability_pages(pdf) -> int:
    """Draw five additional pages and return their count."""
    from matplotlib import pyplot as plt

    scans = {case: load_scan(case) for case in CASES}
    metrics, curves = make_summaries(scans)
    paired = json.loads((DEST / "paired_results.json").read_text())["results"]
    paired_slopes = {(row["case"], row["model"]): row for row in paired if row["metric"] == "slope_error"}
    if len(paired_slopes) != len(CASES) * 3:
        raise ValueError("Incomplete paired slope-error analysis")

    for axis in ("tau32", "tau21"):
        fig, panels = plt.subplots(1, 3, figsize=(13.333, 7.5), sharey=True, facecolor="white")
        axis_label = r"$\tau_{32}$" if axis == "tau32" else r"$\tau_{21}$"
        fig.suptitle(f"{axis_label}: local response slope by jet class",
                     fontsize=20, weight="bold", y=0.94)
        for panel, band in zip(panels, ("low", "middle", "high"), strict=True):
            case = f"{axis}_{band}"
            panel.axhline(1, color="#333333", linestyle="--", linewidth=1.3, label="ideal = 1")
            for m, model in enumerate(MODELS):
                estimates = [metrics[case][model]["target_slope"]["classes"][cls] for cls in range(5)]
                mean = np.array([item[0] for item in estimates])
                low = mean - np.array([item[1] for item in estimates])
                high = np.array([item[2] for item in estimates]) - mean
                panel.errorbar(np.arange(5) + (m - 1.5) * 0.17, mean, yerr=(low, high),
                               fmt="o", color=COLORS[model], capsize=2, markersize=5,
                               linewidth=1.2, label=DISPLAY[model])
            panel.set_title(band.capitalize(), fontsize=15)
            panel.set_xticks(range(5), ("g", "q", "t", "W", "Z"))
            panel.set_xlim(-0.55, 4.55)
            panel.grid(axis="y", alpha=0.2)
            panel.set_xlabel("Jet class")
        panels[0].set_ylabel(r"$\Delta\tau_{\rm generated}/\Delta\tau_{\rm requested}$")
        handles, labels = panels[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.105), ncol=5,
                   frameon=False, fontsize=10)
        fig.text(0.05, 0.035, "Each point: mean of 30 anchor slopes (4 draws averaged per anchor); bars: 95% anchor bootstrap. g/q/t/W/Z = gluon/light/top/W/Z.",
                 fontsize=9, color="#555555")
        fig.text(0.985, 0.025, str(20 if axis == "tau32" else 21), ha="right", fontsize=9, color="#888888")
        fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.21, wspace=0.15)
        pdf.savefig(fig)
        plt.close(fig)

    fig, panels = plt.subplots(2, 3, figsize=(13.333, 7.5), facecolor="white")
    fig.suptitle("Local response curves: change relative to the center scan point",
                 fontsize=19, weight="bold", y=0.96)
    for panel, case in zip(panels.flat, CASES, strict=True):
        title = case.replace("_", " ").replace("tau32", r"$\tau_{32}$").replace("tau21", r"$\tau_{21}$")
        panel.set_title(title, fontsize=12)
        panel.plot((-0.65, 0.65), (-0.65, 0.65), color="#444444", linestyle="--", linewidth=1.1,
                   label="ideal")
        for model in MODELS:
            points = np.asarray(curves[case][model])
            panel.plot(points[:, 0], points[:, 1], "o-", color=COLORS[model],
                       markersize=3.5, linewidth=1.4, label=DISPLAY[model])
            panel.fill_between(points[:, 0], points[:, 2], points[:, 3],
                               color=COLORS[model], alpha=0.09, linewidth=0)
        panel.grid(alpha=0.2)
        panel.set_xlim(-0.65, 0.65)
        panel.set_ylim(-0.65, 0.65)
    for panel in panels[1]:
        panel.set_xlabel("Requested change / scan span")
    for panel in panels[:, 0]:
        panel.set_ylabel("Generated change / scan span")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.085), ncol=5,
               frameon=False, fontsize=9)
    fig.text(0.05, 0.025, "Center subtraction removes each anchor's offset. Five classes have equal weight; shaded bands: 95% anchor bootstrap.",
             fontsize=9, color="#555555")
    fig.text(0.985, 0.025, "22", ha="right", fontsize=9, color="#888888")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.18, hspace=0.37, wspace=0.25)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13.333, 7.5), facecolor="white")
    fig.suptitle("Paired change in target response-slope error", fontsize=20, weight="bold", y=0.96)
    ax.axvline(0, color="#333333", linewidth=1.2)
    labels = []
    positions = []
    for i, case in enumerate(CASES):
        for j, model in enumerate(MODELS[1:]):
            row = paired_slopes[case, model]
            y = 17 - (i * 3 + j)
            if i % 2 == 0:
                ax.axhspan(y - 0.5, y + 0.5, color="#F2F5F8", zorder=0)
            ax.errorbar(row["delta"], y,
                        xerr=([row["delta"] - row["ci95_low"]], [row["ci95_high"] - row["delta"]]),
                        fmt="o", color=COLORS[model], capsize=2.5, markersize=5, zorder=3)
            significant = model == "band" and row.get("holm_p_six_bands", 1) < 0.05
            labels.append(f"{case.replace('_', ' ')}   {DISPLAY[model]}{' *' if significant else ''}")
            positions.append(y)
    ax.set_yticks(positions, labels, fontsize=10)
    ax.set_ylim(-0.7, 17.7)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel(r"Candidate minus B0 in mean $|1 - \mathrm{slope}|$ (negative is better)")
    fig.text(0.07, 0.04, "Points: equal-class paired mean; bars: 95% anchor bootstrap. * Band vs B0 Holm-adjusted p < 0.05 across six bands.",
             fontsize=9, color="#555555")
    fig.text(0.985, 0.025, "23", ha="right", fontsize=9, color="#888888")
    fig.subplots_adjust(left=0.28, right=0.97, top=0.89, bottom=0.13)
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13.333, 7.5), facecolor="white")
    fig.suptitle("Cross-talk: response of the other tau when target tau changes",
                 fontsize=19, weight="bold", y=0.95)
    for m, model in enumerate(MODELS):
        estimates = [metrics[case][model]["off_target_abs_slope"]["overall"] for case in CASES]
        mean = np.array([item[0] for item in estimates])
        low = mean - np.array([item[1] for item in estimates])
        high = np.array([item[2] for item in estimates]) - mean
        ax.errorbar(np.arange(6) + (m - 1.5) * 0.17, mean, yerr=(low, high), fmt="o",
                    color=COLORS[model], capsize=3, markersize=6, linewidth=1.3,
                    label=DISPLAY[model])
    ax.axhline(0, color="#333333", linestyle="--", linewidth=1.2)
    ax.set_xticks(range(6), [case.replace("_", "\n") for case in CASES])
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylabel(r"Mean $|\Delta\tau_{\rm other}/\Delta\tau_{\rm requested}|$")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=4, frameon=False, loc="upper right")
    fig.text(0.07, 0.09, "The other tau is fixed in the input. Each point averages absolute per-draw slopes within anchors, then classes equally; bars: 95% anchor bootstrap.",
             fontsize=9, color="#555555")
    fig.text(0.07, 0.055, "Zero means no systematic or noisy response to changing the target tau; compare models within the same band.",
             fontsize=9, color="#555555")
    fig.text(0.985, 0.025, "24", ha="right", fontsize=9, color="#888888")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.86, bottom=0.20)
    pdf.savefig(fig)
    plt.close(fig)
    return 5
