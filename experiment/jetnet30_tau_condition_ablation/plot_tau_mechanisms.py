"""Draw compact mechanism-probe pages after paired response diagnostics."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "mechanisms"
CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
MODELS = ("B0", "Band", "R1/3", "W2")
COLORS = {"B0": "#0072B2", "Band": "#D55E00", "R1/3": "#CC79A7", "W2": "#009E73"}
BOOTSTRAPS = 1000


def read_rows(case: str, name: str) -> list[dict]:
    with (OUT / case / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def estimate(rows: list[dict], value: str, seed: int) -> tuple[float, float, float]:
    """Average repeated observations within anchors, then weight classes equally."""
    anchors = defaultdict(list)
    for row in rows:
        anchors[int(row["class"]), int(row["row"])].append(float(row[value]))
    groups = []
    for cls in range(5):
        values = np.array([np.mean(samples) for (label, _), samples in anchors.items() if label == cls])
        if len(values) == 0 or not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid mechanism values for class {cls}")
        groups.append(values)
    point = float(np.mean([group.mean() for group in groups]))
    rng = np.random.default_rng(seed)
    samples = np.mean([
        group[rng.integers(0, len(group), size=(BOOTSTRAPS, len(group)))].mean(axis=1)
        for group in groups
    ], axis=0)
    low, high = np.quantile(samples, (0.025, 0.975))
    return point, float(low), float(high)


def draw_line(ax, x: list[int], estimates: list[tuple[float, float, float]], model: str) -> None:
    values = np.asarray(estimates)
    ax.plot(x, values[:, 0], "o-", color=COLORS[model], markersize=2.6,
            linewidth=1.5, label=model)
    ax.fill_between(x, values[:, 1], values[:, 2], color=COLORS[model],
                    alpha=0.1, linewidth=0)


def append_mechanism_pages(pdf) -> int:
    from matplotlib import pyplot as plt

    markers = [OUT / case / "complete.json" for case in CASES]
    if not all(marker.exists() for marker in markers):
        missing = [case for case, marker in zip(CASES, markers, strict=True) if not marker.exists()]
        print(f"Tau mechanism probes pending: {', '.join(missing)}", flush=True)
        return 0
    data = {}
    for case in CASES:
        metadata = json.loads((OUT / case / "complete.json").read_text())
        if metadata["case"] != case or metadata["models"] != list(MODELS) or metadata["velocity_call_sites"] != 18:
            raise ValueError(f"Unexpected mechanism metadata for {case}")
        data[case] = {name: read_rows(case, name) for name in ("velocity", "particles")}
        if not all(data[case].values()):
            raise ValueError(f"Empty mechanism CSV for {case}")

    page = 20
    for axis in ("tau32", "tau21"):
        fig, panels = plt.subplots(1, 3, figsize=(13.333, 7.5), sharey=True, facecolor="white")
        axis_label = r"$\tau_{32}$" if axis == "tau32" else r"$\tau_{21}$"
        fig.suptitle(f"Velocity sensitivity to {axis_label} at fixed particle state",
                     fontsize=19, weight="bold", y=0.96)
        for band_index, band in enumerate(("low", "middle", "high")):
            case = f"{axis}_{band}"
            ax = panels[band_index]
            for model_index, model in enumerate(MODELS):
                rows = [r for r in data[case]["velocity"] if r["model"] == model]
                estimates = [estimate([r for r in rows if int(r["stage"]) == stage],
                                      "jacobian_rms_per_training_sd", 20000 + band_index * 1000 + model_index * 100 + stage)
                             for stage in range(18)]
                draw_line(ax, list(range(1, 19)), estimates, model)
            ax.set_title(band.capitalize(), fontsize=14)
            ax.set_xlabel("Midpoint velocity call (noise to data)")
            ax.set_xticks((1, 4, 7, 10, 13, 16, 18))
            ax.grid(alpha=0.2)
        panels[0].set_ylabel(r"RMS $\partial v / \partial(1\,\mathrm{SD}\ \tau)$")
        handles, labels = panels[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.105),
                   ncol=4, frameon=False, fontsize=10)
        fig.text(0.05, 0.035, "8 anchors/class, 1 draw; 18 JVP calls with state, time, mask and other conditions fixed. Equal class weight; shaded: 95% anchor bootstrap.",
                 fontsize=9, color="#555555")
        fig.text(0.985, 0.025, str(page), ha="right", fontsize=9, color="#888888")
        fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.20, wspace=0.15)
        pdf.savefig(fig)
        plt.close(fig)
        page += 1

    for axis in ("tau32", "tau21"):
        fig, panels = plt.subplots(2, 3, figsize=(13.333, 7.5), sharey="row", facecolor="white")
        axis_label = r"$\tau_{32}$" if axis == "tau32" else r"$\tau_{21}$"
        fig.suptitle(f"Which final-jet particles respond to {axis_label}?",
                     fontsize=19, weight="bold", y=0.96)
        for band_index, band in enumerate(("low", "middle", "high")):
            case = f"{axis}_{band}"
            for row_index, kind in enumerate(("pt_rank", "radial_rank")):
                ax = panels[row_index, band_index]
                for model_index, model in enumerate(MODELS):
                    rows = [r for r in data[case]["particles"]
                            if r["model"] == model and r["kind"] == kind and int(r["stage"]) >= 12]
                    estimates = [estimate([r for r in rows if int(r["third"]) == group],
                                          "jacobian_rms_per_training_sd",
                                          40000 + row_index * 10000 + band_index * 1000 + model_index * 100 + group)
                                 for group in range(3)]
                    draw_line(ax, [0, 1, 2], estimates, model)
                ax.set_title(band.capitalize() if row_index == 0 else "", fontsize=14)
                labels = ("hard", "middle", "soft") if kind == "pt_rank" else ("inner", "middle", "outer")
                ax.set_xticks((0, 1, 2), labels)
                ax.grid(axis="y", alpha=0.2)
        panels[0, 0].set_ylabel(r"$p_T$ rank: RMS tau-to-velocity JVP")
        panels[1, 0].set_ylabel("Radius rank: RMS tau-to-velocity JVP")
        handles, labels = panels[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.085),
                   ncol=4, frameon=False, fontsize=9)
        fig.text(0.05, 0.025, "8 anchors/class, 1 draw. Ranks use each final jet; JVPs average calls 13–18, then anchors with equal class weight. Bands: 95% anchor bootstrap.",
                 fontsize=9, color="#555555")
        fig.text(0.985, 0.025, str(page), ha="right", fontsize=9, color="#888888")
        fig.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.17, hspace=0.36, wspace=0.20)
        pdf.savefig(fig)
        plt.close(fig)
        page += 1
    return 4
