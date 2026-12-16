"""Combine six AE histories and particle-recomputed test observables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHAPES = ("AE_2x2", "AE_2x4", "AE_2x8", "AE_4x2", "AE_4x4", "AE_4x8")
TERMS = ("loss", "loss_ae", "loss_ot", "loss_emd", "loss_met_ht")
OBSERVABLES = ("jet_pt", "jet_mass", "multiplicity", "tau21", "tau32")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=SHAPES, default=SHAPES)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    histories, metrics = {}, []
    for name in args.models:
        tag = f"jetnet30_ae_{name[3:].lower()}"
        history_path = args.checkpoint_root / name / f"training_{tag}.json"
        metrics_path = args.evaluation_root / name / "metrics.csv"
        histories[name] = json.loads(history_path.read_text())
        with metrics_path.open(newline="") as stream:
            metrics.extend({"model": name, **row} for row in csv.DictReader(stream))
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    fig, axes = plt.subplots(len(TERMS), 2, figsize=(12, 16), constrained_layout=True)
    for row, term in enumerate(TERMS):
        for col, phase in enumerate(("train", "val")):
            ax = axes[row, col]
            for name, history in histories.items():
                series = history[f"{phase}_{term}"]
                ax.plot(np.arange(1, len(series) + 1), series, label=name)
            ax.set(title=f"{phase} {term}", xlabel="Epoch", ylabel="Loss")
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.savefig(args.output_dir / "loss_curves.pdf")
    plt.close(fig)

    for metric in ("mae", "rmse", "bias", "pearson", "spearman"):
        fig, axes = plt.subplots(1, len(OBSERVABLES), figsize=(18, 4), constrained_layout=True)
        for ax, observable in zip(axes, OBSERVABLES, strict=True):
            for name in args.models:
                rows = [r for r in metrics if r["model"] == name and r["observable"] == observable and r["class"] != "all"]
                ax.plot(range(5), [float(r[metric]) for r in rows], marker="o", label=name)
            ax.set(title=observable, xlabel="Jet class", ylabel=metric, xticks=range(5))
            ax.grid(alpha=0.2)
        axes[0].legend()
        fig.savefig(args.output_dir / f"{metric}_by_class.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
