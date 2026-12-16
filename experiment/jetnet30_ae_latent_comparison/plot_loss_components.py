"""Plot the four recorded AE loss terms for all six 50-epoch runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ("AE_2x2", "AE_2x4", "AE_2x8", "AE_4x2", "AE_4x4", "AE_4x8")
TERMS = (
    ("loss_ae", "AE total = OT + EMD + MET/HT"),
    ("loss_ot", "Hungarian matched feature MSE"),
    ("loss_emd", "EMD"),
    ("loss_met_ht", "MET + HT"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    histories = {}
    for name in MODELS:
        tag = f"jetnet30_ae_{name[3:].lower()}"
        path = args.checkpoint_root / name / f"training_{tag}.json"
        histories[name] = json.loads(path.read_text())
        if any(len(histories[name][f"{phase}_{term}"]) != 50
               for term, _ in TERMS for phase in ("train", "val")):
            raise ValueError(f"{name} has incomplete loss history")

    args.output_dir.mkdir(parents=True)
    fig, axes = plt.subplots(4, 2, figsize=(14, 16), constrained_layout=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for row, (term, title) in enumerate(TERMS):
        for col, phase in enumerate(("train", "val")):
            ax = axes[row, col]
            for i, name in enumerate(MODELS):
                values = histories[name][f"{phase}_{term}"]
                ax.plot(np.arange(1, 51), values, label=name, color=colors[i])
            ax.set(title=f"{phase.capitalize()}: {title}", xlabel="Epoch", ylabel="Loss")
            ax.grid(alpha=0.2)
    axes[0, 1].legend(ncol=3, fontsize=8)
    fig.savefig(args.output_dir / "loss_components_50ep.pdf")
    plt.close(fig)

    fields = ["model", "epoch"] + [f"{phase}_{term}"
        for phase in ("train", "val") for term, _ in TERMS]
    with (args.output_dir / "loss_components_50ep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name in MODELS:
            history = histories[name]
            for epoch in range(50):
                writer.writerow({"model": name, "epoch": epoch + 1, **{
                    key: history[key][epoch] for key in fields[2:]
                }})
    print(args.output_dir / "loss_components_50ep.pdf", flush=True)


if __name__ == "__main__":
    main()
