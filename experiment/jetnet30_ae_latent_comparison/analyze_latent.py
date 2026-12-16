"""Summarize the six-shape factorial AE comparison and mask sensitivity."""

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
OBSERVABLES = ("jet_pt", "jet_mass", "multiplicity", "tau21", "tau32")
INDICES = (0, 1, 4, 6, 7)


def read_pooled(root: Path, name: str) -> dict[str, dict]:
    with (root / name / "metrics.csv").open(newline="") as stream:
        return {row["observable"]: row for row in csv.DictReader(stream)
                if row["class"] == "all"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--predicted-root", type=Path, required=True)
    parser.add_argument("--oracle-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")

    reference = np.load(args.predicted_root / MODELS[0] / "paired_observables.npz")
    row_ids = reference["row_id"]
    original = reference["original"]
    labels = reference["label"]
    scales = {name: float(np.nanstd(original[:, index]))
              for name, index in zip(OBSERVABLES, INDICES, strict=True)}

    rows = []
    for name in MODELS:
        for root in (args.predicted_root, args.oracle_root):
            with np.load(root / name / "paired_observables.npz") as paired:
                if not (np.array_equal(paired["row_id"], row_ids)
                        and np.array_equal(paired["label"], labels)
                        and np.array_equal(paired["original"], original, equal_nan=True)):
                    raise ValueError(f"{name} evaluation does not use the same test jets")
        tag = f"jetnet30_ae_{name[3:].lower()}"
        history = json.loads((args.checkpoint_root / name / f"training_{tag}.json").read_text())
        pred_meta = json.loads((args.predicted_root / name / "metadata.json").read_text())
        oracle_meta = json.loads((args.oracle_root / name / "metadata.json").read_text())
        if pred_meta.get("oracle_mask") or not oracle_meta.get("oracle_mask"):
            raise ValueError(f"Mask policy labels are incorrect for {name}")
        predicted = read_pooled(args.predicted_root, name)
        oracle = read_pooled(args.oracle_root, name)
        tokens, width = map(int, name[3:].split("x"))
        val = history["val_loss"]
        row = {
            "model": name,
            "num_tokens": tokens,
            "latent_dim": width,
            "total_dim": tokens * width,
            "best_val_loss": min(val),
            "best_epoch": int(np.argmin(val)) + 1,
            "test_events": pred_meta["events"],
            "validation_count_mae": pred_meta["validation_count_mae"],
            "mask_threshold": float(pred_meta["mask_policy"].split(">= ")[1].split(";")[0]),
        }
        for obs in OBSERVABLES:
            p, o = predicted[obs], oracle[obs]
            for field in ("mae", "rmse", "bias", "pearson", "spearman"):
                row[f"{obs}_{field}"] = float(p[field])
                row[f"{obs}_{field}_oracle"] = float(o[field])
            row[f"{obs}_nmae"] = float(p["mae"]) / scales[obs]
            row[f"{obs}_invalid"] = int(p["reconstructed_invalid"])
        rows.append(row)

    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "original_scales.json").write_text(json.dumps(scales, indent=2) + "\n")

    fig, axes = plt.subplots(2, 5, figsize=(20, 8), constrained_layout=True)
    for column, obs in enumerate(OBSERVABLES):
        for tokens, color in ((2, "tab:blue"), (4, "tab:orange")):
            subset = sorted((r for r in rows if r["num_tokens"] == tokens),
                            key=lambda r: r["latent_dim"])
            widths = [r["latent_dim"] for r in subset]
            axes[0, column].plot(widths, [r[f"{obs}_mae"] for r in subset],
                                 marker="o", color=color, label=f"{tokens} tokens")
            axes[1, column].plot(widths, [r[f"{obs}_pearson"] for r in subset],
                                 marker="o", color=color, label=f"{tokens} tokens")
        axes[0, column].set(title=obs, xlabel="Features per token", ylabel="Test MAE")
        axes[1, column].set(xlabel="Features per token", ylabel="Test Pearson r",
                            ylim=(-0.1, 1.05))
        for row in (0, 1):
            axes[row, column].set_xticks((2, 4, 8))
            axes[row, column].grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("Predicted mask; one threshold chosen on validation for each model")
    fig.savefig(args.output_dir / "factorial_metrics.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(OBSERVABLES), figsize=(20, 4), constrained_layout=True)
    x = np.arange(len(MODELS))
    for ax, obs in zip(axes, OBSERVABLES, strict=True):
        ax.plot(x, [r[f"{obs}_mae"] for r in rows], marker="o", label="predicted mask")
        ax.plot(x, [r[f"{obs}_mae_oracle"] for r in rows], marker="s", label="oracle true count")
        ax.set(title=obs, ylabel="Test MAE", xticks=x, xticklabels=MODELS)
        ax.tick_params(axis="x", labelrotation=45)
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle("Oracle uses each test jet's true multiplicity; diagnostic only")
    fig.savefig(args.output_dir / "mask_sensitivity.pdf")
    plt.close(fig)
    print(args.output_dir / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
