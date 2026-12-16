"""Evaluate an encoder checkpoint on held-out JetNet30 particles without oracle masks."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from omnilearned.checkpoint import load_weights  # noqa: E402
from omnilearned.runtime import make_loader, make_model, to_device  # noqa: E402

from observables import NAMES, compact_predictions, jet_observables

METRICS = (0, 1, 4, 6, 7)


@torch.inference_mode()
def calibrate_threshold(model, c: dict, device: torch.device) -> tuple[float, float]:
    """Choose one fixed threshold on validation, never using test truth counts."""
    loader = make_loader(c, "val", 0, 1)
    scores, counts = [], []
    for packed in loader:
        batch = to_device(packed, device)
        output = model(batch["X"], batch["y"], offsets=batch["offsets"])
        scores.append(output["mask_logits"].sigmoid().cpu().numpy())
        counts.append(output["mask"].sum(dim=1).reshape(-1).cpu().numpy())
    loader.dataset.close()
    scores = np.concatenate(scores)
    counts = np.concatenate(counts)
    # Presence logits have no explicit BCE supervision in encoder mode.
    # A linear grid starting at 0.01 can pin the optimum to its lower bound.
    grid = np.unique(np.concatenate((
        np.array([0.0, 1.0]),
        np.geomspace(1e-8, 0.1, 141),
        np.linspace(0.1, 0.99, 90),
    )))
    errors = np.asarray([np.mean(np.abs((scores >= t).sum(axis=1) - counts)) for t in grid])
    best = np.flatnonzero(np.isclose(errors, errors.min()))
    selected = best[np.argmin(np.abs(grid[best] - 0.5))]
    return float(grid[selected]), float(errors[selected])


def metric_rows(original: np.ndarray, reconstructed: np.ndarray, labels: np.ndarray) -> list[dict]:
    from scipy.stats import pearsonr, spearmanr

    rows = []
    for group in (None, *range(5)):
        selected = np.ones(len(labels), bool) if group is None else labels == group
        for index in METRICS:
            a, b = original[selected, index], reconstructed[selected, index]
            valid = np.isfinite(a) & np.isfinite(b)
            diff = b[valid].astype(np.float64) - a[valid].astype(np.float64)
            correlated = len(diff) >= 3 and np.std(a[valid]) > 0 and np.std(b[valid]) > 0
            rows.append({
                "class": "all" if group is None else group,
                "observable": NAMES[index],
                "events": int(selected.sum()),
                "valid_pairs": int(valid.sum()),
                "original_invalid": int((~np.isfinite(a)).sum()),
                "reconstructed_invalid": int((~np.isfinite(b)).sum()),
                "mae": float(np.mean(np.abs(diff))) if len(diff) else float("nan"),
                "rmse": float(np.sqrt(np.mean(diff**2))) if len(diff) else float("nan"),
                "bias": float(np.mean(diff)) if len(diff) else float("nan"),
                "pearson": float(pearsonr(a[valid], b[valid]).statistic) if correlated else float("nan"),
                "spearman": float(spearmanr(a[valid], b[valid]).statistic) if correlated else float("nan"),
            })
    return rows


def plot_group(original: np.ndarray, reconstructed: np.ndarray, labels: np.ndarray, group: int | None, target: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = np.ones(len(labels), bool) if group is None else labels == group
    fig, axes = plt.subplots(len(METRICS), 3, figsize=(15, 20), constrained_layout=True)
    rng = np.random.default_rng(20261212 + (-1 if group is None else group))
    for row, index in enumerate(METRICS):
        all_a, all_b = original[selected, index], reconstructed[selected, index]
        a, b = all_a[np.isfinite(all_a)], all_b[np.isfinite(all_b)]
        paired = np.isfinite(all_a) & np.isfinite(all_b)
        if not len(a) and not len(b):
            continue
        pooled = np.concatenate((a, b))
        lo, hi = np.quantile(pooled, (0.005, 0.995))
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        bins = np.linspace(lo, hi, 61)
        if len(a):
            axes[row, 0].hist(a, bins=bins, density=True, histtype="step", label="original")
        if len(b):
            axes[row, 0].hist(b, bins=bins, density=True, histtype="step", label="reconstructed")
        axes[row, 0].set(xlabel=NAMES[index], ylabel="Density")
        paired_a, paired_b = all_a[paired], all_b[paired]
        if len(paired_a):
            choice = rng.choice(len(paired_a), size=min(5000, len(paired_a)), replace=False)
            axes[row, 1].scatter(paired_a[choice], paired_b[choice], s=2, alpha=0.2)
            axes[row, 1].plot([lo, hi], [lo, hi], color="black", lw=0.7)
        axes[row, 1].set(xlabel=f"Original {NAMES[index]}", ylabel=f"Reconstructed {NAMES[index]}")
        if len(paired_a):
            axes[row, 2].hist(paired_b - paired_a, bins=60, density=True, histtype="step")
        axes[row, 2].axvline(0, color="black", lw=0.7)
        axes[row, 2].set(xlabel=f"Reconstructed − original {NAMES[index]}", ylabel="Density")
    axes[0, 0].legend()
    fig.suptitle("All classes" if group is None else f"Jet class {group}")
    fig.savefig(target)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--calibrate-mask-on-val", action="store_true")
    parser.add_argument("--oracle-mask", action="store_true",
                        help="Diagnostic only: select the true number of predicted slots")
    args = parser.parse_args()
    if args.oracle_mask and args.calibrate_mask_on_val:
        parser.error("oracle-mask and calibrate-mask-on-val are mutually exclusive")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if not 0 < args.mask_threshold < 1:
        parser.error("mask-threshold must be in (0,1)")
    import fastjet

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    c = saved["config"]
    if c["mode"] != "encoder" or c["dataset"] != "jetnet30":
        raise ValueError("Expected a pure JetNet30 encoder checkpoint")
    if saved.get("ema") is None:
        raise ValueError("Expected EMA weights")
    device = torch.device(args.device)
    model = make_model(c).to(device).eval()
    load_weights(model, saved, ema=True)
    threshold, val_count_mae = (
        calibrate_threshold(model, c, device)
        if args.calibrate_mask_on_val else (args.mask_threshold, None)
    )
    loader = make_loader(c, "test", 0, 1)
    definition = fastjet.JetDefinition(fastjet.kt_algorithm, 0.8)
    originals, reconstructions, classes, rows = [], [], [], []
    with torch.inference_mode():
        for number, packed in enumerate(loader):
            batch = to_device(packed, device)
            output = model(batch["X"], batch["y"], offsets=batch["offsets"])
            truth = output["x"].detach().cpu().numpy().astype(np.float64)
            truth_counts = output["mask"].sum(dim=1).reshape(-1).cpu().numpy().astype(np.int64)
            predicted = output["x_hat"].detach().cpu().numpy().astype(np.float64)
            scores = output["mask_logits"].sigmoid()
            if args.oracle_mask:
                # This deliberately uses test truth multiplicity and must never
                # be mixed with the predicted-mask primary evaluation.
                count = torch.as_tensor(truth_counts, device=device)
                rank = scores.argsort(dim=1, descending=True).argsort(dim=1)
                selected = (rank < count[:, None]).cpu().numpy()
            else:
                selected = (scores >= threshold).cpu().numpy()
            predicted, predicted_counts = compact_predictions(predicted, selected)
            originals.append(jet_observables(truth, truth_counts, definition))
            reconstructions.append(jet_observables(predicted, predicted_counts, definition))
            classes.append(packed["y"].numpy().reshape(-1).astype(np.int8))
            rows.append(packed["row_id"].numpy().astype(np.int64))
            if (number + 1) % 100 == 0:
                print(f"Evaluated {sum(map(len, classes))} test jets", flush=True)
    loader.dataset.close()
    original = np.concatenate(originals)
    reconstructed = np.concatenate(reconstructions)
    labels = np.concatenate(classes)
    row_ids = np.concatenate(rows)
    if not np.isin(labels, range(5)).all() or len(np.unique(row_ids)) != len(row_ids):
        raise ValueError("Unexpected classes or duplicate test rows")
    args.output_dir.mkdir(parents=True)
    np.savez_compressed(
        args.output_dir / "paired_observables.npz",
        original=original, reconstructed=reconstructed, label=labels, row_id=row_ids,
    )
    metrics = metric_rows(original, reconstructed, labels)
    with (args.output_dir / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    for group in (None, *range(5)):
        plot_group(original, reconstructed, labels, group,
                   args.output_dir / ("all.pdf" if group is None else f"class_{group}.pdf"))
    (args.output_dir / "metadata.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": saved["epoch"],
        "weights": "EMA",
        "split": "test",
        "events": len(labels),
        "mask_policy": ("ORACLE-MASK DIAGNOSTIC: top true-count predicted slots by mask score; uses test truth multiplicity"
                        if args.oracle_mask else
                        f"predicted sigmoid(mask_logits) >= {threshold}; no test truth mask or count used for reconstruction"),
        "threshold_source": (None if args.oracle_mask else
                             "validation multiplicity-MAE calibration" if args.calibrate_mask_on_val else "prespecified"),
        "threshold_grid": "0, logspace(1e-8,0.1,141), linspace(0.1,0.99,90), 1" if args.calibrate_mask_on_val else None,
        "oracle_mask": args.oracle_mask,
        "validation_count_mae": val_count_mae,
        "physical_definition": "massless particles, pT=exp(log pT), beta=1 exclusive-kT axes, FastJet R=0.8",
        "tau_invalid": "NaN when fewer than three selected particles, nonfinite four-vectors, or zero tau denominator",
        "reconstructed_tau21_invalid": int((~np.isfinite(reconstructed[:, 6])).sum()),
        "reconstructed_tau32_invalid": int((~np.isfinite(reconstructed[:, 7])).sum()),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
