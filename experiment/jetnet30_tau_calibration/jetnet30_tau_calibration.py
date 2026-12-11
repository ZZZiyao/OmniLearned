"""Conditional tau calibration from matched, particle-reconstructed JetNet30 caches.

This is a CPU analysis of existing generated samples. It does not run a model.
The observables in the input NPZ files were reconstructed from particles by
plot_jetnet30_generated.jet_observables, and tau conditions are read from the
five-column held-out test view rather than from generated observables.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiment/jetnet30_tau_condition_comparison/outputs"
TEST = Path("/pscratch/sd/x/xziyao/omnilearned_data_tau/jetnet30/test/test_30.h5")
SAMPLES = {
    "test": ("Real test", "test", "#161616"),
    "3C": ("3C", "baseline", "#0072B2"),
    "5C": ("5C", "tau", "#D55E00"),
    "5C+FT": ("5C+FT", "tau_finetune", "#009E73"),
}
TAU = {"tau21": (2, 6), "tau32": (3, 7)}


def aligned_samples() -> tuple[dict, np.ndarray, dict]:
    with h5py.File(TEST) as source:
        conditions = np.asarray(source["global"], dtype=np.float64)
        labels = np.asarray(source["pid"], dtype=np.int64).reshape(-1)
    if conditions.ndim != 2 or conditions.shape[1] != 5:
        raise ValueError("Expected five-column test global conditions")
    source_summary = json.loads((CACHE / "summary.json").read_text())
    if source_summary.get("n_test_jets") != len(conditions):
        raise ValueError("Existing observable cache does not cover the tau test view")
    aligned = {}
    reference_rows = None
    for name, (_, stem, _) in SAMPLES.items():
        with np.load(CACHE / f"observables_{stem}.npz") as saved:
            rows = np.asarray(saved["rows"], dtype=np.int64)
            order = np.argsort(rows)
            sample = {
                "rows": rows[order],
                "labels": np.asarray(saved["labels"], dtype=np.int64)[order],
                "conditions": np.asarray(saved["conditions"], dtype=np.float64)[order],
                "observables": np.asarray(saved["observables"], dtype=np.float64)[order],
            }
        if len(np.unique(sample["rows"])) != len(rows):
            raise ValueError(f"Duplicate source row in {name}")
        if reference_rows is None:
            reference_rows = sample["rows"]
            if not np.array_equal(reference_rows, np.arange(len(conditions))):
                raise ValueError("Real cache does not cover every test row exactly once")
        elif not np.array_equal(sample["rows"], reference_rows):
            raise ValueError(f"Source rows differ for {name}")
        if not np.array_equal(sample["labels"], labels[reference_rows]):
            raise ValueError(f"Class labels differ from the test view for {name}")
        if not np.allclose(
            sample["conditions"], conditions[reference_rows][:, [0, 1, 4]],
            rtol=0, atol=1e-6,
        ):
            raise ValueError(f"Common global columns differ for {name}")
        provenance = source_summary["samples"][stem]
        if name != "test" and (
            provenance.get("solver") != "midpoint" or provenance.get("nsteps") != 10
        ):
            raise ValueError(f"Unexpected sampler in cached {name} output")
        aligned[name] = sample
    real_tau = aligned["test"]["observables"][:, [6, 7]]
    mismatch = np.abs(real_tau - conditions[:, [2, 3]])
    if not np.isfinite(mismatch).all() or np.max(mismatch) > 1e-3:
        raise ValueError(
            f"Real-particle tau reconstruction disagrees with test conditions: "
            f"maximum absolute difference {np.nanmax(mismatch):.6g}"
        )
    return aligned, conditions, {
        "test_events": len(conditions),
        "real_tau_max_abs_difference": float(np.max(mismatch)),
        "real_tau_median_abs_difference": float(np.median(mismatch)),
    }


def interval(values: np.ndarray) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return {key: float("nan") for key in ("mean", "median", "q16", "q84")}
    q16, q84 = np.quantile(values, [0.16, 0.84])
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "q16": float(q16),
        "q84": float(q84),
    }


def bootstrap_bias(delta: np.ndarray, repetitions: int, seed: int) -> tuple[float, float]:
    delta = delta[np.isfinite(delta)]
    if not len(delta):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions)
    for i in range(repetitions):
        estimates[i] = np.median(delta[rng.integers(len(delta), size=len(delta))])
    return tuple(map(float, np.quantile(estimates, [0.025, 0.975])))


def compute_bins(samples: dict, conditions: np.ndarray, bins: int, bootstrap: int) -> list[dict]:
    records = []
    labels = samples["test"]["labels"]
    for label in range(5):
        class_mask = labels == label
        for tau_name, (condition_column, observable_column) in TAU.items():
            input_tau = conditions[:, condition_column]
            edges = np.quantile(input_tau[class_mask], np.linspace(0, 1, bins + 1))
            if len(np.unique(edges)) != len(edges):
                raise ValueError(f"Duplicate {tau_name} quantile edges for class {label}")
            assignments = np.searchsorted(edges[1:-1], input_tau, side="right")
            for index in range(bins):
                selected = class_mask & (assignments == index)
                x = input_tau[selected]
                if not len(x):
                    raise ValueError(f"Empty input condition bin {label}, {tau_name}, {index}")
                for model_index, name in enumerate(SAMPLES):
                    y = samples[name]["observables"][selected, observable_column]
                    delta = y - x
                    if not np.isfinite(y).all():
                        raise ValueError(f"Nonfinite reconstructed {tau_name} for {name}, class {label}")
                    output = interval(y)
                    residual = interval(delta)
                    low, high = bootstrap_bias(
                        delta, bootstrap,
                        seed=label * 100_000 + condition_column * 10_000 + index * 100 + model_index,
                    )
                    records.append({
                        "model": name,
                        "class": label,
                        "tau": tau_name,
                        "bin": index,
                        "n": len(x),
                        "input_low": float(edges[index]),
                        "input_high": float(edges[index + 1]),
                        "input_mean": float(np.mean(x)),
                        "input_median": float(np.median(x)),
                        "generated_mean": output["mean"],
                        "generated_median": output["median"],
                        "generated_q16": output["q16"],
                        "generated_q84": output["q84"],
                        "residual_mean": residual["mean"],
                        "residual_median": residual["median"],
                        "residual_q16": residual["q16"],
                        "residual_q84": residual["q84"],
                        "residual_resolution": 0.5 * (residual["q84"] - residual["q16"]),
                        "residual_median_ci_low": low,
                        "residual_median_ci_high": high,
                    })
    return records


def write_table(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_calibration(records: list[dict], samples: dict, conditions: np.ndarray, directory: Path, bins: int) -> None:
    for tau_name, (_, observable_column) in TAU.items():
        fig, axes = plt.subplots(2, 5, figsize=(19, 7), constrained_layout=True)
        for label in range(5):
            for name, (_, _, color) in SAMPLES.items():
                if name == "test":
                    continue
                chosen = [r for r in records if r["tau"] == tau_name and r["class"] == label and r["model"] == name]
                x = [r["input_median"] for r in chosen]
                axes[0, label].plot(x, [r["generated_median"] for r in chosen], marker="o", ms=2.5, color=color, label=name)
                if name in ("5C", "5C+FT"):
                    axes[0, label].fill_between(
                        x,
                        [r["generated_q16"] for r in chosen],
                        [r["generated_q84"] for r in chosen],
                        color=color, alpha=0.08,
                    )
                axes[1, label].plot(x, [r["residual_median"] for r in chosen], marker="o", ms=2.5, color=color, label=name)
                axes[1, label].fill_between(
                    x,
                    [r["residual_median_ci_low"] for r in chosen],
                    [r["residual_median_ci_high"] for r in chosen],
                    color=color, alpha=0.12,
                )
            real = [r for r in records if r["tau"] == tau_name and r["class"] == label and r["model"] == "test"]
            axes[0, label].plot(
                [r["input_median"] for r in real],
                [r["generated_median"] for r in real],
                color="black", linestyle="--", label="real from particles",
            )
            axes[0, label].set_title(f"Class {label}")
            for ax in axes[:, label]:
                ax.grid(alpha=0.2)
                ax.set_xlabel(f"Input {tau_name}")
            axes[1, label].axhline(0, color="0.5", lw=0.8)
        axes[0, 0].set_ylabel(f"Median generated {tau_name}")
        axes[1, 0].set_ylabel(f"Median {tau_name} residual")
        axes[0, -1].legend(frameon=False, fontsize=8)
        for suffix in ("png", "pdf"):
            fig.savefig(directory / f"calibration_{tau_name}.{suffix}", dpi=160)
        plt.close(fig)

    # Three representative input bins for the primary physics comparisons.
    priorities = ((2, "tau32"), (3, "tau21"), (4, "tau21"))
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    labels = samples["test"]["labels"]
    for row, (label, tau_name) in enumerate(priorities):
        condition_column, observable_column = TAU[tau_name]
        input_tau = conditions[:, condition_column]
        edges = np.quantile(input_tau[labels == label], np.linspace(0, 1, bins + 1))
        assignments = np.searchsorted(edges[1:-1], input_tau, side="right")
        for column, index in enumerate((0, bins // 2, bins - 1)):
            ax = axes[row, column]
            selected = (labels == label) & (assignments == index)
            pooled = np.concatenate([
                samples[name]["observables"][selected, observable_column]
                for name in SAMPLES
            ])
            lo, hi = np.quantile(pooled, [0.001, 0.999])
            histogram_edges = np.linspace(max(0.0, lo), hi, 51)
            for name, (title, _, color) in SAMPLES.items():
                values = samples[name]["observables"][selected, observable_column]
                density, _ = np.histogram(values, bins=histogram_edges, density=True)
                ax.stairs(density, histogram_edges, color=color, lw=1.6, label=title)
            ax.set_title(f"Class {label}, {tau_name} bin {index + 1}/{bins}")
            ax.set_xlabel(f"Reconstructed {tau_name}")
            ax.set_ylabel("Density")
            ax.grid(alpha=0.2)
    axes[0, -1].legend(frameon=False, fontsize=8)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"conditional_distributions.{suffix}", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiment/jetnet30_tau_calibration/outputs")
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--validate-only", action="store_true", help="Check cache alignment and real tau reconstruction without statistics or plots")
    parser.add_argument("--overwrite", action="store_true", help="Refresh analysis outputs in an existing directory")
    args = parser.parse_args()
    if args.bins < 3 or args.bootstrap < 20:
        parser.error("Use at least three bins and 20 bootstrap resamples")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")
    samples, conditions, validation = aligned_samples()
    if args.validate_only:
        print(json.dumps(validation, indent=2))
        return
    records = compute_bins(samples, conditions, args.bins, args.bootstrap)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "bin_summary.csv", records)
    slopes = []
    for label in range(5):
        for tau_name in TAU:
            for name in SAMPLES:
                chosen = [r for r in records if r["class"] == label and r["tau"] == tau_name and r["model"] == name]
                x = np.asarray([r["input_mean"] for r in chosen])
                y = np.asarray([r["generated_mean"] for r in chosen])
                slopes.append({
                    "model": name,
                    "class": label,
                    "tau": tau_name,
                    "conditional_mean_slope": float(np.polyfit(x, y, 1)[0]),
                    "low_bin_median_residual": chosen[0]["residual_median"],
                    "high_bin_median_residual": chosen[-1]["residual_median"],
                })
    write_table(args.output_dir / "slope_summary.csv", slopes)
    plot_calibration(records, samples, conditions, args.output_dir, args.bins)
    (args.output_dir / "summary.json").write_text(json.dumps({
        **validation,
        "source_cache": str(CACHE),
        "tau_test_view": str(TEST),
        "models": {name: stem for name, (_, stem, _) in SAMPLES.items()},
        "bins_per_class_tau": args.bins,
        "bootstrap_resamples": args.bootstrap,
        "uncertainty": "95% event bootstrap interval for median residual; 16th-84th quantiles describe distribution spread",
    }, indent=2) + "\n")
    print(f"Wrote conditional calibration to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
