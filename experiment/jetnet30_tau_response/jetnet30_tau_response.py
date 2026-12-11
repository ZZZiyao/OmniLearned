"""Paired, locally supported JetNet30 tau-condition response study.

Run on a GPU node. No training or checkpoint files are changed. The three
models receive the same per-event initial noise; 3C receives only its actual
three inputs and supplies an exact invariance control for a virtual tau scan.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from torchdiffeq import odeint

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from omnilearned.checkpoint import load_weights
from omnilearned.data_spec import multiplicity_counts, noise_parameters
from omnilearned.diffusion import network_wrapper
from omnilearned.runtime import make_model
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
from plot_jetnet30_generated import JET, jet_observables


ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/pscratch/sd/x/xziyao/omnilearned_data_tau/jetnet30")
CHECKPOINTS = Path("/pscratch/sd/x/xziyao/omnilearned_checkpoints")
MODELS = {
    "5C": ("jetnet30_conditional_full_tau", 5),
    "5C+FT": ("jetnet30_full_tau_finetune", 5),
    "3C": ("jetnet30_conditional_full", 3),
}
MODEL_COLORS = {"5C": "#D55E00", "5C+FT": "#009E73", "3C": "#0072B2"}
SCAN_NAMES = {2: "tau21", 3: "tau32"}
OBS_NAMES = [name for name, _ in JET]


def read_conditions(split: str) -> tuple[np.ndarray, np.ndarray]:
    path = DATA / split / f"{split}_30.h5"
    with h5py.File(path) as source:
        conditions = np.asarray(source["global"], dtype=np.float32)
        labels = np.asarray(source["pid"], dtype=np.int64).reshape(-1)
    if conditions.ndim != 2 or conditions.shape[1] != 5:
        raise ValueError(f"Expected five global columns in {path}")
    if len(labels) != len(conditions) or not np.isin(labels, range(5)).all():
        raise ValueError(f"Unexpected labels in {path}")
    return conditions, labels


def condition_counts(conditions: np.ndarray) -> np.ndarray:
    values = torch.from_numpy(conditions[:, 4].copy())
    return multiplicity_counts(values, 30).numpy()


def choose_scans(
    training: np.ndarray,
    train_labels: np.ndarray,
    test: np.ndarray,
    test_labels: np.ndarray,
    anchors_per_class: int,
    points: int,
    neighbors: int,
    support_radius: float,
    minimum_span: float,
    seed: int,
    scan_ids: tuple[int, ...] = (2, 3),
) -> tuple[list[dict], dict]:
    """Hold class/count/other conditions fixed; reject unsupported tau values.

    Candidate tau values are quantiles of training jets close in the three
    non-scanned continuous features. Each candidate must also have a training
    neighbor within ``support_radius`` in the full four-dimensional continuous
    condition space. All distances use training-set standard deviations.
    """
    train_counts, test_counts = condition_counts(training), condition_counts(test)
    scales = np.std(training[:, :4], axis=0, dtype=np.float64)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid training condition scales")
    pools = {}
    for label in range(5):
        for count in range(3, 31):
            rows = np.flatnonzero((train_labels == label) & (train_counts == count))
            if len(rows) >= neighbors:
                pools[label, count] = training[rows, :4].astype(np.float64)
    rng = np.random.default_rng(seed)
    selected, failures = [], {}
    for label in range(5):
        eligible = np.flatnonzero(
            (test_labels == label)
            & (test_counts >= 3)
            & np.isfinite(test[:, :4]).all(axis=1)
        )
        for scan in scan_ids:
            accepted = 0
            rejected = {"no_pool": 0, "span": 0, "support": 0}
            other = 3 if scan == 2 else 2
            fixed = [0, 1, other]
            for row in rng.permutation(eligible):
                pool = pools.get((label, int(test_counts[row])))
                if pool is None:
                    rejected["no_pool"] += 1
                    continue
                anchor = test[row, :4].astype(np.float64)
                distance = np.linalg.norm((pool[:, fixed] - anchor[fixed]) / scales[fixed], axis=1)
                nearest = np.argpartition(distance, neighbors - 1)[:neighbors]
                grid = np.quantile(pool[nearest, scan], np.linspace(0.1, 0.9, points))
                if not np.isfinite(grid).all() or grid[-1] - grid[0] < minimum_span:
                    rejected["span"] += 1
                    continue
                full_distance = []
                for tau in grid:
                    candidate = anchor.copy()
                    candidate[scan] = tau
                    full_distance.append(float(np.linalg.norm((pool - candidate) / scales, axis=1).min()))
                if max(full_distance) > support_radius:
                    rejected["support"] += 1
                    continue
                selected.append(
                    {
                        "row": int(row),
                        "label": int(label),
                        "count": int(test_counts[row]),
                        "scan": scan,
                        "grid": grid.astype(np.float32),
                        "support_distance": np.asarray(full_distance, np.float32),
                    }
                )
                accepted += 1
                if accepted == anchors_per_class:
                    break
            failures[f"class_{label}_{SCAN_NAMES[scan]}"] = {"accepted": accepted, **rejected}
            if accepted < anchors_per_class:
                raise RuntimeError(
                    f"Only {accepted}/{anchors_per_class} supported anchors for "
                    f"class {label} {SCAN_NAMES[scan]}; diagnostics: {rejected}. "
                    "Reduce anchors_per_class or revise the stated support rule."
                )
    return selected, {"condition_scales": scales.tolist(), "selection": failures}


def load_model(name: str, device: torch.device) -> torch.nn.Module:
    tag, width = MODELS[name]
    path = CHECKPOINTS / f"best_model_{tag}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved.get("config", {})
    if (
        config.get("dataset") != "jetnet30"
        or config.get("mode") != "generator"
        or config.get("conditional") is not True
        or config.get("num_cond") != width
        or config.get("num_classes") != 5
    ):
        raise ValueError(f"Checkpoint config differs from {name}: {path}")
    if saved.get("ema") is None:
        raise ValueError(f"EMA weights absent from {path}")
    model = make_model(config).to(device)
    load_weights(model, saved, ema=True)
    return model.eval()


def initial_noise(count: int, row: int, draw: int, seed: int, device: torch.device) -> torch.Tensor:
    # Stable across model order, batching, and unrelated random draws.
    local_seed = (seed * 1_000_003 + row * 10_007 + draw) % (2**63 - 1)
    generator = torch.Generator(device=device).manual_seed(local_seed)
    template = torch.empty((1, count, 4), device=device)
    mean, std = noise_parameters(template, "jetnet30")
    return torch.randn(template.shape, device=device, generator=generator) * std + mean


@torch.no_grad()
def midpoint_sample(
    model: torch.nn.Module,
    noise: torch.Tensor,
    conditions: np.ndarray,
    label: int,
    nsteps: int = 10,
) -> np.ndarray:
    """The fixed-step midpoint update used by generate, with explicit noise."""
    if nsteps < 2:
        raise ValueError("nsteps must be >= 2")
    batch = len(conditions)
    device = noise.device
    state = noise.expand(batch, -1, -1).clone()
    cond = torch.as_tensor(conditions, device=device, dtype=state.dtype)
    labels = torch.full((batch,), label, device=device, dtype=torch.long)
    mask = torch.ones((*state.shape[:2], 1), device=device, dtype=torch.bool)
    def rhs(time: torch.Tensor, particles: torch.Tensor) -> torch.Tensor:
        return network_wrapper(
            model, particles, cond, None, None, labels,
            time.expand(batch), mask=mask,
        )

    result = odeint(
        rhs,
        state,
        state.new_tensor([1.0, 0.0]),
        method="midpoint",
        options={"step_size": 1.0 / (nsteps - 1)},
    )[-1].cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite generated particle features")
    return result


def run(args: argparse.Namespace) -> None:
    if args.plot_only:
        with np.load(args.output) as saved:
            arrays = {key: saved[key] for key in saved.files}
        plot_results(arrays, args.output.parent)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    training, train_labels = read_conditions("train")
    test, test_labels = read_conditions("test")
    scans, selection = choose_scans(
        training, train_labels, test, test_labels,
        args.anchors_per_class, args.points, args.neighbors,
        args.support_radius, args.minimum_span, args.seed,
    )
    print(json.dumps(selection, indent=2), flush=True)
    if args.select_only:
        return
    if args.check_models:
        for name in MODELS:
            model = load_model(name, torch.device("cpu"))
            print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters; EMA loaded")
        return
    import fastjet

    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires a GPU compute node")
    device = torch.device("cuda")
    models = {name: load_model(name, device) for name in MODELS}
    jet_def = fastjet.JetDefinition(fastjet.kt_algorithm, 0.8)
    records = {key: [] for key in (
        "model", "row", "label", "draw", "scan", "point", "support_distance",
        "conditions", "observables",
    )}
    for number, item in enumerate(scans, 1):
        row, label, count, scan = (item[key] for key in ("row", "label", "count", "scan"))
        virtual = np.repeat(test[row : row + 1], args.points, axis=0)
        virtual[:, scan] = item["grid"]
        if not np.all(multiplicity_counts(torch.from_numpy(virtual[:, 4].copy()), 30).numpy() == count):
            raise AssertionError("Tau scan changed multiplicity")
        for draw in range(args.seeds):
            noise = initial_noise(count, row, draw, args.seed, device)
            for model_name, model in models.items():
                if model_name == "3C":
                    actual = virtual[:, [0, 1, 4]]
                    particles = midpoint_sample(model, noise, actual, label, args.nsteps)
                else:
                    particles = midpoint_sample(model, noise, virtual, label, args.nsteps)
                observed = jet_observables(
                    particles.astype(np.float64),
                    np.full(args.points, count, dtype=np.int64), jet_def,
                )
                if model_name == "3C" and not np.allclose(
                    particles, particles[:1], rtol=0, atol=1e-6, equal_nan=True
                ):
                    raise AssertionError("3C virtual tau scan changed generated particles")
                for point in range(args.points):
                    for key, value in (
                        ("model", model_name), ("row", row), ("label", label),
                        ("draw", draw), ("scan", scan), ("point", point),
                        ("support_distance", item["support_distance"][point]),
                        ("conditions", virtual[point]), ("observables", observed[point]),
                    ):
                        records[key].append(value)
        if number % 10 == 0 or number == len(scans):
            print(f"Completed {number}/{len(scans)} supported scans", flush=True)
    arrays = {
        key: np.asarray(values, dtype=("U5" if key == "model" else None))
        for key, values in records.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    metadata = {
        "purpose": "JetNet30 paired conditional tau response",
        "models": {name: tag for name, (tag, _) in MODELS.items()},
        "weights": "EMA",
        "dataset": str(DATA),
        "condition_columns": ["log_jet_pt", "log_jet_mass", "tau21", "tau32", "multiplicity_over_100"],
        "observable_columns": OBS_NAMES,
        "solver": "midpoint",
        "nsteps": args.nsteps,
        "velocity_evaluations_per_sample": 2 * (args.nsteps - 1),
        "noise_seed": args.seed,
        "draws_per_anchor": args.seeds,
        "grid_points": args.points,
        "support_radius_standardized": args.support_radius,
        "minimum_tau_span": args.minimum_span,
        "neighbors": args.neighbors,
        "multiplicity": "fixed by sampling mask, not an independently generated observable",
        **selection,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    plot_results(arrays, args.output.parent)


def plot_results(data: dict[str, np.ndarray], directory: Path) -> None:
    """Compact class-stratified response and cross-observable plots."""
    def bootstrap_median(values: np.ndarray, rows: np.ndarray, seed: int) -> tuple[float, float]:
        valid = np.isfinite(values)
        values, rows = values[valid], rows[valid]
        groups = [values[rows == row] for row in np.unique(rows)]
        if not groups:
            return float("nan"), float("nan")
        rng = np.random.default_rng(seed)
        estimates = np.empty(400)
        for i in range(len(estimates)):
            sampled = rng.integers(len(groups), size=len(groups))
            draws = [rng.choice(groups[j], size=len(groups[j]), replace=True) for j in sampled]
            estimates[i] = np.median(np.concatenate(draws))
        return tuple(np.quantile(estimates, [0.025, 0.975]))

    for scan, name in SCAN_NAMES.items():
        fig, axes = plt.subplots(1, 5, figsize=(19, 3.7), sharey=True, constrained_layout=True)
        for label, ax in enumerate(axes):
            subset = (data["label"] == label) & (data["scan"] == scan)
            input_values = data["conditions"][subset, scan]
            lo, hi = np.nanmin(input_values), np.nanmax(input_values)
            ax.plot([lo, hi], [lo, hi], "--", color="0.4", lw=1, label="ideal")
            for model_name in MODELS:
                selected = subset & (data["model"] == model_name)
                x, median, mean, lower, upper, ci_low, ci_high = [], [], [], [], [], [], []
                for point in np.unique(data["point"][selected]):
                    part = selected & (data["point"] == point)
                    values = data["observables"][part, 6 if scan == 2 else 7]
                    values = values[np.isfinite(values)]
                    if not len(values):
                        continue
                    x.append(float(np.median(data["conditions"][part, scan])))
                    median.append(float(np.median(values)))
                    mean.append(float(np.mean(values)))
                    lower.append(float(np.quantile(values, 0.16)))
                    upper.append(float(np.quantile(values, 0.84)))
                    ci = bootstrap_median(
                        data["observables"][part, 6 if scan == 2 else 7],
                        data["row"][part],
                        seed=label * 1000 + scan * 100 + int(point) * 10 + list(MODELS).index(model_name),
                    )
                    ci_low.append(ci[0])
                    ci_high.append(ci[1])
                ax.plot(x, median, marker="o", ms=3, color=MODEL_COLORS[model_name], label=model_name)
                ax.plot(x, mean, linestyle=":", lw=1, color=MODEL_COLORS[model_name])
                ax.fill_between(x, lower, upper, color=MODEL_COLORS[model_name], alpha=0.09)
                ax.fill_between(x, ci_low, ci_high, color=MODEL_COLORS[model_name], alpha=0.2)
            ax.set(title=f"Class {label}", xlabel=f"Input {name}")
            ax.grid(alpha=0.2)
        axes[0].set_ylabel(f"Generated {name} from particles")
        axes[-1].legend(frameon=False, fontsize=8)
        fig.savefig(directory / f"response_{name}.pdf")
        fig.savefig(directory / f"response_{name}.png", dpi=160)
        plt.close(fig)
        # Each point is paired to the central scan point for the same row/noise.
        other_tau = 7 if scan == 2 else 6
        drift_observables = ((other_tau, "Other tau"), (0, "Jet pT [GeV]"), (1, "Jet mass [GeV]"))
        fig, axes = plt.subplots(3, 5, figsize=(19, 9), constrained_layout=True)
        for label in range(5):
            for column, (observable, title) in enumerate(drift_observables):
                ax = axes[column, label]
                for model_name in MODELS:
                    base = (data["label"] == label) & (data["scan"] == scan) & (data["model"] == model_name)
                    center = (data["point"] == int(np.max(data["point"]) // 2)) & base
                    baseline = {
                        (int(row), int(draw)): (data["conditions"][i, scan], data["observables"][i, observable])
                        for i, (row, draw) in enumerate(zip(data["row"], data["draw"], strict=True))
                        if center[i]
                    }
                    dx, dy = [], []
                    for point in np.unique(data["point"][base]):
                        part = base & (data["point"] == point)
                        changes = [
                            (float(c[scan] - baseline[int(row), int(draw)][0]),
                             float(o[observable] - baseline[int(row), int(draw)][1]))
                            for row, draw, c, o in zip(
                                data["row"][part], data["draw"][part],
                                data["conditions"][part], data["observables"][part], strict=True,
                            )
                            if (int(row), int(draw)) in baseline
                        ]
                        changes = np.asarray(changes)
                        valid = np.isfinite(changes).all(axis=1)
                        if valid.any():
                            dx.append(float(np.median(changes[valid, 0])))
                            dy.append(float(np.median(changes[valid, 1])))
                    ax.plot(dx, dy, marker="o", ms=2.5, color=MODEL_COLORS[model_name], label=model_name)
                ax.axhline(0, color="0.5", lw=0.8)
                ax.grid(alpha=0.2)
                if column == 0:
                    ax.set_title(f"Class {label}")
                if label == 0:
                    ax.set_ylabel(f"Change in {title}")
                if column == 2:
                    ax.set_xlabel(f"Input {name} change")
        axes[0, -1].legend(frameon=False, fontsize=8)
        fig.savefig(directory / f"cross_response_{name}.pdf")
        fig.savefig(directory / f"cross_response_{name}.png", dpi=160)
        plt.close(fig)
    # Deliberately keep other observables in a numerical table rather than
    # generating many low-information panels.
    lines = [
        "model,class,scan,anchors,draws,median_slope,slope_ci_low,slope_ci_high,"
        "mean_slope,median_bias,median_cross_tau_drift,median_pt_drift,"
        "median_mass_drift,invalid_tau_fraction"
    ]
    paired_slopes = {}
    for model_name in MODELS:
        for label in range(5):
            for scan, name in SCAN_NAMES.items():
                subset = (data["model"] == model_name) & (data["label"] == label) & (data["scan"] == scan)
                rows = np.unique(data["row"][subset])
                slopes, slope_rows, biases, cross, pt, mass = [], [], [], [], [], []
                target = 6 if scan == 2 else 7
                other = 7 if scan == 2 else 6
                for row in rows:
                    for draw in np.unique(data["draw"][subset & (data["row"] == row)]):
                        selected = subset & (data["row"] == row) & (data["draw"] == draw)
                        order = np.argsort(data["point"][selected])
                        x = data["conditions"][selected, scan][order]
                        y = data["observables"][selected, target][order]
                        obs = data["observables"][selected][order]
                        if np.isfinite(y).all():
                            slope = float(np.polyfit(x, y, 1)[0])
                            slopes.append(slope)
                            slope_rows.append(int(row))
                            biases.append(float(np.median(y - x)))
                            paired_slopes[model_name, label, scan, int(row), int(draw)] = slope
                        if np.isfinite(obs[:, [other, 0, 1]]).all():
                            cross.append(float(obs[-1, other] - obs[0, other]))
                            pt.append(float(obs[-1, 0] - obs[0, 0]))
                            mass.append(float(obs[-1, 1] - obs[0, 1]))
                invalid = np.mean(~np.isfinite(data["observables"][subset, target]))
                fmt = lambda values: "nan" if not values else f"{np.median(values):.7g}"
                mean_slope = "nan" if not slopes else f"{np.mean(slopes):.7g}"
                slope_ci = bootstrap_median(
                    np.asarray(slopes), np.asarray(slope_rows),
                    seed=10_000 + label * 100 + scan * 10 + list(MODELS).index(model_name),
                )
                lines.append(
                    f"{model_name},{label},{name},{len(rows)},{len(np.unique(data['draw'][subset]))},"
                    f"{fmt(slopes)},{slope_ci[0]:.7g},{slope_ci[1]:.7g},"
                    f"{mean_slope},{fmt(biases)},{fmt(cross)},{fmt(pt)},"
                    f"{fmt(mass)},{invalid:.7g}"
                )
    (directory / "response_summary.csv").write_text("\n".join(lines) + "\n")
    comparison = ["class,scan,paired_anchor_draws,median_slope_difference_ft_minus_5c,ci_low,ci_high"]
    for label in range(5):
        for scan, name in SCAN_NAMES.items():
            diffs, rows = [], []
            for (model_name, class_id, scan_id, row, draw), slope in paired_slopes.items():
                if model_name != "5C" or class_id != label or scan_id != scan:
                    continue
                partner = paired_slopes.get(("5C+FT", label, scan, row, draw))
                if partner is not None:
                    diffs.append(partner - slope)
                    rows.append(row)
            ci = bootstrap_median(np.asarray(diffs), np.asarray(rows), seed=20_000 + label * 10 + scan)
            comparison.append(
                f"{label},{name},{len(diffs)},{np.median(diffs):.7g},{ci[0]:.7g},{ci[1]:.7g}"
            )
    (directory / "paired_slope_comparison.csv").write_text("\n".join(comparison) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiment/jetnet30_tau_response/outputs/pilot.npz")
    parser.add_argument("--anchors-per-class", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--points", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=128)
    parser.add_argument("--support-radius", type=float, default=0.75)
    parser.add_argument("--minimum-span", type=float, default=0.08)
    parser.add_argument("--nsteps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--select-only", action="store_true", help="Check joint support without loading models or generating jets")
    parser.add_argument("--check-models", action="store_true", help="Check checkpoint configs and EMA loading on CPU")
    parser.add_argument("--plot-only", action="store_true", help="Replot an existing NPZ without GPU generation")
    args = parser.parse_args()
    if min(args.anchors_per_class, args.seeds, args.neighbors) < 1 or args.points < 3:
        parser.error("Need positive anchors, seeds, neighbors and at least three grid points")
    if args.support_radius <= 0 or args.minimum_span <= 0 or args.nsteps < 2:
        parser.error("Invalid support radius, minimum span, or nsteps")
    run(args)


if __name__ == "__main__":
    main()
