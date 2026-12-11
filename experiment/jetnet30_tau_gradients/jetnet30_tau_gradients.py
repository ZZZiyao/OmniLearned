"""Condition Jacobians of the JetNet30 velocity network at midpoint call sites.

The primary result is the direct partial derivative at fixed particle state,
time, and mask. Low/high rows evaluate the same direct derivative at states
reached under the corresponding tau condition; they are not total derivatives
of a complete trajectory. Multiplicity derivatives keep the mask fixed and
must not be read as the effect of adding a particle.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchdiffeq import odeint

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_tau_response"))
from jetnet30_tau_response import initial_noise, load_model
from omnilearned.diffusion import network_wrapper


ROOT = Path(__file__).resolve().parents[2]
RESPONSE = ROOT / "experiment/jetnet30_tau_response/outputs/study/study.npz"
TRAIN = Path("/pscratch/sd/x/xziyao/omnilearned_data_tau/jetnet30/train/train_30.h5")
FEATURES = ("log_pt", "log_mass", "tau21", "tau32", "multiplicity_token")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#7F7F7F")


def supported_anchors(per_class_scan: int, seed: int) -> list[dict]:
    with np.load(RESPONSE) as source:
        data = {key: source[key] for key in ("model", "row", "label", "draw", "scan", "point", "conditions")}
    rng = np.random.default_rng(seed)
    selected = []
    highest = int(np.max(data["point"]))
    for label in range(5):
        for scan in (2, 3):
            subset = (
                (data["model"] == "5C") & (data["label"] == label)
                & (data["scan"] == scan) & (data["draw"] == 0)
            )
            rows = np.unique(data["row"][subset])
            if len(rows) < per_class_scan:
                raise ValueError(f"Only {len(rows)} response anchors for class {label}, scan {scan}")
            for row in rng.choice(rows, size=per_class_scan, replace=False):
                values = {}
                for point, name in ((0, "low"), (highest // 2, "center"), (highest, "high")):
                    found = np.flatnonzero(subset & (data["row"] == row) & (data["point"] == point))
                    if len(found) != 1:
                        raise ValueError("Response scan does not have one value per point")
                    values[name] = data["conditions"][found[0]].astype(np.float32)
                count = int(np.rint(values["center"][4] * 100))
                if not 3 <= count <= 30:
                    raise ValueError("Invalid supported anchor multiplicity")
                selected.append({"row": int(row), "label": label, "scan": scan, "count": count, **values})
    return selected


def training_scales() -> np.ndarray:
    with h5py.File(TRAIN) as source:
        conditions = np.asarray(source["global"], dtype=np.float64)
    scales = np.std(conditions, axis=0)
    if scales.shape != (5,) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid training condition scales")
    return scales.astype(np.float32)


@torch.no_grad()
def midpoint_trace(model, noise: torch.Tensor, condition: np.ndarray, label: int, nsteps: int = 10):
    """Return all 2*(nsteps-1) (time, state) velocity evaluation sites."""
    cond = torch.as_tensor(condition[None], device=noise.device, dtype=noise.dtype)
    y = torch.tensor([label], device=noise.device, dtype=torch.long)
    mask = torch.ones((*noise.shape[:2], 1), device=noise.device, dtype=torch.bool)
    trace = []

    def rhs(time, state):
        trace.append((float(time), state.detach().clone()))
        return network_wrapper(model, state, cond, None, None, y, time.expand(1), mask=mask)

    final = odeint(
        rhs, noise, noise.new_tensor([1.0, 0.0]), method="midpoint",
        options={"step_size": 1.0 / (nsteps - 1)},
    )[-1]
    if len(trace) != 2 * (nsteps - 1):
        raise AssertionError(f"Expected {2 * (nsteps - 1)} midpoint calls, found {len(trace)}")
    return trace, final


def direct_jvp(model, state, time: float, condition: np.ndarray, label: int, direction: int, scale: float):
    """Exact JVP for a one-training-SD condition displacement, at fixed mask."""
    cond = torch.as_tensor(condition[None], device=state.device, dtype=state.dtype)
    tangent = torch.zeros_like(cond)
    tangent[0, direction] = scale
    y = torch.tensor([label], device=state.device, dtype=torch.long)
    mask = torch.ones((*state.shape[:2], 1), device=state.device, dtype=torch.bool)
    t = state.new_tensor([time])

    def velocity(c):
        return network_wrapper(model, state, c, None, None, y, t, mask=mask)

    # CUDA's efficient SDPA kernel has no forward-mode AD rule in the installed
    # PyTorch. Math SDPA has the same attention semantics and supports the JVP.
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        value, derivative = torch.func.jvp(velocity, (cond,), (tangent,))
    return value.detach(), derivative.detach()


def finite_difference_error(model, state, time, condition, label, direction, scale):
    value, exact = direct_jvp(model, state, time, condition, label, direction, scale)
    step = 1e-3 * scale
    plus, minus = condition.copy(), condition.copy()
    plus[direction] += step
    minus[direction] -= step
    y = torch.tensor([label], device=state.device, dtype=torch.long)
    mask = torch.ones((*state.shape[:2], 1), device=state.device, dtype=torch.bool)
    with torch.no_grad():
        forward = network_wrapper(model, state, torch.as_tensor(plus[None], device=state.device), None, None, y, state.new_tensor([time]), mask=mask)
        backward = network_wrapper(model, state, torch.as_tensor(minus[None], device=state.device), None, None, y, state.new_tensor([time]), mask=mask)
    estimate = (forward - backward) / (2e-3)
    return float((exact - estimate).square().mean().sqrt() / exact.square().mean().sqrt().clamp_min(1e-8)), float(value.square().mean().sqrt())


def measurements(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Gradient study requires a GPU")
    device = torch.device("cuda")
    anchors = supported_anchors(args.anchors_per_class_scan, args.seed)
    scales = training_scales()
    rows = []
    checks = {}
    for model_name in ("5C", "5C+FT"):
        model = load_model(model_name, device)
        for index, anchor in enumerate(anchors):
            for draw in range(args.draws):
                noise = initial_noise(anchor["count"], anchor["row"], draw, 42, device)
                trajectories = {}
                for path in ("center", "low", "high"):
                    trajectories[path], _ = midpoint_trace(model, noise, anchor[path], anchor["label"], args.nsteps)
                if index == 0 and draw == 0:
                    checks[model_name] = {}
                    for direction in (2, 3):
                        checks[model_name][FEATURES[direction]] = finite_difference_error(
                            model, trajectories["center"][8][1],
                            trajectories["center"][8][0], anchor["center"],
                            anchor["label"], direction, float(scales[direction]),
                        )[0]
                for path in ("center", "low", "high"):
                    for stage, (time, state) in enumerate(trajectories[path]):
                        directions = range(5) if path == "center" else (anchor["scan"],)
                        values = []
                        for direction in directions:
                            velocity, derivative = direct_jvp(
                                model, state, time, anchor[path], anchor["label"],
                                direction, float(scales[direction]),
                            )
                            norm = float(derivative.square().mean().sqrt())
                            values.append((direction, norm))
                            rows.append({
                                "model": model_name, "class": anchor["label"],
                                "scan": "tau21" if anchor["scan"] == 2 else "tau32",
                                "row": anchor["row"], "draw": draw, "path": path,
                                "stage": stage, "time": time,
                                "condition": FEATURES[direction],
                                "jacobian_rms_per_valid_component": norm,
                                "velocity_rms": float(velocity.square().mean().sqrt()),
                                "jacobian_over_velocity_rms": norm / max(float(velocity.square().mean().sqrt()), 1e-8),
                                "relative_condition_sensitivity": float("nan"),
                            })
                        if path == "center":
                            total = sum(norm for _, norm in values)
                            for record in rows[-5:]:
                                record["relative_condition_sensitivity"] = (
                                    record["jacobian_rms_per_valid_component"] / total if total else float("nan")
                                )
            if (index + 1) % 5 == 0 or index + 1 == len(anchors):
                print(f"{model_name}: completed {index + 1}/{len(anchors)} anchors", flush=True)
    return rows, checks, scales


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, outdir):
    # Per-class time traces: each panel contrasts the two checkpoints using
    # all five standardized coordinates at fixed x_t and mask.
    for label in range(5):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, constrained_layout=True)
        for ax, model_name in zip(axes, ("5C", "5C+FT"), strict=True):
            subset = [r for r in rows if r["class"] == label and r["model"] == model_name and r["path"] == "center"]
            for direction, feature in enumerate(FEATURES):
                x, med, low, high = [], [], [], []
                for stage in range(18):
                    group = [r for r in subset if r["condition"] == feature and r["stage"] == stage]
                    values = np.asarray([r["jacobian_rms_per_valid_component"] for r in group])
                    x.append(group[0]["time"])
                    med.append(np.median(values))
                    low.append(np.quantile(values, 0.16))
                    high.append(np.quantile(values, 0.84))
                ax.plot(x, med, color=COLORS[direction], label=feature)
                ax.fill_between(x, low, high, color=COLORS[direction], alpha=0.08)
            ax.set(title=f"Class {label}, {model_name}", xlabel="Flow time t (noise → data)")
            ax.invert_xaxis()
            ax.grid(alpha=0.2)
        axes[0].set_ylabel("RMS ∂velocity / ∂(one training SD)")
        axes[1].legend(frameon=False, fontsize=8)
        for extension in ("pdf", "png"):
            fig.savefig(outdir / f"gradient_class_{label}.{extension}", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiment/jetnet30_tau_gradients/outputs")
    parser.add_argument("--anchors-per-class-scan", type=int, default=2)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--nsteps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if min(args.anchors_per_class_scan, args.draws) < 1 or args.nsteps != 10:
        parser.error("Need positive samples; current figures use the 10-step midpoint schedule")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    rows, checks, scales = measurements(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "gradients.csv", rows)
    (args.output_dir / "summary.json").write_text(json.dumps({
        "models": ["5C", "5C+FT"],
        "anchors_per_class_scan": args.anchors_per_class_scan,
        "draws": args.draws,
        "nsteps": args.nsteps,
        "evaluations_per_trajectory": 2 * (args.nsteps - 1),
        "training_condition_scales": dict(zip(FEATURES, map(float, scales), strict=True)),
        "jvp_vs_central_difference_relative_rms_error": checks,
        "interpretation": "center is a fixed-state direct partial along the center trajectory; low/high are direct partials evaluated along their own trajectories; multiplicity_token holds the mask fixed",
    }, indent=2) + "\n")
    plot(rows, args.output_dir)
    print(f"Wrote {len(rows)} direct sensitivity rows to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
