"""Paired, in-band tau response generation for the JetNet30 ablation models."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiment" / "jetnet30_tau_response"))

from jetnet30_tau_response import (  # noqa: E402
    CHECKPOINTS,
    choose_scans,
    initial_noise,
    jet_observables,
    midpoint_sample,
    read_conditions,
)
from omnilearned.checkpoint import load_weights  # noqa: E402
from omnilearned.runtime import make_model  # noqa: E402


CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
BASELINE = "jetnet30_conditional_full_tau"
RANDOM = "jetnet30_tau_ablation_random_third"
WIDE = "jetnet30_tau_ablation_cond_mlp_x2"
OUTPUT = HERE / "outputs" / "generation"
OBSERVABLE_INDEX = {"tau21": 6, "tau32": 7}


def case_selection(case: str, args: argparse.Namespace):
    axis = case.split("_", 1)[0]
    train_rows = np.load(HERE / "outputs" / "selections" / case / "train.npy")
    test_rows = np.load(HERE / "outputs" / "selections" / case / "test.npy")
    train, train_labels = read_conditions("train")
    test, test_labels = read_conditions("test")
    scans, info = choose_scans(
        train[train_rows], train_labels[train_rows],
        test[test_rows], test_labels[test_rows],
        args.anchors_per_class, args.points, args.neighbors,
        args.support_radius, args.minimum_span, args.seed,
        scan_ids=(2 if axis == "tau21" else 3,),
    )
    for item in scans:
        item["row"] = int(test_rows[item["row"]])
    return axis, scans, info, test, int(len(train_rows)), int(len(test_rows))


def load_model(tag: str, device: torch.device) -> torch.nn.Module:
    path = CHECKPOINTS / f"best_model_{tag}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved.get("config", {})
    if (
        config.get("dataset") != "jetnet30"
        or config.get("mode") != "generator"
        or config.get("conditional") is not True
        or config.get("num_cond") != 5
        or config.get("num_classes") != 5
        or config.get("cond_mlp_hidden_factor", 1) != (2 if tag == WIDE else 1)
    ):
        raise ValueError(f"Unexpected checkpoint configuration: {path}")
    if saved.get("ema") is None:
        raise ValueError(f"EMA weights missing: {path}")
    model = make_model(config).to(device)
    load_weights(model, saved, ema=True)
    return model.eval()


def summary_rows(data: dict, axis: str, names: dict[str, str]) -> list[dict]:
    target = OBSERVABLE_INDEX[axis]
    other = 7 if target == 6 else 6
    rows = []
    for label in range(5):
        for model_name in names:
            selected = (data["label"] == label) & (data["model"] == model_name)
            slopes, errors, biases, other_drift, pt_drift, mass_drift = [], [], [], [], [], []
            for row in np.unique(data["row"][selected]):
                for draw in np.unique(data["draw"][selected & (data["row"] == row)]):
                    part = selected & (data["row"] == row) & (data["draw"] == draw)
                    order = np.argsort(data["point"][part])
                    x = data["conditions"][part, 2 if axis == "tau21" else 3][order]
                    obs = data["observables"][part][order]
                    y = obs[:, target]
                    if len(x) != len(np.unique(data["point"][part])) or len(x) < 3:
                        raise ValueError("Incomplete response scan")
                    if np.isfinite(y).all():
                        slopes.append(float(np.polyfit(x, y, 1)[0]))
                        errors.append(float(np.mean(np.abs(y - x))))
                        biases.append(float(np.mean(y - x)))
                    if np.isfinite(obs[:, [other, 0, 1]]).all():
                        other_drift.append(float(obs[-1, other] - obs[0, other]))
                        pt_drift.append(float(obs[-1, 0] - obs[0, 0]))
                        mass_drift.append(float(obs[-1, 1] - obs[0, 1]))
            median = lambda values: float(np.median(values)) if values else float("nan")
            rows.append({
                "case": axis,
                "class": label,
                "model": model_name,
                "anchors": len(np.unique(data["row"][selected])),
                "draws": len(np.unique(data["draw"][selected])),
                "median_slope": median(slopes),
                "median_abs_error": median(errors),
                "median_bias": median(biases),
                "median_other_tau_drift": median(other_drift),
                "median_pt_drift": median(pt_drift),
                "median_mass_drift": median(mass_drift),
            })
    return rows


@torch.no_grad()
def generate(case: str, args: argparse.Namespace) -> None:
    axis, scans, selection, test, ntrain, ntest = case_selection(case, args)
    print(f"{case}: {len(scans)} supported scans; {ntrain} train and {ntest} test events in band", flush=True)
    print(json.dumps(selection["selection"], indent=2), flush=True)
    if args.select_only:
        return
    output = OUTPUT / f"{case}.npz"
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing generation: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires a GPU compute node")
    import fastjet

    device = torch.device("cuda")
    tags = {
        "B0": BASELINE,
        "band": f"jetnet30_tau_ablation_{case}",
        "R1/3": RANDOM,
        "W2": WIDE,
    }
    models = {name: load_model(tag, device) for name, tag in tags.items()}
    jet_def = fastjet.JetDefinition(fastjet.kt_algorithm, 0.8)
    records = {key: [] for key in (
        "model", "row", "label", "draw", "scan", "point",
        "support_distance", "conditions", "observables",
    )}
    for number, item in enumerate(scans, 1):
        row, label, count = (item[key] for key in ("row", "label", "count"))
        virtual = np.repeat(test[row : row + 1], args.points, axis=0)
        virtual[:, item["scan"]] = item["grid"]
        for draw in range(args.draws):
            noise = initial_noise(count, row, draw, args.seed, device)
            for model_name, model in models.items():
                particles = midpoint_sample(model, noise, virtual, label, nsteps=args.nsteps)
                observed = jet_observables(
                    particles.astype(np.float64),
                    np.full(args.points, count, dtype=np.int64), jet_def,
                )
                for point in range(args.points):
                    for key, value in (
                        ("model", model_name), ("row", row), ("label", label),
                        ("draw", draw), ("scan", item["scan"]), ("point", point),
                        ("support_distance", item["support_distance"][point]),
                        ("conditions", virtual[point]), ("observables", observed[point]),
                    ):
                        records[key].append(value)
        if number % 10 == 0 or number == len(scans):
            print(f"{case}: completed {number}/{len(scans)} anchors", flush=True)
    data = {
        key: np.asarray(values, dtype="U8" if key == "model" else None)
        for key, values in records.items()
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(output)
    details = {
        "case": case,
        "axis": axis,
        "models": tags,
        "weights": "EMA",
        "solver": "midpoint",
        "nsteps": args.nsteps,
        "velocity_evaluations_per_sample": 2 * (args.nsteps - 1),
        "anchors_per_class": args.anchors_per_class,
        "draws_per_anchor": args.draws,
        "points_per_scan": args.points,
        "training_events_in_band": ntrain,
        "test_events_in_band": ntest,
        **selection,
    }
    output.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    summary = summary_rows(data, axis, tags)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved {output} and per-class summary", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=(*CASES, "all"))
    parser.add_argument("--anchors-per-class", type=int, default=30)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--points", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=128)
    parser.add_argument("--support-radius", type=float, default=0.75)
    parser.add_argument("--minimum-span", type=float, default=0.025)
    parser.add_argument("--nsteps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--check-models", action="store_true")
    args = parser.parse_args()
    if args.case == "all" and not (args.select_only or args.check_models):
        parser.error("--case all requires --select-only or --check-models")
    if min(args.anchors_per_class, args.draws, args.neighbors) < 1 or args.points < 3 or args.nsteps < 2:
        parser.error("Positive counts, at least three scan points, and at least two steps are required")
    if args.check_models:
        cases = CASES if args.case == "all" else (args.case,)
        for tag in (BASELINE, RANDOM, WIDE, *(f"jetnet30_tau_ablation_{case}" for case in cases)):
            model = load_model(tag, torch.device("cpu"))
            print(f"Verified EMA checkpoint {tag}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
        return
    for case in CASES if args.case == "all" else (args.case,):
        generate(case, args)


if __name__ == "__main__":
    main()
