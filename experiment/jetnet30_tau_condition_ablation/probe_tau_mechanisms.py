"""Probe tau conditioning through velocity, network layers, and particles.

The same supported test anchors and initial noise are used for B0, Band,
R1/3, and W2. Derivatives are local, fixed-state JVPs; layer comparisons
change only the tau condition at the same state and solver time.
"""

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
sys.path.insert(0, str(ROOT / "experiment" / "jetnet30_tau_gradients"))
from jetnet30_tau_gradients import direct_jvp, midpoint_trace, training_scales  # noqa: E402
from generate_tau_response import BASELINE, RANDOM, WIDE, initial_noise, load_model  # noqa: E402
from omnilearned.diffusion import network_wrapper  # noqa: E402


CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
MODELS = {"B0": BASELINE, "Band": None, "R1/3": RANDOM, "W2": WIDE}
OUT = HERE / "outputs" / "mechanisms"
LAYER_STAGES = (0, 4, 8, 12, 17)


def selected_anchors(case: str, per_class: int, seed: int) -> list[dict]:
    source = HERE / "outputs" / "generation" / f"{case}.npz"
    rng = np.random.default_rng(seed)
    anchors = []
    with np.load(source, allow_pickle=False) as data:
        for label in range(5):
            subset = (data["model"] == "B0") & (data["label"] == label) & (data["draw"] == 0)
            rows = np.unique(data["row"][subset])
            if len(rows) < per_class:
                raise ValueError(f"Only {len(rows)} anchors for {case}/class {label}")
            for row in np.sort(rng.choice(rows, size=per_class, replace=False)):
                conditions = {}
                for point, name in ((0, "low"), (2, "center"), (4, "high")):
                    found = np.flatnonzero(subset & (data["row"] == row) & (data["point"] == point))
                    if len(found) != 1:
                        raise ValueError(f"Missing response point {case}/{label}/{row}/{point}")
                    conditions[name] = data["conditions"][found[0]].astype(np.float32)
                count = int(np.rint(conditions["center"][4] * 100))
                if not 3 <= count <= 30:
                    raise ValueError(f"Invalid particle count {case}/{label}/{row}")
                anchors.append({"row": int(row), "label": label, "count": count, **conditions})
    return anchors


def particle_bins(final: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Assign each particle a pT and radial third using the final jet."""
    particles = final[0].detach().cpu().numpy().astype(np.float64)
    pt = np.exp(particles[:, 2])
    eta, phi = particles[:, 0], particles[:, 1]
    px = np.sum(pt * np.cos(phi))
    py = np.sum(pt * np.sin(phi))
    pz = np.sum(pt * np.sinh(eta))
    jet_pt = np.hypot(px, py)
    if not np.isfinite(pt).all() or not np.isfinite(jet_pt) or jet_pt <= 0:
        raise ValueError("Non-finite final jet while assigning particle bins")
    jet_eta = np.arcsinh(pz / jet_pt)
    jet_phi = np.arctan2(py, px)
    dphi = (phi - jet_phi + np.pi) % (2 * np.pi) - np.pi
    radius = np.hypot(eta - jet_eta, dphi)
    count = len(pt)
    pt_rank = np.empty(count, dtype=np.int64)
    pt_rank[np.argsort(-pt)] = np.arange(count)
    radial_rank = np.empty(count, dtype=np.int64)
    radial_rank[np.argsort(radius)] = np.arange(count)
    return (
        np.minimum(2, (3 * pt_rank) // count),
        np.minimum(2, (3 * radial_rank) // count),
    )


def layer_outputs(model, state: torch.Tensor, time: float, condition: np.ndarray, label: int) -> dict[str, np.ndarray]:
    results = {}
    handles = []

    def hook(name):
        def save(_module, _arguments, output):
            results[name] = output.detach().cpu().numpy()
        return save

    handles.append(model.body.cond_embed.register_forward_hook(hook("embedding")))
    for family, blocks in (("body", model.body.in_blocks), ("generator", model.generator.in_blocks)):
        for index, block in enumerate(blocks):
            handles.append(block.register_forward_hook(hook(f"{family}.{index}")))
    try:
        cond = torch.as_tensor(condition[None], device=state.device, dtype=state.dtype)
        class_id = torch.tensor([label], device=state.device, dtype=torch.long)
        mask = torch.ones((*state.shape[:2], 1), device=state.device, dtype=torch.bool)
        with torch.no_grad():
            network_wrapper(model, state, cond, None, None, class_id,
                            state.new_tensor([time]), mask=mask)
    finally:
        for handle in handles:
            handle.remove()
    return results


def relative_change(low: np.ndarray, high: np.ndarray, input_sd: float) -> float:
    if low.shape != high.shape or input_sd <= 0:
        raise ValueError("Mismatched layer outputs or condition span")
    baseline = float(np.sqrt(np.mean(np.square(low.astype(np.float64)))))
    difference = float(np.sqrt(np.mean(np.square(high.astype(np.float64) - low))))
    return difference / max(baseline, 1e-8) / input_sd


def measure(case: str, anchors: list[dict], draws: int, scales: np.ndarray) -> tuple[list[dict], list[dict], list[dict]]:
    if not torch.cuda.is_available():
        raise RuntimeError("Tau mechanism probes require a GPU compute node")
    device = torch.device("cuda")
    direction = 2 if case.startswith("tau21") else 3
    velocity_rows, layer_rows, particle_rows = [], [], []
    for model_name, tag in MODELS.items():
        model = load_model(f"jetnet30_tau_ablation_{case}" if tag is None else tag, device)
        for number, anchor in enumerate(anchors, 1):
            span = float(anchor["high"][direction] - anchor["low"][direction])
            input_sd = span / float(scales[direction])
            if input_sd <= 0:
                raise ValueError(f"Non-positive tau span in {case}/{anchor['row']}")
            for draw in range(draws):
                noise = initial_noise(anchor["count"], anchor["row"], draw, 42, device)
                trace, final = midpoint_trace(model, noise, anchor["center"], anchor["label"], 10)
                pt_bin, radial_bin = particle_bins(final)
                for stage, (time, state) in enumerate(trace):
                    velocity, derivative = direct_jvp(
                        model, state, time, anchor["center"], anchor["label"],
                        direction, float(scales[direction]),
                    )
                    v = velocity[0].cpu().numpy()
                    d = derivative[0].cpu().numpy()
                    common = {
                        "case": case, "model": model_name, "class": anchor["label"],
                        "row": anchor["row"], "draw": draw, "stage": stage,
                        "time": time,
                    }
                    v_rms = float(np.sqrt(np.mean(np.square(v))))
                    d_rms = float(np.sqrt(np.mean(np.square(d))))
                    velocity_rows.append({**common, "jacobian_rms_per_training_sd": d_rms,
                                          "velocity_rms": v_rms,
                                          "jacobian_over_velocity_rms": d_rms / max(v_rms, 1e-8)})
                    for kind, bins in (("pt_rank", pt_bin), ("radial_rank", radial_bin)):
                        for group in range(3):
                            selected = bins == group
                            if not selected.any():
                                continue
                            particle_rows.append({
                                **common, "kind": kind, "third": group,
                                "particles": int(selected.sum()),
                                "jacobian_rms_per_training_sd": float(np.sqrt(np.mean(np.square(d[selected])))),
                                "velocity_rms": float(np.sqrt(np.mean(np.square(v[selected])))),
                            })
                    if stage in LAYER_STAGES:
                        low = layer_outputs(model, state, time, anchor["low"], anchor["label"])
                        high = layer_outputs(model, state, time, anchor["high"], anchor["label"])
                        if set(low) != set(high):
                            raise ValueError("Missing network-layer capture")
                        for layer in low:
                            if layer == "embedding":
                                slices = (("condition_embedding", slice(None)),)
                            else:
                                prefix = 6 if layer.startswith("body") else 7
                                slices = (("condition_token", slice(prefix - 1, prefix)),
                                          ("particle_tokens", slice(prefix, None)))
                            for token_type, selection in slices:
                                a = low[layer].reshape(-1, low[layer].shape[-1])[selection]
                                b = high[layer].reshape(-1, high[layer].shape[-1])[selection]
                                layer_rows.append({
                                    **common, "layer": layer, "token_type": token_type,
                                    "relative_rms_change_per_training_sd": relative_change(a, b, input_sd),
                                })
            if number % 5 == 0 or number == len(anchors):
                print(f"{case}/{model_name}: {number}/{len(anchors)} anchors", flush=True)
        del model
        torch.cuda.empty_cache()
    return velocity_rows, layer_rows, particle_rows


def atomic_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--anchors-per-class", type=int, default=8)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    if args.anchors_per_class < 1 or args.draws < 1 or args.draws > 4:
        parser.error("Need positive anchor and draw counts (at most 4 existing draws)")
    destination = OUT / args.case
    if (destination / "complete.json").exists():
        raise FileExistsError(f"Completed probe exists: {destination}")
    anchors = selected_anchors(args.case, args.anchors_per_class, args.seed)
    scales = training_scales()
    if args.select_only:
        print(f"{args.case}: selected {len(anchors)} anchors; training scales {scales.tolist()}")
        return
    velocity, layers, particles = measure(args.case, anchors, args.draws, scales)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_csv(destination / "velocity.csv", velocity)
    atomic_csv(destination / "layers.csv", layers)
    atomic_csv(destination / "particles.csv", particles)
    (destination / "complete.json").write_text(json.dumps({
        "case": args.case, "models": list(MODELS), "anchors_per_class": args.anchors_per_class,
        "draws": args.draws, "seed": args.seed, "nsteps": 10,
        "velocity_call_sites": 18, "layer_stages": LAYER_STAGES,
        "condition_scales": scales.astype(float).tolist(),
        "fixed_state": "JVP and layer changes hold the solver state, time, mask, and other conditions fixed",
        "particle_bins": "pT and radial thirds assigned on the final center-condition jet",
    }, indent=2) + "\n")
    print(f"Saved {args.case}: {len(velocity)} velocity, {len(layers)} layer, {len(particles)} particle rows", flush=True)


if __name__ == "__main__":
    main()
