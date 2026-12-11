"""Tau-dependent attention and representation changes in JetNet30 PET generators.

The condition vector is embedded as one body prefix token. This analysis
compares (a) two tau values at the same particle state and time and (b) states
reached from identical initial noise under their separate conditions. It
reconstructs attention probabilities from Q/K and validates P@V against the
actual Attention module output; attention weights are descriptive, not causal.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_ROOT / "jetnet30_tau_gradients"))
sys.path.insert(0, str(EXPERIMENT_ROOT / "jetnet30_tau_response"))
from jetnet30_tau_gradients import midpoint_trace, supported_anchors
from jetnet30_tau_response import initial_noise, load_model
from omnilearned.diffusion import network_wrapper


ROOT = Path(__file__).resolve().parents[2]
PRIORITY = {(2, 3): "class2_tau32", (3, 2): "class3_tau21", (4, 2): "class4_tau21"}
LAYERS = [*(f"body.{i}" for i in range(8)), "generator.0", "generator.1"]


def manual_attention(module, kwargs, actual):
    """Materialize valid-row probabilities for B=1, matching Attention.forward."""
    query, key, value = (kwargs[name] for name in ("query", "key", "value"))
    if query is not key or key is not value:
        raise ValueError("Expected self-attention in PET body/generator")
    if kwargs.get("attn_mask") is not None:
        raise ValueError("Selected JetNet30 models unexpectedly use interaction bias")
    q, k, v = F.linear(query, module.in_proj_weight, module.in_proj_bias).chunk(3, -1)
    heads, depth = module.num_heads, module.head_dim
    if query.ndim == 2:
        offsets = kwargs.get("offsets")
        if offsets is None or len(offsets) != 2:
            raise ValueError("Expected one packed jet and its two offsets")
        q, k, v = [tensor.reshape(-1, heads, depth).transpose(0, 1) for tensor in (q, k, v)]
    elif query.ndim == 3 and len(query) == 1:
        q, k, v = [tensor.reshape(1, -1, heads, depth).transpose(1, 2)[0] for tensor in (q, k, v)]
    else:
        raise ValueError("Attention capture requires one dense or packed jet")
    if module.qk_scale is not None:
        q = F.normalize(q, dim=-1) * module.qk_scale[:, None, None]
        k = F.normalize(k, dim=-1)
        scores = q @ k.transpose(-1, -2)
    else:
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(depth)
    padding = kwargs.get("key_padding_mask")
    if padding is not None:
        scores = scores.masked_fill(padding[0][None, None, :], -torch.inf)
    probabilities = scores.softmax(dim=-1)
    context = (probabilities @ v).transpose(0, 1).reshape(-1, heads * depth)
    projected = module.out_proj(context)
    if query.ndim == 3:
        projected = projected.unsqueeze(0)
    max_error = float((projected - actual).abs().max())
    scale = max(1.0, float(actual.abs().max()))
    if max_error / scale > 5e-4:
        raise AssertionError(f"Reconstructed attention output differs from network: {max_error / scale:.3g}")
    return probabilities.detach().cpu().numpy(), max_error / scale


def capture(model, state, time, condition, label):
    """Capture only body/global and generator blocks, plus local topology."""
    if model.body.use_int or not model.body.use_local:
        raise ValueError("Expected JetNet30 body with local embedding and no interaction bias")
    result, handles = {}, []
    maximum_error = [0.0]

    def attention_hook(name):
        def hook(module, args, kwargs, output):
            probabilities, error = manual_attention(module, kwargs, output[0])
            result[name + ".weights"] = probabilities
            result[name + ".attention_output"] = output[0].detach().cpu().numpy()
            maximum_error[0] = max(maximum_error[0], error)
        return hook

    def tensor_hook(name):
        def hook(module, args, output):
            result[name] = output.detach().cpu().numpy()
        return hook

    def local_hook(module, args, output):
        result["local_embedding"] = output[0].detach().cpu().numpy()
        result["neighbors"] = output[1].detach().cpu().numpy()

    handles.append(model.body.local_physics.register_forward_hook(local_hook))
    for family, blocks in (("body", model.body.in_blocks), ("generator", model.generator.in_blocks)):
        for index, block in enumerate(blocks):
            name = f"{family}.{index}"
            handles.append(block.attn.register_forward_hook(attention_hook(name), with_kwargs=True))
            handles.append(block.mlp.register_forward_hook(tensor_hook(name + ".mlp_output")))
            handles.append(block.register_forward_hook(tensor_hook(name + ".hidden")))
    try:
        cond = torch.as_tensor(condition[None], device=state.device, dtype=state.dtype)
        y = torch.tensor([label], device=state.device, dtype=torch.long)
        mask = torch.ones((*state.shape[:2], 1), device=state.device, dtype=torch.bool)
        with torch.no_grad():
            result["velocity"] = network_wrapper(
                model, state, cond, None, None, y,
                state.new_tensor([time]), mask=mask,
            ).detach().cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()
    result["max_attention_reconstruction_error"] = maximum_error[0]
    return result


def relative_rms(reference, changed, prefix):
    reference = np.asarray(reference).reshape(-1, reference.shape[-1])
    changed = np.asarray(changed).reshape(-1, changed.shape[-1])
    parts = (slice(0, prefix), slice(prefix, None))
    values = []
    for selection in parts:
        baseline = np.sqrt(np.mean(reference[selection] ** 2))
        difference = np.sqrt(np.mean((changed[selection] - reference[selection]) ** 2))
        values.append(float(difference / max(baseline, 1e-8)))
    return values


def js_rows(p, q):
    p, q = p.astype(np.float64), q.astype(np.float64)
    midpoint = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = np.where(p > 0, p * np.log2(p / midpoint), 0.0)
        second = np.where(q > 0, q * np.log2(q / midpoint), 0.0)
    return 0.5 * (first + second).sum(-1)


def topology_change(reference, changed):
    a, b = reference["neighbors"], changed["neighbors"]
    if a.shape != b.shape:
        raise ValueError("Compared masks have different multiplicities")
    return float(np.mean(a != b))


def compare(reference, changed, model_name, anchor, draw, stage, time, comparison):
    common = {
        "model": model_name, "class": anchor["label"],
        "scan": "tau21" if anchor["scan"] == 2 else "tau32",
        "row": anchor["row"], "draw": draw,
        "stage": stage, "time": time, "comparison": comparison,
    }
    attention_rows, representation_rows = [], []
    for layer in LAYERS:
        prefix = 6 if layer.startswith("body") else 7
        p, q = reference[layer + ".weights"], changed[layer + ".weights"]
        if p.shape != q.shape:
            raise ValueError("Compared attention matrices differ in shape")
        for head in range(len(p)):
            attention_rows.append({
                **common, "layer": layer, "head": head,
                "particle_row_js_bits": float(np.mean(js_rows(p[head, prefix:], q[head, prefix:]))),
                "particle_particle_mad": float(np.mean(np.abs(p[head, prefix:, prefix:] - q[head, prefix:, prefix:]))),
                "particle_prefix_mad": float(np.mean(np.abs(p[head, prefix:, :prefix] - q[head, prefix:, :prefix]))),
                "prefix_particle_mad": float(np.mean(np.abs(p[head, :prefix, prefix:] - q[head, :prefix, prefix:]))),
            })
        hidden_prefix, hidden_particle = relative_rms(reference[layer + ".hidden"], changed[layer + ".hidden"], prefix)
        attention_prefix, attention_particle = relative_rms(reference[layer + ".attention_output"], changed[layer + ".attention_output"], prefix)
        mlp_prefix, mlp_particle = relative_rms(reference[layer + ".mlp_output"], changed[layer + ".mlp_output"], prefix)
        representation_rows.append({
            **common, "layer": layer,
            "hidden_prefix_relative_rms": hidden_prefix,
            "hidden_particle_relative_rms": hidden_particle,
            "attention_prefix_relative_rms": attention_prefix,
            "attention_particle_relative_rms": attention_particle,
            "mlp_prefix_relative_rms": mlp_prefix,
            "mlp_particle_relative_rms": mlp_particle,
            "velocity_relative_rms": float(
                np.sqrt(np.mean((changed["velocity"] - reference["velocity"]) ** 2))
                / max(np.sqrt(np.mean(reference["velocity"] ** 2)), 1e-8)
            ),
            "local_embedding_relative_rms": float(
                np.sqrt(np.mean((changed["local_embedding"] - reference["local_embedding"]) ** 2))
                / max(np.sqrt(np.mean(reference["local_embedding"] ** 2)), 1e-8)
            ),
            "neighbor_slot_fraction_changed": topology_change(reference, changed),
        })
    return attention_rows, representation_rows


def save_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plots(attention_rows, representation_rows, directory):
    for (label, scan), title in PRIORITY.items():
        for metric, records, field in (
            ("attention_js", attention_rows, "particle_row_js_bits"),
            ("hidden_rms", representation_rows, "hidden_particle_relative_rms"),
            ("attention_output_rms", representation_rows, "attention_particle_relative_rms"),
            ("mlp_output_rms", representation_rows, "mlp_particle_relative_rms"),
        ):
            fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
            matrices = []
            for comparison in ("fixed_state", "full_trajectory"):
                for model_name in ("5C", "5C+FT"):
                    selected = [
                        r for r in records if r["class"] == label and r["scan"] == ("tau21" if scan == 2 else "tau32")
                        and r["comparison"] == comparison and r["model"] == model_name
                    ]
                    matrix = np.empty((len(LAYERS), 18))
                    for i, layer in enumerate(LAYERS):
                        for stage in range(18):
                            matrix[i, stage] = np.median([r[field] for r in selected if r["layer"] == layer and r["stage"] == stage])
                    matrices.append(matrix)
            limit = max(np.quantile(np.concatenate([m.ravel() for m in matrices]), 0.99), 1e-8)
            for ax, matrix, comparison, model_name in zip(
                axes.flat, matrices,
                ("fixed_state", "fixed_state", "full_trajectory", "full_trajectory"),
                ("5C", "5C+FT", "5C", "5C+FT"), strict=True,
            ):
                image = ax.imshow(matrix, origin="lower", aspect="auto", vmin=0, vmax=limit, cmap="viridis")
                ax.axhline(7.5, color="white", lw=0.8)
                ax.set(title=f"{model_name}: {comparison}", xlabel="Midpoint velocity call")
                ax.set_yticks(range(len(LAYERS)), [*(f"B{i}" for i in range(8)), "G0", "G1"])
                fig.colorbar(image, ax=ax, shrink=0.7)
            fig.suptitle(f"{title}: {metric}")
            for extension in ("png", "pdf"):
                fig.savefig(directory / f"{title}_{metric}.{extension}", dpi=160)
            plt.close(fig)


def representative_plots(maps, directory):
    """Show one high-response head per priority class at the final velocity call."""
    for title in PRIORITY.values():
        key = f"{title}_5C+FT_fixed_state"
        low = maps[key + "_low_body7"]
        high = maps[key + "_high_body7"]
        prefix = 6
        head = int(np.argmax(np.mean(np.abs(high[:, prefix:, :] - low[:, prefix:, :]), axis=(1, 2))))
        change = np.abs(high[head, prefix:, prefix:] - low[head, prefix:, prefix:])
        low_particles = low[head, prefix:, prefix:]
        high_particles = high[head, prefix:, prefix:]
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.3), constrained_layout=True)
        common_max = max(float(low_particles.max()), float(high_particles.max()))
        for ax, matrix, label in zip(
            axes[:3], (low_particles, high_particles, change),
            ("Low tau", "High tau", "Absolute change"), strict=True,
        ):
            ax.imshow(matrix, origin="lower", cmap="viridis", vmin=0,
                      vmax=common_max if label != "Absolute change" else None)
            ax.set(title=label, xlabel="Particle key", ylabel="Particle query")
        positions = maps[key + "_low_state"][0, :, :2]
        importance = change.mean(axis=1)
        points = axes[3].scatter(positions[:, 0], positions[:, 1], c=importance,
                                 cmap="magma", s=25)
        axes[3].set(title="Mean query-row change", xlabel="Relative eta", ylabel="Relative phi")
        fig.colorbar(points, ax=axes[3], shrink=0.75)
        fig.suptitle(f"{title}: 5C+FT body layer 7, head {head}, fixed state, last velocity call")
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"{title}_representative_head.{extension}", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiment/jetnet30_tau_transformer/outputs")
    parser.add_argument("--anchors-per-class-scan", type=int, default=2)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--nsteps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if min(args.anchors_per_class_scan, args.draws) < 1 or args.nsteps != 10:
        parser.error("Need positive samples and the 10-step midpoint schedule")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(args.output_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("Transformer capture requires a GPU")
    anchors = supported_anchors(args.anchors_per_class_scan, args.seed)
    device = torch.device("cuda")
    attention_rows, representation_rows, representative_maps = [], [], {}
    max_error = 0.0
    for model_name in ("5C", "5C+FT"):
        model = load_model(model_name, device)
        for index, anchor in enumerate(anchors):
            for draw in range(args.draws):
                noise = initial_noise(anchor["count"], anchor["row"], draw, 42, device)
                low_trace, _ = midpoint_trace(model, noise, anchor["low"], anchor["label"], args.nsteps)
                high_trace, _ = midpoint_trace(model, noise, anchor["high"], anchor["label"], args.nsteps)
                for stage, ((time, low_state), (other_time, high_state)) in enumerate(zip(low_trace, high_trace, strict=True)):
                    if abs(time - other_time) > 1e-6:
                        raise AssertionError("Paired solver evaluation times differ")
                    low = capture(model, low_state, time, anchor["low"], anchor["label"])
                    fixed_high = capture(model, low_state, time, anchor["high"], anchor["label"])
                    full_high = capture(model, high_state, time, anchor["high"], anchor["label"])
                    max_error = max(max_error, *(
                        item["max_attention_reconstruction_error"] for item in (low, fixed_high, full_high)
                    ))
                    for comparison, changed in (("fixed_state", fixed_high), ("full_trajectory", full_high)):
                        a, r = compare(low, changed, model_name, anchor, draw, stage, time, comparison)
                        attention_rows.extend(a)
                        representation_rows.extend(r)
                        if stage == 17 and draw == 0 and (anchor["label"], anchor["scan"]) in PRIORITY:
                            key = f"{PRIORITY[anchor['label'], anchor['scan']]}_{model_name}_{comparison}"
                            if key + "_low_body7" not in representative_maps:
                                for layer in ("body.7", "generator.1"):
                                    representative_maps[key + "_low_" + layer.replace(".", "")] = low[layer + ".weights"]
                                    representative_maps[key + "_high_" + layer.replace(".", "")] = changed[layer + ".weights"]
                                representative_maps[key + "_low_state"] = low_state.cpu().numpy()
                                representative_maps[key + "_high_state"] = high_state.cpu().numpy() if comparison == "full_trajectory" else low_state.cpu().numpy()
            if (index + 1) % 5 == 0 or index + 1 == len(anchors):
                print(f"{model_name}: captured {index + 1}/{len(anchors)} anchors", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(args.output_dir / "attention_metrics.csv", attention_rows)
    save_csv(args.output_dir / "representation_metrics.csv", representation_rows)
    np.savez_compressed(args.output_dir / "representative_attention.npz", **representative_maps)
    (args.output_dir / "summary.json").write_text(json.dumps({
        "models": ["5C", "5C+FT"],
        "anchors_per_class_scan": args.anchors_per_class_scan,
        "draws": args.draws,
        "nsteps": args.nsteps,
        "body_prefix": "four learned tokens, time token, one combined condition token",
        "generator_prefix": "class token plus the six body prefix tokens",
        "max_relative_attention_reconstruction_error": max_error,
        "fixed_state": "same low-condition particle state and time, changing only tau condition",
        "full_trajectory": "same initial noise, distinct low/high-condition particle trajectories",
        "caution": "Attention probabilities and representation changes are descriptive, not causal attributions",
    }, indent=2) + "\n")
    plots(attention_rows, representation_rows, args.output_dir)
    representative_plots(representative_maps, args.output_dir)
    print(f"Wrote {len(attention_rows)} head rows and {len(representation_rows)} layer rows to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
