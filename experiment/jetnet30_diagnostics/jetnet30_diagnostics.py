"""Generate a matched JetNet30 sample and plot training and jet observables.

The comparison uses held-out test conditions. Jet mass uses the retained 30
particles as massless four-vectors in relative eta/phi coordinates. The stored
log(E) is in the lab frame and cannot be combined with relative eta directly.
N-subjettiness uses beta=1 and exclusive-kT axes (FastJet, R=0.8); the common
normalization cancels in ratios.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def generate_sample(args):
    import torch

    from omnilearned.checkpoint import load_weights
    from omnilearned.diffusion import generate
    from omnilearned.runtime import make_model

    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires a GPU compute node")
    if args.output.exists():
        raise FileExistsError(args.output)

    rng = np.random.default_rng(args.seed)
    with h5py.File(args.test, "r") as source:
        labels = np.asarray(source["pid"][:], dtype=np.int64)
        classes = np.unique(labels)
        if not np.array_equal(classes, np.arange(5)):
            raise ValueError(f"Expected JetNet30 labels 0..4, found {classes}")
        selected = np.sort(
            np.concatenate(
                [
                    rng.choice(np.flatnonzero(labels == y), args.per_class, replace=False)
                    for y in classes
                ]
            )
        )
        reference = np.asarray(source["data"][selected], dtype=np.float32)
        conditions = np.asarray(source["global"][selected], dtype=np.float32)
        selected_labels = labels[selected]

    if reference.shape[1:] != (30, 4) or conditions.shape[1:] != (3,):
        raise ValueError("Unexpected JetNet30 data/global shape")
    counts = np.rint(conditions[:, -1] * 100).astype(np.int64)
    valid_counts = np.count_nonzero(reference[:, :, 2] != 0, axis=1)
    if not np.array_equal(counts, valid_counts):
        raise ValueError("The last global feature disagrees with valid particle counts")

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    if (config.get("dataset"), config.get("mode")) != ("jetnet30", "generator"):
        raise ValueError("Checkpoint is not a JetNet30 generator")
    model = make_model(config).to(device).eval()
    load_weights(model, saved, ema=True)

    generated = np.empty_like(reference)
    for start in range(0, len(selected), args.batch_size):
        stop = min(start + args.batch_size, len(selected))
        cond = torch.from_numpy(conditions[start:stop]).to(device)
        y = torch.from_numpy(selected_labels[start:stop]).to(device)
        generated[start:stop] = (
            generate(
                model,
                y,
                (stop - start, 30, 4),
                cond=cond,
                nsteps=args.nsteps,
                multiplicity=cond[:, -1],
                dataset="jetnet30",
                device=device,
            )
            .cpu()
            .numpy()
        )
        print(f"Generated {stop}/{len(selected)} jets", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "x") as result:
        result.create_dataset("reference", data=reference, compression="gzip")
        result.create_dataset("generated", data=generated, compression="gzip")
        result.create_dataset("global", data=conditions)
        result.create_dataset("pid", data=selected_labels)
        result.create_dataset("counts", data=counts)
        result.create_dataset("source_row", data=selected)
        result.attrs.update(
            checkpoint=str(args.checkpoint),
            checkpoint_epoch=int(saved["epoch"]),
            checkpoint_best_val_loss=float(saved["loss"]),
            use_ema=True,
            nsteps=args.nsteps,
            seed=args.seed,
            per_class=args.per_class,
            test_file=str(args.test),
        )
    print(f"Saved {args.output}", flush=True)


def observables(clouds, counts):
    import fastjet

    result = np.full((len(clouds), 3), np.nan, dtype=np.float64)
    jet_def = fastjet.JetDefinition(fastjet.kt_algorithm, 0.8)
    bad_mass = bad_input = 0
    for event, (cloud, count) in enumerate(zip(clouds, counts, strict=True)):
        x = np.asarray(cloud[:count], dtype=np.float64)
        if count < 3 or not np.isfinite(x).all():
            bad_input += 1
            continue
        eta, phi = x[:, 0], x[:, 1]
        with np.errstate(over="ignore", invalid="ignore"):
            pt = np.exp(x[:, 2])
            energy = pt * np.cosh(eta)
            px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        if not np.isfinite(np.stack((pt, energy, px, py, pz))).all():
            bad_input += 1
            continue
        mass2 = energy.sum() ** 2 - px.sum() ** 2 - py.sum() ** 2 - pz.sum() ** 2
        if mass2 < -1e-6:
            bad_mass += 1
        else:
            result[event, 0] = np.sqrt(max(mass2, 0.0))

        particles = [
            fastjet.PseudoJet(float(a), float(b), float(c), float(d))
            for a, b, c, d in zip(px, py, pz, energy, strict=True)
        ]
        sequence = fastjet.ClusterSequence(particles, jet_def)
        taus = []
        for n_axes in (1, 2, 3):
            axes = sequence.exclusive_jets(n_axes)
            axis_eta = np.array([axis.eta() for axis in axes])
            axis_phi = np.array([axis.phi() for axis in axes])
            d_eta = eta[:, None] - axis_eta[None, :]
            d_phi = (phi[:, None] - axis_phi[None, :] + np.pi) % (2 * np.pi) - np.pi
            d_r = np.hypot(d_eta, d_phi)
            taus.append(np.sum(pt * d_r.min(axis=1)) / pt.sum())
        if taus[0] > 0:
            result[event, 1] = taus[1] / taus[0]
        if taus[1] > 0:
            result[event, 2] = taus[2] / taus[1]
    return result, {"negative_mass_squared": bad_mass, "invalid_input": bad_input}


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


def plot_training(history_path, output_dir):
    import matplotlib.pyplot as plt

    history = json.loads(history_path.read_text())
    train = np.asarray(history["train_loss"])
    val = np.asarray(history["val_loss"])
    if len(train) != len(val):
        raise ValueError("Training and validation histories have different lengths")
    epochs = np.arange(1, len(train) + 1)
    best = int(np.argmin(val))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, start in zip(axes, (0, max(0, len(train) - 75)), strict=True):
        ax.plot(epochs[start:], train[start:], label="Train", lw=1.4)
        ax.plot(epochs[start:], val[start:], label="Validation", lw=1.4)
        if best >= start:
            ax.scatter([epochs[best]], [val[best]], color="crimson", zorder=3)
        ax.set(xlabel="Epoch", ylabel="Flow matching loss")
        ax.grid(alpha=0.25)
    axes[0].set_title("Full training")
    axes[1].set_title("Last 75 epochs")
    axes[0].legend()
    fig.suptitle(f"JetNet30 | best validation {val[best]:.4f} at epoch {best + 1}")
    save_figure(fig, output_dir / "training_loss")
    plt.close(fig)
    return {"epochs": len(train), "best_epoch": best + 1, "best_val_loss": float(val[best])}


def plot_distributions(reference, generated, labels, output_dir):
    import matplotlib.pyplot as plt
    from scipy.stats import ks_2samp, wasserstein_distance

    names = ("mass_GeV", "tau21", "tau32")
    titles = ("Jet mass [GeV]", r"$\tau_2/\tau_1$", r"$\tau_3/\tau_2$")
    limits = []
    summary = {}
    for i, name in enumerate(names):
        a = reference[:, i][np.isfinite(reference[:, i])]
        b = generated[:, i][np.isfinite(generated[:, i])]
        if len(a) == 0 or len(b) == 0:
            raise ValueError(f"No finite {name} values")
        pooled = np.concatenate((a, b))
        lo = max(0.0, float(np.quantile(pooled, 0.002)))
        hi = float(np.quantile(pooled, 0.998))
        if hi <= lo:
            hi = lo + 1.0
        limits.append((lo, hi))
        summary[name] = {
            "reference_mean": float(a.mean()),
            "generated_mean": float(b.mean()),
            "reference_median": float(np.median(a)),
            "generated_median": float(np.median(b)),
            "reference_valid": len(a),
            "generated_valid": len(b),
            "ks_statistic": float(ks_2samp(a, b).statistic),
            "wasserstein_distance": float(wasserstein_distance(a, b)),
            "plot_range": [lo, hi],
        }

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), height_ratios=[3, 1], constrained_layout=True)
    for i, (name, title) in enumerate(zip(names, titles, strict=True)):
        edges = np.linspace(*limits[i], 51)
        reference_counts, _ = np.histogram(reference[:, i][np.isfinite(reference[:, i])], bins=edges)
        generated_counts, _ = np.histogram(generated[:, i][np.isfinite(generated[:, i])], bins=edges)
        a = reference_counts / max(reference_counts.sum(), 1)
        b = generated_counts / max(generated_counts.sum(), 1)
        centers = (edges[:-1] + edges[1:]) / 2
        axes[0, i].stairs(a / np.diff(edges), edges, label="Reference test", lw=1.8)
        axes[0, i].stairs(b / np.diff(edges), edges, label="Generated EMA", lw=1.8)
        axes[0, i].set(title=title, ylabel="Density")
        ratio = np.divide(b, a, out=np.full_like(b, np.nan), where=a > 0)
        ratio[reference_counts < 10] = np.nan
        axes[1, i].plot(centers, ratio, marker=".", lw=0.8)
        axes[1, i].axhline(1, color="black", ls="--", lw=0.8)
        axes[1, i].set(xlabel=title, ylabel="Gen / ref", ylim=(0, 2))
        for ax in axes[:, i]:
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("JetNet30 | matched class, global features, and multiplicity")
    save_figure(fig, output_dir / "observables_all")
    plt.close(fig)

    fig, axes = plt.subplots(5, 3, figsize=(13, 13), constrained_layout=True)
    for y in range(5):
        select = labels == y
        for i, (name, title) in enumerate(zip(names, titles, strict=True)):
            ax = axes[y, i]
            edges = np.linspace(*limits[i], 41)
            ax.hist(reference[select, i], bins=edges, density=True, histtype="step", lw=1.5, label="Reference")
            ax.hist(generated[select, i], bins=edges, density=True, histtype="step", lw=1.5, label="Generated")
            if y == 0:
                ax.set_title(title)
            if i == 0:
                ax.set_ylabel(f"Class {y}\nDensity")
            if y == 4:
                ax.set_xlabel(title)
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("JetNet30 observables by event class")
    save_figure(fig, output_dir / "observables_by_class")
    plt.close(fig)
    return summary


def plot_jet_examples(reference, generated, labels, counts, output_dir):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 2, figsize=(8, 16), constrained_layout=True)
    for y in range(5):
        i = int(np.flatnonzero(labels == y)[0])
        n = int(counts[i])
        pair = (reference[i, :n], generated[i, :n])
        limit = max(0.3, np.quantile(np.abs(np.concatenate([a[:, :2] for a in pair])), 0.99) * 1.15)
        for j, (ax, cloud) in enumerate(zip(axes[y], pair, strict=True)):
            pt = np.exp(cloud[:, 2])
            size = 15 + 220 * pt / pt.max()
            ax.scatter(cloud[:, 0], cloud[:, 1], s=size, c=cloud[:, 2], cmap="viridis", alpha=0.78, edgecolor="black", linewidth=0.25)
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel=r"$\Delta\eta$", ylabel=r"$\Delta\phi$", aspect="equal")
            ax.set_title(f"Class {y} | {'Reference' if j == 0 else 'Generated'} | N={n}")
            ax.grid(alpha=0.2)
    fig.suptitle("Matched JetNet30 examples | marker area tracks particle pT")
    save_figure(fig, output_dir / "jet_examples")
    plt.close(fig)


def make_plots(args):
    import matplotlib

    matplotlib.use("Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    training = plot_training(args.history, args.output_dir)
    with h5py.File(args.sample, "r") as source:
        reference = source["reference"][:]
        generated = source["generated"][:]
        labels = source["pid"][:]
        counts = source["counts"][:]
        sample_metadata = {k: v.item() if isinstance(v, np.generic) else v for k, v in source.attrs.items()}
    reference_obs, reference_bad = observables(reference, counts)
    generated_obs, generated_bad = observables(generated, counts)
    physics = plot_distributions(reference_obs, generated_obs, labels, args.output_dir)
    plot_jet_examples(reference, generated, labels, counts, args.output_dir)
    summary = {
        "training": training,
        "sample": sample_metadata,
        "n_jets": len(labels),
        "n_per_class": {str(y): int(np.count_nonzero(labels == y)) for y in range(5)},
        "observable_definition": "retained-particle mass from massless four-vectors built with pt=exp(logpt), relative eta/phi, E=pt*cosh(relative eta); tau_N beta=1 using exclusive-kT axes, FastJet R=0.8; tau21=tau2/tau1, tau32=tau3/tau2",
        "reference_invalid": reference_bad,
        "generated_invalid": generated_bad,
        "observables": physics,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generation = sub.add_parser("generate")
    generation.add_argument("--checkpoint", type=Path, required=True)
    generation.add_argument("--test", type=Path, required=True)
    generation.add_argument("--output", type=Path, required=True)
    generation.add_argument("--per-class", type=int, default=500)
    generation.add_argument("--batch-size", type=int, default=64)
    generation.add_argument("--nsteps", type=int, default=64)
    generation.add_argument("--seed", type=int, default=123)
    plotting = sub.add_parser("plots")
    plotting.add_argument("--history", type=Path, required=True)
    plotting.add_argument("--sample", type=Path, required=True)
    plotting.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate_sample(args)
    else:
        make_plots(args)


if __name__ == "__main__":
    main()
