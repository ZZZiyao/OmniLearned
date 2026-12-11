"""Compare full JetNet30 generator outputs with the matched test sample.

Particle features are read as stored. Jet observables use the retained particles
as massless four-vectors with pT = exp(log pT) and relative eta/phi. N-subjettiness
uses beta=1 and exclusive-kT axes (FastJet R=0.8); R and pT normalization cancel
in tau21 and tau32. The stored log(E) is plotted, but not mixed with relative eta
in four-vector reconstruction because it is measured in the lab frame.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np


ROOT = Path("/pscratch/sd/x/xziyao")
TEST = ROOT / "omnilearned_data/jetnet30/test/test_30.h5"
GENERATED = ROOT / "omnilearned_generation"
OUTPUT = Path("experiment/jetnet30_generation_comparison/outputs")
SAMPLES = {
    "test": ("Test", None, None, None),
    "midpoint100": ("Midpoint 100", "jetnet30_full", "midpoint", 100),
    "midpoint10": ("Midpoint 10", "jetnet30_full_nsteps10", "midpoint", 10),
    "euler100": ("Euler 100", "jetnet30_full_euler100", "euler", 100),
    "euler10": ("Euler 10", "jetnet30_full_euler10", "euler", 10),
}
COLORS = {
    "test": "#161616",
    "midpoint100": "#0072B2",
    "midpoint10": "#E69F00",
    "euler100": "#009E73",
    "euler10": "#D55E00",
}
PARTICLE = (
    ("delta_eta", r"Particle $\Delta\eta$", np.linspace(-0.8, 0.8, 81)),
    ("delta_phi", r"Particle $\Delta\phi$", np.linspace(-0.8, 0.8, 81)),
    ("log_pt", r"Particle $\log p_T$", np.linspace(-2, 7, 91)),
    ("log_energy", r"Particle $\log E$", np.linspace(-2, 7, 91)),
)
JET = (
    ("jet_pt", r"Retained-particle jet $p_T$ [GeV]"),
    ("jet_mass", "Retained-particle jet mass [GeV]"),
    ("jet_width", "Jet width"),
    ("jet_ptd", r"Jet $p_T^D$"),
    ("multiplicity", "Particle multiplicity"),
    ("mass_over_pt", r"Jet mass / $p_T$"),
    ("tau21", r"$\tau_{21}$"),
    ("tau32", r"$\tau_{32}$"),
)


def input_files(key, samples=None):
    samples = SAMPLES if samples is None else samples
    _, folder, _, _ = samples[key]
    if folder is None:
        return [TEST]
    paths = sorted((GENERATED / folder).glob("generated_*_rank*.h5"))
    if len(paths) != 4:
        raise FileNotFoundError(f"Expected four generated rank files in {GENERATED / folder}, found {len(paths)}")
    return paths


def jet_observables(data, counts, jet_def):
    import fastjet

    n = len(data)
    mask = np.arange(data.shape[1])[None, :] < counts[:, None]
    valid = (counts >= 3) & np.isfinite(data).all(axis=(1, 2))
    with np.errstate(over="ignore", invalid="ignore"):
        pt = np.where(mask, np.exp(data[:, :, 2]), 0.0)
        eta, phi = data[:, :, 0], data[:, :, 1]
        px, py, pz, energy = (
            pt * np.cos(phi),
            pt * np.sin(phi),
            pt * np.sinh(eta),
            pt * np.cosh(eta),
        )
        jpx, jpy, jpz, je = (a.sum(axis=1) for a in (px, py, pz, energy))
        jet_pt = np.hypot(jpx, jpy)
        mass2 = je**2 - jpx**2 - jpy**2 - jpz**2
        jet_mass = np.sqrt(np.maximum(mass2, 0.0))
        jet_eta = np.arcsinh(jpz / jet_pt)
        jet_phi = np.arctan2(jpy, jpx)
        dphi = (phi - jet_phi[:, None] + np.pi) % (2 * np.pi) - np.pi
        dr = np.hypot(eta - jet_eta[:, None], dphi)
        sum_pt = pt.sum(axis=1)
        width = (pt * dr).sum(axis=1) / sum_pt
        ptd = np.sqrt((pt**2).sum(axis=1)) / sum_pt
        mass_over_pt = jet_mass / jet_pt
    valid &= np.isfinite(np.column_stack((jet_pt, jet_mass, width, ptd, mass_over_pt))).all(axis=1)
    valid &= mass2 >= -1e-5
    result = np.full((n, len(JET)), np.nan, dtype=np.float32)
    result[:, 4] = counts
    result[valid, 0] = jet_pt[valid]
    result[valid, 1] = jet_mass[valid]
    result[valid, 2] = width[valid]
    result[valid, 3] = ptd[valid]
    result[valid, 5] = mass_over_pt[valid]

    for i in np.flatnonzero(valid):
        count = int(counts[i])
        particles = [
            fastjet.PseudoJet(float(a), float(b), float(c), float(d))
            for a, b, c, d in zip(px[i, :count], py[i, :count], pz[i, :count], energy[i, :count], strict=True)
        ]
        sequence = fastjet.ClusterSequence(particles, jet_def)
        taus = []
        for n_axes in (1, 2, 3):
            axes = sequence.exclusive_jets(n_axes)
            axis_eta = np.asarray([axis.eta() for axis in axes])
            axis_phi = np.asarray([axis.phi() for axis in axes])
            delta_phi = (phi[i, :count, None] - axis_phi[None, :] + np.pi) % (2 * np.pi) - np.pi
            distance = np.hypot(eta[i, :count, None] - axis_eta[None, :], delta_phi)
            taus.append(float(np.sum(pt[i, :count] * distance.min(axis=1)) / sum_pt[i]))
        if taus[0] > 0:
            result[i, 6] = taus[1] / taus[0]
        if taus[1] > 0:
            result[i, 7] = taus[2] / taus[1]
    return result


def process_sample(key, output_dir, events_per_rank, chunk_size, samples=None, smoke_reference="midpoint100"):
    import fastjet

    samples = SAMPLES if samples is None else samples
    label, _, expected_solver, expected_steps = samples[key]
    paths = input_files(key, samples)
    selected_test_rows = None
    if key == "test" and events_per_rank:
        selected = []
        for generated_path in input_files(smoke_reference, samples):
            with h5py.File(generated_path) as generated_file:
                selected.append(generated_file["source_row"][:events_per_rank])
        selected_test_rows = np.sort(np.concatenate(selected).astype(np.int64))
        if np.any(np.diff(selected_test_rows) <= 0):
            raise ValueError("Smoke-test source rows are duplicated or unsorted")
    jet_def = fastjet.JetDefinition(fastjet.kt_algorithm, 0.8)
    counts_per_file = []
    for path in paths:
        with h5py.File(path) as source:
            if expected_solver is not None:
                if source.attrs.get("solver") != expected_solver or source.attrs.get("nsteps") != expected_steps:
                    raise ValueError(f"Unexpected solver or nsteps in {path}")
            if selected_test_rows is not None:
                counts_per_file.append(len(selected_test_rows))
            else:
                counts_per_file.append(min(len(source["data"]), events_per_rank) if events_per_rank else len(source["data"]))
    total = sum(counts_per_file)
    obs = np.full((total, len(JET)), np.nan, np.float32)
    rows = np.empty(total, np.int64)
    labels = np.empty(total, np.int8)
    conditions = np.empty((total, 3), np.float32)
    hist = np.zeros((6, len(PARTICLE), max(len(item[2]) - 1 for item in PARTICLE)), np.int64)
    finite_particle = np.zeros((6, len(PARTICLE)), np.int64)
    in_range_particle = np.zeros((6, len(PARTICLE)), np.int64)
    filled = 0
    for path, limit in zip(paths, counts_per_file, strict=True):
        with h5py.File(path) as source:
            for start in range(0, limit, chunk_size):
                stop = min(start + chunk_size, limit)
                selection = selected_test_rows[start:stop] if selected_test_rows is not None else slice(start, stop)
                data = np.asarray(source["data"][selection], np.float64)
                cond = np.asarray(source["global"][selection], np.float32)
                pid = np.asarray(source["pid"][selection], np.int8)
                nvalid = np.rint(cond[:, -1] * 100).astype(np.int64)
                if np.any((nvalid < 3) | (nvalid > data.shape[1])):
                    raise ValueError(f"Invalid multiplicity in {path} rows {start}:{stop}")
                mask = np.arange(data.shape[1])[None, :] < nvalid[:, None]
                if np.any(data[:, :, 2][~mask] != 0):
                    raise ValueError(f"Nonzero padded log-pT in {path} rows {start}:{stop}")
                if np.any((pid < 0) | (pid > 4)):
                    raise ValueError(f"Unexpected class in {path}")
                end = filled + len(data)
                obs[filled:end] = jet_observables(data, nvalid, jet_def)
                rows[filled:end] = (
                    selected_test_rows[start:stop] if selected_test_rows is not None
                    else np.arange(start, stop) if key == "test"
                    else source["source_row"][start:stop]
                )
                labels[filled:end] = pid
                conditions[filled:end] = cond
                values = data[mask]
                event_labels = np.repeat(pid, nvalid)
                for j, (_, _, edges) in enumerate(PARTICLE):
                    for group in range(6):
                        selected = np.isfinite(values[:, j])
                        if group:
                            selected &= event_labels == group - 1
                        sample = values[selected, j]
                        counts, _ = np.histogram(sample, bins=edges)
                        hist[group, j, : len(counts)] += counts
                        finite_particle[group, j] += len(sample)
                        in_range_particle[group, j] += counts.sum()
                filled = end
        print(f"{key}: {filled}/{total} jets processed", flush=True)
    if filled != total:
        raise AssertionError(f"Filled {filled}, expected {total}")
    cache = output_dir / f"observables_{key}.npz"
    np.savez_compressed(
        cache,
        observables=obs,
        rows=rows,
        labels=labels,
        conditions=conditions,
        particle_hist=hist,
        finite_particle=finite_particle,
        in_range_particle=in_range_particle,
    )
    return key, str(cache), label


def hist_density(values, edges):
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(values, bins=edges)
    total = counts.sum()
    density = counts / (max(total, 1) * np.diff(edges))
    return counts, density, len(values), int(total)


def jet_edges(index, data, class_id=None):
    finite_values = []
    for sample in data.values():
        values = sample["observables"][:, index]
        if class_id is not None:
            values = values[sample["labels"] == class_id]
        finite_values.append(values[np.isfinite(values)])
    pooled = np.concatenate(finite_values)
    if len(pooled) == 0:
        raise ValueError(f"No finite values for {JET[index][0]}")
    if JET[index][0] == "multiplicity":
        return np.arange(2.5, 31.6, 1.0)
    lo, hi = np.quantile(pooled, (0.001, 0.999))
    if JET[index][0] in ("jet_mass", "jet_pt", "jet_width", "jet_ptd", "mass_over_pt", "tau21", "tau32"):
        lo = max(0.0, lo)
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, 81)


def poisson_interval(counts):
    """Central 68.3% Poisson count intervals, including nonzero upper bounds at zero."""
    from scipy.stats import chi2

    counts = np.asarray(counts, dtype=np.float64)
    lower = np.zeros_like(counts)
    positive = counts > 0
    lower[positive] = 0.5 * chi2.ppf(0.15865525393145707, 2 * counts[positive])
    upper = 0.5 * chi2.ppf(0.8413447460685429, 2 * (counts + 1))
    return lower, upper


def plot_one(name, title, edges, counts, output_dir, samples=None, colors=None, show_errors=False, wide=False):
    import matplotlib.pyplot as plt

    samples = SAMPLES if samples is None else samples
    colors = COLORS if colors is None else colors
    if wide:
        fig, (top, bottom) = plt.subplots(
            1, 2, figsize=(14, 6.2),
            gridspec_kw={"width_ratios": [2, 1]}, constrained_layout=True,
        )
    else:
        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(7.2, 5.6), sharex=True,
            height_ratios=(3, 1), constrained_layout=True,
        )
    widths = np.diff(edges)
    reference = counts["test"]
    centers = (edges[:-1] + edges[1:]) / 2
    copied_multiplicity = name.startswith("multiplicity")
    if show_errors:
        reference_lower, reference_upper = poisson_interval(reference)
        reference_total = max(reference.sum(), 1)
    for key, values in counts.items():
        total = max(values.sum(), 1)
        density = values / total / widths
        top.stairs(density, edges, label=samples[key][0], color=colors[key], lw=2 if key == "test" else 1.35)
        if show_errors:
            lower, upper = poisson_interval(values)
            top.fill_between(
                centers, lower / total / widths, upper / total / widths,
                step="mid", color=colors[key], alpha=0.16 if key == "test" else 0.11,
                linewidth=0,
            )
        if key != "test":
            if copied_multiplicity and not np.array_equal(values, reference):
                raise ValueError(f"Multiplicity differs from the matched test sample for {key}")
            ratio = np.divide(
                values / total,
                reference / max(reference.sum(), 1),
                out=np.full(len(values), np.nan),
                where=reference >= 20,
            )
            bottom.plot(centers, ratio, color=colors[key], lw=1.1)
            if show_errors and not copied_multiplicity:
                valid = reference >= 20
                ratio_lower = np.divide(
                    lower / total, reference_upper / reference_total,
                    out=np.full(len(values), np.nan), where=valid,
                )
                ratio_upper = np.divide(
                    upper / total, reference_lower / reference_total,
                    out=np.full(len(values), np.nan), where=valid & (reference_lower > 0),
                )
                bottom.fill_between(
                    centers, ratio_lower, ratio_upper,
                    step="mid", color=colors[key], alpha=0.15, linewidth=0,
                )
    top.set(ylabel="Density", title=title)
    if wide:
        top.set(xlabel=title)
    bottom.axhline(1, color="#555555", lw=0.9, ls="--")
    bottom.set(xlabel=title, ylabel="Gen / test", ylim=(0, 2.5))
    for axis in (top, bottom):
        axis.grid(alpha=0.18)
    top.legend(fontsize=10 if wide else 8, ncol=2)
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_grid(items, ncols, title, output_file, figsize=None, samples=None, colors=None):
    import matplotlib.pyplot as plt

    samples = SAMPLES if samples is None else samples
    colors = COLORS if colors is None else colors
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=figsize or (5 * ncols, 3.6 * nrows),
        constrained_layout=True,
    )
    axes = np.asarray(axes).reshape(-1)
    for axis, (label, edges, counts) in zip(axes, items, strict=False):
        for key, values in counts.items():
            axis.stairs(values / max(values.sum(), 1) / np.diff(edges), edges, color=colors[key], lw=1.8 if key == "test" else 1.1, label=samples[key][0])
        axis.set(title=label, ylabel="Density")
        axis.grid(alpha=0.18)
    for axis in axes[len(items):]:
        axis.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(samples), fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(output_file.with_suffix(f".{suffix}"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_comparison(args, samples=None, colors=None, smoke_reference="midpoint100", show_errors=False):
    import matplotlib

    matplotlib.use("Agg")
    samples = SAMPLES if samples is None else samples
    colors = COLORS if colors is None else colors
    if args.events_per_rank < 0 or args.chunk_size < 1 or not 1 <= args.workers <= len(samples):
        raise ValueError("Invalid events-per-rank, chunk-size, or workers")
    if "test" not in samples or smoke_reference not in samples:
        raise ValueError("Samples must contain test and the smoke reference")
    if set(colors) != set(samples):
        raise ValueError("Colors must cover exactly the samples")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    keys = list(samples)
    if args.reuse_cache:
        results = [(key, str(args.output_dir / f"observables_{key}.npz"), samples[key][0]) for key in keys]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(
                process_sample,
                keys,
                [args.output_dir] * len(keys),
                [args.events_per_rank] * len(keys),
                [args.chunk_size] * len(keys),
                [samples] * len(keys),
                [smoke_reference] * len(keys),
            ))
    data = {}
    for key, cache, _ in results:
        with np.load(cache) as saved:
            data[key] = {name: saved[name] for name in saved.files}
    reference = data["test"]
    expected_rows = np.sort(reference["rows"])
    for key in keys[1:]:
        current = data[key]
        order = np.argsort(current["rows"])
        if not np.array_equal(current["rows"][order], expected_rows):
            raise ValueError(f"{key} does not cover the same test rows")
        if not np.array_equal(current["labels"][order], reference["labels"]):
            raise ValueError(f"{key} class labels differ from matched test rows")
        if not np.allclose(current["conditions"][order], reference["conditions"], rtol=0, atol=1e-6):
            raise ValueError(f"{key} global conditions differ from matched test rows")

    plots = args.output_dir / "plots"
    plots.mkdir(exist_ok=True)
    grouped = {"particle": [], "jet": [], "subjettiness": []}
    ranges = {}
    for j, (name, title, edges) in enumerate(PARTICLE):
        counts = {key: data[key]["particle_hist"][0, j, : len(edges) - 1] for key in keys}
        plot_one(name, title, edges, counts, plots, samples, colors, show_errors)
        grouped["particle"].append((title, edges, counts))
        ranges[name] = [float(edges[0]), float(edges[-1])]
    for j, (name, title) in enumerate(JET):
        edges = jet_edges(j, data)
        counts = {key: hist_density(data[key]["observables"][:, j], edges)[0] for key in keys}
        plot_one(name, title, edges, counts, plots, samples, colors, show_errors)
        grouped["subjettiness" if name.startswith("tau") else "jet"].append((title, edges, counts))
        ranges[name] = [float(edges[0]), float(edges[-1])]
    for group, items in grouped.items():
        plot_grid(
            items, 2 if group != "jet" else 3,
            f"JetNet30 {group}: test and generated", plots / f"all_{group}",
            figsize=(14, 6.2) if group == "particle" else None,
            samples=samples, colors=colors,
        )

    class_ranges = {}
    for class_id in range(5):
        class_plots = plots / f"class_{class_id}"
        class_plots.mkdir(exist_ok=True)
        class_grouped = {"particle": [], "jet": [], "subjettiness": []}
        class_ranges[str(class_id)] = {}
        for j, (name, title, edges) in enumerate(PARTICLE):
            counts = {key: data[key]["particle_hist"][class_id + 1, j, : len(edges) - 1] for key in keys}
            plot_one(name, f"Class {class_id}: {title}", edges, counts, class_plots, samples, colors, show_errors)
            class_grouped["particle"].append((title, edges, counts))
            class_ranges[str(class_id)][name] = [float(edges[0]), float(edges[-1])]
        for j, (name, title) in enumerate(JET):
            edges = jet_edges(j, data, class_id)
            counts = {
                key: hist_density(data[key]["observables"][data[key]["labels"] == class_id, j], edges)[0]
                for key in keys
            }
            plot_one(name, f"Class {class_id}: {title}", edges, counts, class_plots, samples, colors, show_errors)
            class_grouped["subjettiness" if name.startswith("tau") else "jet"].append((title, edges, counts))
            class_ranges[str(class_id)][name] = [float(edges[0]), float(edges[-1])]
        for group, items in class_grouped.items():
            plot_grid(
                items, 2 if group != "jet" else 3,
                f"JetNet30 class {class_id} {group}: test and generated", class_plots / f"all_{group}",
                figsize=(14, 6.2) if group == "particle" else None,
                samples=samples, colors=colors,
            )

    summary = {
        "n_test_jets": int(len(reference["rows"])),
        "samples": {},
        "particle_feature_order": [item[0] for item in PARTICLE],
        "jet_observable_order": [item[0] for item in JET],
        "plot_ranges": ranges,
        "class_plot_ranges": class_ranges,
        "tau_definition": "beta=1; exclusive-kt axes, FastJet R=0.8; tau21=tau2/tau1; tau32=tau3/tau2",
        "four_vector_definition": "massless particles, pT=exp(log pT), relative eta and phi; stored log(E) is plotted only",
        "global_conditions": "Copied from the matched test event by native evaluate; not a generated observable",
        "error_bands": "Individual plots: central 68.3% Poisson count intervals; ratio bounds combine generated and test count intervals" if show_errors else None,
    }
    for key in keys:
        sample = data[key]
        obs = sample["observables"]
        summary["samples"][key] = {
            "label": samples[key][0],
            "input_folder": samples[key][1],
            "solver": samples[key][2],
            "nsteps": samples[key][3],
            "events": int(len(sample["rows"])),
            "classes": {str(i): int(np.sum(sample["labels"] == i)) for i in range(5)},
            "jet_invalid": {name: int(np.sum(~np.isfinite(obs[:, j]))) for j, (name, _) in enumerate(JET)},
            "particle_out_of_range": {
                name: int(sample["finite_particle"][0, j] - sample["in_range_particle"][0, j])
                for j, (name, _, _) in enumerate(PARTICLE)
            },
        }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Comparison complete: {args.output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--events-per-rank", type=int, default=0, help="0 processes the full test set; positive values are for smoke tests")
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reuse-cache", action="store_true", help="Replot from existing validated observable caches")
    run_comparison(parser.parse_args())


if __name__ == "__main__":
    main()
