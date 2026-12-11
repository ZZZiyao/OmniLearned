"""Make a matched, slide-sized PDF of JetNet30 tau-ablation generation quality.

The six band comparisons use exactly the selected test rows. Four generated
models are compared with the same test jets in each panel: B0, the matching
band model, R1/3, and W2. Jet observables use the established FastJet method.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiment" / "jetnet30_generation_comparison"))
from plot_jetnet30_generated import JET, PARTICLE, jet_observables  # noqa: E402

TEST = Path("/pscratch/sd/x/xziyao/omnilearned_data_tau/jetnet30/test/test_30.h5")
GEN = Path("/pscratch/sd/x/xziyao/omnilearned_generation")
ABLATION = GEN / "jetnet30_tau_condition_ablation_midpoint10"
OLD_CACHE = ROOT / "experiment" / "jetnet30_tau_condition_comparison" / "outputs"
OUT = HERE / "outputs" / "quality"
PDF = HERE / "jetnet30_tau_ablation_generation_quality.pdf"
CASES = (
    "tau32_low", "tau32_middle", "tau32_high",
    "tau21_low", "tau21_middle", "tau21_high",
)
MODELS = ("test", "B0", "band", "R1/3", "W2")
FULL = ("test", "B0", "R1/3", "W2")
CLASSES = {
    0: "gluon", 1: "light quark", 2: "top quark", 3: "W boson", 4: "Z boson",
}
COLORS = {
    "test": "#202020", "B0": "#0072B2", "band": "#D55E00",
    "R1/3": "#CC79A7", "W2": "#009E73",
}
DISPLAY = {"test": "Test", "B0": "B0", "band": "Band", "R1/3": "R1/3", "W2": "W2"}
TABLE_FEATURE_LABELS = {
    "delta_eta": r"$\Delta\eta_i$",
    "delta_phi": r"$\Delta\phi_i$",
    "log_pt": r"$\log p_{T,i}$",
    "log_energy": r"$\log E_i$",
    "jet_pt": r"$p_{T,\mathrm{jet}}$",
    "jet_mass": r"$m_{\mathrm{jet}}$",
    "jet_width": r"$\mathrm{width}_{\mathrm{jet}}$",
    "jet_ptd": r"$p_T^D$",
    "mass_over_pt": r"$m_{\mathrm{jet}}/p_{T,\mathrm{jet}}$",
}
FEATURES = [
    (name, title, "particle", i) for i, (name, title, _) in enumerate(PARTICLE)
] + [
    (name, title, "jet", i) for i, (name, title) in enumerate(JET)
]


@lru_cache(maxsize=1)
def selection_rows() -> dict[str, np.ndarray]:
    rows = {
        case: np.load(HERE / "outputs" / "selections" / case / "test.npy", allow_pickle=False).astype(np.int64)
        for case in CASES
    }
    with h5py.File(TEST) as test:
        total = len(test["data"])
    for axis in ("tau21", "tau32"):
        parts = [rows[f"{axis}_{band}"] for band in ("low", "middle", "high")]
        if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(total)):
            raise ValueError(f"{axis} bands do not partition the full test set")
    return rows


def source_paths(sample: str) -> list[Path]:
    if sample == "test":
        return [TEST]
    folder_name = {"R1/3": "random_third", "W2": "cond_mlp_x2"}.get(sample, sample)
    folder = GEN / "jetnet30_full_tau_nsteps10" if sample == "B0" else ABLATION / folder_name
    paths = sorted(folder.glob("generated_*_rank*.h5"))
    expected = 1 if sample in CASES else 4
    if len(paths) != expected:
        raise FileNotFoundError(f"Expected {expected} generated files in {folder}; found {len(paths)}")
    return paths


def cache_name(sample: str) -> str:
    return {"R1/3": "random_third", "W2": "cond_mlp_x2"}.get(sample, sample)


def source_signature(paths: list[Path], old_cache: Path | None) -> dict:
    files = [*paths, *([old_cache] if old_cache is not None else [])]
    return {
        str(path): {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in files
    }


def process_sample(sample: str, chunk_size: int, rebuild: bool = False) -> str:
    import fastjet

    rows_by_case = selection_rows()
    with h5py.File(TEST) as test:
        total = len(test["data"])
    band_maps = {case: np.zeros(total, dtype=bool) for case in CASES}
    for case, rows in rows_by_case.items():
        band_maps[case][rows] = True

    paths = source_paths(sample)
    old_cache = (
        OLD_CACHE / f"observables_{'test' if sample == 'test' else 'tau'}.npz"
        if sample in ("test", "B0") else None
    )
    signature = source_signature(paths, old_cache)
    cache = OUT / f"observables_{cache_name(sample)}.npz"
    metadata = OUT / f"observables_{cache_name(sample)}.json"
    if not rebuild and cache.exists() and metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved.get("signature") == signature and saved.get("version") == 1:
            print(f"{sample}: reusing validated cache", flush=True)
            return sample

    expected_rows = rows_by_case[sample] if sample in CASES else np.arange(total, dtype=np.int64)
    n_events = len(expected_rows)
    observables = np.full((n_events, len(JET)), np.nan, dtype=np.float32)
    labels = np.empty(n_events, dtype=np.int8)
    rows_out = np.empty(n_events, dtype=np.int64)
    max_bins = max(len(edges) - 1 for _, _, edges in PARTICLE)
    particle_hist = np.zeros((len(CASES), 5, len(PARTICLE), max_bins), dtype=np.int64)
    finite_particle = np.zeros((len(CASES), 5, len(PARTICLE)), dtype=np.int64)
    in_range_particle = np.zeros_like(finite_particle)
    jet_def = fastjet.JetDefinition(fastjet.kt_algorithm, 0.8)
    targets = (sample,) if sample in CASES else CASES
    filled = 0
    for path in paths:
        with h5py.File(path) as source:
            if sample != "test" and (source.attrs.get("nsteps") != 10 or source.attrs.get("solver") != "midpoint"):
                raise ValueError(f"Unexpected sampler in {path}")
            for start in range(0, len(source["data"]), chunk_size):
                stop = min(start + chunk_size, len(source["data"]))
                data = np.asarray(source["data"][start:stop], dtype=np.float64)
                conditions = np.asarray(source["global"][start:stop], dtype=np.float32)
                current_rows = (
                    np.arange(start, stop, dtype=np.int64) if sample == "test"
                    else np.asarray(source["source_row"][start:stop], dtype=np.int64).reshape(-1)
                )
                current_labels = np.asarray(source["pid"][start:stop], dtype=np.int8).reshape(-1)
                if conditions.shape != (len(data), 5) or len(current_labels) != len(data):
                    raise ValueError(f"Wrong conditions or labels in {path}")
                counts = np.rint(conditions[:, 4] * 100).astype(np.int64)
                if np.any((counts < 3) | (counts > data.shape[1])):
                    raise ValueError(f"Invalid particle counts in {path}")
                end = filled + len(data)
                if end > n_events:
                    raise ValueError(f"Too many events in {path}")
                if old_cache is None:
                    observables[filled:end] = jet_observables(data, counts, jet_def)
                labels[filled:end] = current_labels
                rows_out[filled:end] = current_rows
                for case in targets:
                    in_band = band_maps[case][current_rows]
                    case_idx = CASES.index(case)
                    for cls in range(5):
                        chosen = in_band & (current_labels == cls)
                        if not chosen.any():
                            continue
                        selected_data = data[chosen]
                        selected_counts = counts[chosen]
                        mask = np.arange(data.shape[1])[None, :] < selected_counts[:, None]
                        values = selected_data[mask]
                        for j, (_, _, edges) in enumerate(PARTICLE):
                            finite = values[:, j][np.isfinite(values[:, j])]
                            hist, _ = np.histogram(finite, bins=edges)
                            particle_hist[case_idx, cls, j, : len(hist)] += hist
                            finite_particle[case_idx, cls, j] += len(finite)
                            in_range_particle[case_idx, cls, j] += int(hist.sum())
                filled = end
        print(f"{sample}: {filled:,}/{n_events:,} jets", flush=True)
    if filled != n_events or not np.array_equal(rows_out, expected_rows):
        raise ValueError(f"{sample} source rows are incomplete or out of order")
    if old_cache is not None:
        with np.load(old_cache) as old:
            if not np.array_equal(old["rows"], rows_out) or not np.array_equal(old["labels"], labels):
                raise ValueError(f"Old {sample} observable cache does not match this test view")
            observables[:] = old["observables"]
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, observables=observables, rows=rows_out, labels=labels,
            particle_hist=particle_hist, finite_particle=finite_particle,
            in_range_particle=in_range_particle,
        )
    temporary.replace(cache)
    metadata.write_text(json.dumps({"version": 1, "sample": sample, "signature": signature}, indent=2) + "\n")
    print(f"{sample}: saved {cache}", flush=True)
    return sample


def load_caches() -> dict[str, dict[str, np.ndarray]]:
    samples = [*FULL, *CASES]
    data = {}
    for sample in samples:
        with np.load(OUT / f"observables_{cache_name(sample)}.npz") as saved:
            data[sample] = {name: saved[name] for name in saved.files}
    return data


def poisson_interval(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.stats import chi2

    counts = np.asarray(counts, dtype=np.float64)
    lower = np.zeros_like(counts)
    positive = counts > 0
    lower[positive] = 0.5 * chi2.ppf(0.15865525393145707, 2 * counts[positive])
    upper = 0.5 * chi2.ppf(0.8413447460685429, 2 * (counts + 1))
    return lower, upper


def feature_edges(name: str, kind: str, index: int, values: dict[str, np.ndarray]) -> np.ndarray:
    if kind == "particle":
        return PARTICLE[index][2]
    if name == "multiplicity":
        return np.arange(2.5, 31.6, 1.0)
    pooled = np.concatenate([v[np.isfinite(v)] for v in values.values()])
    if len(pooled) == 0:
        raise ValueError(f"No finite values for {name}")
    lo, hi = np.quantile(pooled, (0.001, 0.999))
    lo = max(float(lo), 0.0)
    hi = float(hi) if hi > lo else lo + 1.0
    return np.linspace(lo, hi, 61)


def matched_counts(
    data: dict[str, dict[str, np.ndarray]], case: str, cls: int,
    name: str, kind: str, index: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    selected = selection_rows()[case]
    values = {}
    if kind == "jet":
        for model in MODELS:
            sample = case if model == "band" else model
            obs = data[sample]["observables"]
            labels = data[sample]["labels"]
            rows = selected if model != "band" else np.arange(len(selected))
            values[model] = obs[rows, index][labels[rows] == cls]
    edges = feature_edges(name, kind, index, values)
    counts = {}
    for model in MODELS:
        sample = case if model == "band" else model
        if kind == "particle":
            counts[model] = data[sample]["particle_hist"][CASES.index(case), cls, index, : len(edges) - 1]
        else:
            counts[model], _ = np.histogram(values[model][np.isfinite(values[model])], bins=edges)
    return edges, counts


def chi2_per_ndf(reference: np.ndarray, generated: np.ndarray) -> float:
    a, b = reference.astype(np.float64), generated.astype(np.float64)
    if a.sum() == 0 or b.sum() == 0:
        return float("nan")
    pooled = a + b
    active = pooled > 0
    if active.sum() < 2:
        return float("nan")
    p = pooled[active] / pooled[active].sum()
    ea, eb = a.sum() * p, b.sum() * p
    return float(((a[active] - ea) ** 2 / ea + (b[active] - eb) ** 2 / eb).sum() / (active.sum() - 1))


def draw_histogram(
    top, ratio, edges: np.ndarray, counts: dict[str, np.ndarray],
    title: str, small: bool, x_label: str | None = None,
) -> dict[str, float]:
    widths = np.diff(edges)
    centers = (edges[:-1] + edges[1:]) / 2
    ref = counts["test"]
    ref_total = max(int(ref.sum()), 1)
    ref_low, ref_high = poisson_interval(ref)
    scores = {}
    ratio_values = []
    for model in MODELS:
        hist = counts[model]
        total = max(int(hist.sum()), 1)
        color = COLORS[model]
        density = hist / total / widths
        top.stairs(density, edges, color=color, lw=1.8 if model == "test" else 1.1 if small else 1.5, label=DISPLAY[model])
        low, high = poisson_interval(hist)
        top.fill_between(centers, low / total / widths, high / total / widths,
                         step="mid", color=color, alpha=0.14 if model == "test" else 0.07, linewidth=0)
        if model == "test":
            continue
        scores[model] = chi2_per_ndf(ref, hist)
        valid = ref >= 20
        norm = np.divide(hist / total, ref / ref_total,
                         out=np.full(len(hist), np.nan), where=valid)
        ratio_values.extend(norm[np.isfinite(norm)])
        ratio.plot(centers, norm, color=color, lw=1 if small else 1.3)
        lower = np.divide(low / total, ref_high / ref_total,
                          out=np.full(len(hist), np.nan), where=valid)
        upper = np.divide(high / total, ref_low / ref_total,
                          out=np.full(len(hist), np.nan), where=valid & (ref_low > 0))
        ratio.fill_between(centers, lower, upper, step="mid", color=color, alpha=0.09, linewidth=0)
    top.set_title(title, fontsize=10 if small else 17, loc="left")
    top.set_ylabel("Density", fontsize=8 if small else 11)
    top.grid(alpha=0.15)
    top.tick_params(labelsize=7 if small else 10)
    ratio.axhline(1, color="#555555", lw=0.8, ls="--")
    ratio_ceiling = max(2.5, min(12.0, 1.10 * float(max(ratio_values)))) if ratio_values else 2.5
    ratio.set_ylim(0, ratio_ceiling)
    ratio.set_xlim(edges[0], edges[-1])
    ratio.set_ylabel("Gen/Test", fontsize=7 if small else 10)
    ratio.set_xlabel(x_label or title, fontsize=7 if small else 11)
    ratio.grid(alpha=0.15)
    ratio.tick_params(labelsize=7 if small else 10)
    return scores


def residual_values(
    data: dict[str, dict[str, np.ndarray]], case: str, cls: int,
    conditions: np.ndarray,
) -> dict[str, np.ndarray]:
    selected = selection_rows()[case]
    axis = case.split("_", 1)[0]
    cond_col, obs_col = (2, 6) if axis == "tau21" else (3, 7)
    wanted = conditions[selected, cond_col]
    out = {}
    for model in MODELS[1:]:
        sample = case if model == "band" else model
        rows = np.arange(len(selected)) if model == "band" else selected
        labels = data[sample]["labels"][rows]
        observed = data[sample]["observables"][rows, obs_col]
        values = observed[labels == cls] - wanted[labels == cls]
        out[model] = values[np.isfinite(values)]
    return out


def draw_residual(ax, values: dict[str, np.ndarray], title: str, small: bool) -> dict[str, tuple[float, float]]:
    pooled = np.concatenate(list(values.values()))
    extent = max(float(np.quantile(np.abs(pooled), 0.995)), 0.05)
    edges = np.linspace(-extent, extent, 61)
    centers = (edges[:-1] + edges[1:]) / 2
    stats = {}
    for model, sample in values.items():
        hist, _ = np.histogram(sample, bins=edges)
        total = max(int(hist.sum()), 1)
        widths = np.diff(edges)
        low, high = poisson_interval(hist)
        ax.stairs(hist / total / widths, edges, color=COLORS[model],
                  lw=1.2 if small else 1.7, label=DISPLAY[model])
        ax.fill_between(centers, low / total / widths, high / total / widths,
                        step="mid", color=COLORS[model], alpha=0.09, linewidth=0)
        stats[model] = (float(np.median(np.abs(sample))), float(np.median(sample)))
    ax.axvline(0, color="#333333", lw=1, ls="--")
    ax.set(title=title, xlabel=r"Generated $\tau$ − requested $\tau$", ylabel="Density")
    ax.tick_params(labelsize=8 if small else 11)
    ax.grid(alpha=0.15)
    return stats


def make_full_slide_deck(data: dict[str, dict[str, np.ndarray]], pdf_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    rows_by_case = selection_rows()
    for case, rows in rows_by_case.items():
        for model in FULL:
            if not np.array_equal(data[model]["rows"], np.arange(len(data[model]["rows"]))):
                raise ValueError(f"Full {model} cache is not in source-row order")
            if len(data[model]["rows"]) != 264002:
                raise ValueError(f"Full {model} cache is incomplete")
        if not np.array_equal(data[case]["rows"], rows):
            raise ValueError(f"Band cache {case} differs from selection")
        for model in MODELS[1:]:
            sample = case if model == "band" else model
            current = data[sample]
            indices = np.arange(len(rows)) if model == "band" else rows
            if not np.array_equal(current["labels"][indices], data["test"]["labels"][rows]):
                raise ValueError(f"Class labels differ for {case}/{model}")

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = pdf_path.with_suffix(".tmp.pdf")
    with PdfPages(temporary) as pdf:
        fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
        fig.patches.append(plt.Rectangle((0, 0.93), 1, 0.07, transform=fig.transFigure, color="#1F3A5F"))
        fig.text(0.07, 0.80, "JetNet30 tau-condition ablation", fontsize=28, weight="bold", color="#1F3A5F")
        fig.text(0.07, 0.70, "Generation quality: test vs B0, band, R1/3 and W2", fontsize=18)
        fig.text(0.07, 0.57, "Six tau bands  |  Five jet classes  |  10-step midpoint  |  EMA weights", fontsize=14)
        fig.text(0.07, 0.39, "Each band uses the same held-out test rows for every model.\n"
                 "Top quark gets one feature per slide; other classes share a four-panel slide.", fontsize=13, linespacing=1.7)
        fig.text(0.07, 0.10, "All histogram bands show approximate 68.3% counting intervals.", fontsize=10, color="#555555")
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
        fig.suptitle("Reading the comparison", fontsize=23, weight="bold", y=0.91)
        lines = [
            "Black = matched test jets; blue = B0; orange = matching band model; purple = R1/3; green = W2.",
            "Top: normalized feature density. Bottom/right: generated / test bin fraction; dashed line = 1; ratio axes adapt up to 12.",
            "Shading: central 68.3% Poisson counting intervals. Ratio is drawn where the test bin has at least 20 entries.",
            "All jet observables are reconstructed from generated particles; tau uses beta=1, exclusive-kT axes, R=0.8.",
            "Multiplicity is supplied as a condition and copied into generation; its agreement is an integrity check.",
            "Particle histogram bands are descriptive: particles within one jet are correlated.",
            "Chi-square/ndf below top plots is a descriptive shape score, not a significance test.",
        ]
        for i, line in enumerate(lines):
            fig.text(0.07, 0.78 - i * 0.105, f"{i + 1}.  {line}", fontsize=12, va="top")
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
        fig.suptitle("Contents", fontsize=24, weight="bold", y=0.91)
        for i, case in enumerate(CASES):
            axis, band = case.split("_", 1)
            page = 4 + 27 * i
            fig.text(0.13, 0.78 - i * 0.105, f"{i + 1}.  {axis.upper()} / {band.capitalize()}", fontsize=17)
            fig.text(0.88, 0.78 - i * 0.105, str(page), fontsize=17, ha="right", color="#1F3A5F")
        fig.text(0.13, 0.08, "Each section: 12 top pages, 12 four-class pages, and 2 tau-error pages.", fontsize=11, color="#555555")
        pdf.savefig(fig)
        plt.close(fig)

        with h5py.File(TEST) as test:
            test_conditions = np.asarray(test["global"][:], dtype=np.float32)

        slide_no = 4
        for case in CASES:
            rows = rows_by_case[case]
            axis, band = case.split("_", 1)
            counts = np.bincount(data["test"]["labels"][rows], minlength=5)
            fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
            fig.patches.append(plt.Rectangle((0, 0.93), 1, 0.07, transform=fig.transFigure, color="#1F3A5F"))
            fig.text(0.07, 0.77, f"{axis.upper()}  /  {band.upper()} band", fontsize=29, weight="bold", color="#1F3A5F")
            fig.text(0.07, 0.65, f"{len(rows):,} matched test jets", fontsize=19)
            fig.text(0.07, 0.50, "Class counts: " + "  |  ".join(f"{CLASSES[k]} {counts[k]:,}" for k in range(5)), fontsize=11)
            fig.text(0.07, 0.34, "The band model is evaluated only within its training tau interval.\n"
                     "B0, R1/3 and W2 are filtered to these exact source rows.", fontsize=14, linespacing=1.6)
            fig.text(0.07, 0.10, f"Section {CASES.index(case) + 1} of 6", fontsize=11, color="#777777")
            pdf.savefig(fig)
            plt.close(fig)
            slide_no += 1

            for name, title, kind, index in FEATURES:
                edges, counts_by_model = matched_counts(data, case, 2, name, kind, index)
                fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
                fig.suptitle(f"Top quark  |  {axis} {band}  |  {title}", fontsize=20, weight="bold", y=0.95)
                grid = fig.add_gridspec(1, 2, width_ratios=(1.85, 1), left=0.07, right=0.97,
                                        top=0.84, bottom=0.24, wspace=0.13)
                top = fig.add_subplot(grid[0, 0])
                ratio = fig.add_subplot(grid[0, 1])
                scores = draw_histogram(top, ratio, edges, counts_by_model, title, small=False)
                handles, labels = top.get_legend_handles_labels()
                fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.12), ncol=5, frameon=False, fontsize=11)
                score_text = "  |  ".join(f"{DISPLAY[m]}: {scores[m]:.2f}" for m in MODELS[1:])
                note = "Multiplicity is copied from the test condition." if name == "multiplicity" else f"Descriptive $\\chi^2$/ndf: {score_text}"
                fig.text(0.07, 0.06, note, fontsize=9, color="#555555")
                fig.text(0.97, 0.03, str(slide_no), ha="right", fontsize=9, color="#888888")
                pdf.savefig(fig)
                plt.close(fig)
                slide_no += 1

            for name, title, kind, index in FEATURES:
                fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
                fig.suptitle(f"Other jet classes  |  {axis} {band}  |  {title}", fontsize=20, weight="bold", y=0.96)
                outer = fig.add_gridspec(2, 2, left=0.065, right=0.98, top=0.88, bottom=0.14,
                                         hspace=0.36, wspace=0.22)
                handles, labels = None, None
                for pos, cls in enumerate((0, 1, 3, 4)):
                    edges, counts_by_model = matched_counts(data, case, cls, name, kind, index)
                    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[pos // 2, pos % 2],
                                                    height_ratios=(3, 1), hspace=0.08)
                    top = fig.add_subplot(inner[0])
                    ratio = fig.add_subplot(inner[1], sharex=top)
                    draw_histogram(top, ratio, edges, counts_by_model, CLASSES[cls], small=True, x_label=title)
                    top.tick_params(labelbottom=False)
                    if handles is None:
                        handles, labels = top.get_legend_handles_labels()
                fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=5, frameon=False, fontsize=10)
                fig.text(0.065, 0.025, "Bands: approximate 68.3% counting intervals; ratio shown for test bins with at least 20 entries.",
                         fontsize=8, color="#666666")
                fig.text(0.97, 0.025, str(slide_no), ha="right", fontsize=9, color="#888888")
                pdf.savefig(fig)
                plt.close(fig)
                slide_no += 1
            axis_label = r"$\tau_{21}$" if axis == "tau21" else r"$\tau_{32}$"
            values = residual_values(data, case, 2, test_conditions)
            fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
            fig.suptitle(f"Top quark  |  {axis} {band}  |  {axis_label} error", fontsize=20, weight="bold", y=0.94)
            ax = fig.add_axes((0.07, 0.19, 0.57, 0.65))
            stats = draw_residual(ax, values, "Top-quark residual", small=False)
            ax.legend(ncol=2, fontsize=10)
            fig.text(0.70, 0.79, "Median absolute error", fontsize=14, weight="bold")
            for i, model in enumerate(MODELS[1:]):
                mae, bias = stats[model]
                fig.text(0.70, 0.70 - i * 0.12, f"{DISPLAY[model]:5s}   {mae:.4f}", fontsize=15, color=COLORS[model])
                fig.text(0.70, 0.655 - i * 0.12, f"median bias {bias:+.4f}", fontsize=10, color="#555555")
            fig.text(0.07, 0.07, "Residual uses the original test tau condition; zero is ideal. Bands show approximate counting intervals.", fontsize=9, color="#555555")
            fig.text(0.97, 0.03, str(slide_no), ha="right", fontsize=9, color="#888888")
            pdf.savefig(fig)
            plt.close(fig)
            slide_no += 1

            fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
            fig.suptitle(f"Other jet classes  |  {axis} {band}  |  {axis_label} error", fontsize=20, weight="bold", y=0.95)
            axes = fig.subplots(2, 2)
            for ax, cls in zip(axes.flat, (0, 1, 3, 4), strict=True):
                draw_residual(ax, residual_values(data, case, cls, test_conditions), CLASSES[cls], small=True)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=4, frameon=False, fontsize=10)
            fig.subplots_adjust(left=0.08, right=0.97, top=0.87, bottom=0.18, hspace=0.45, wspace=0.25)
            fig.text(0.97, 0.025, str(slide_no), ha="right", fontsize=9, color="#888888")
            pdf.savefig(fig)
            plt.close(fig)
            slide_no += 1
            print(f"Rendered {case}: {slide_no - 1} slides so far", flush=True)
    temporary.replace(pdf_path)
    print(f"Saved {pdf_path}: {slide_no - 1} slides", flush=True)


def make_slide_deck(data: dict[str, dict[str, np.ndarray]], pdf_path: Path) -> None:
    """Render a short report: only tau distributions, plus non-tau chi-square tables."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    rows_by_case = selection_rows()
    full_rows = np.arange(len(data["test"]["rows"]))
    for model in FULL:
        if not np.array_equal(data[model]["rows"], full_rows):
            raise ValueError(f"Full {model} cache is incomplete or out of order")
    for case, rows in rows_by_case.items():
        if not np.array_equal(data[case]["rows"], rows):
            raise ValueError(f"Band cache {case} differs from the selected test rows")
        labels = data["test"]["labels"][rows]
        for model in MODELS[1:]:
            sample = case if model == "band" else model
            indices = np.arange(len(rows)) if model == "band" else rows
            if not np.array_equal(data[sample]["labels"][indices], labels):
                raise ValueError(f"Class labels differ for {case}/{model}")

    with h5py.File(TEST) as test:
        test_conditions = np.asarray(test["global"][:], dtype=np.float32)

    # One fixed set of bins per case/class/feature is shared by every model.
    records = []
    summary = {}
    for case in CASES:
        summary[case] = {}
        for name, title, kind, index in FEATURES:
            class_scores = {model: [] for model in MODELS[1:]}
            for cls in range(5):
                _, counts = matched_counts(data, case, cls, name, kind, index)
                for model in MODELS[1:]:
                    score = chi2_per_ndf(counts["test"], counts[model])
                    if not np.isfinite(score):
                        raise ValueError(f"Invalid chi-square for {case}/{cls}/{name}/{model}")
                    class_scores[model].append(score)
                    records.append({
                        "case": case, "class": cls, "feature": name, "kind": kind,
                        "model": model, "chi2_per_ndf": score,
                    })
            summary[case][name] = {
                model: float(np.median(class_scores[model])) for model in MODELS[1:]
            }
            summary[case][name]["band_wins_classes"] = int(np.count_nonzero(
                np.asarray(class_scores["band"]) < np.asarray(class_scores["B0"])
            ))

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "chi2_by_class.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (OUT / "chi2_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "feature", "kind", "B0_median", "band_median", "R1/3_median", "W2_median", "band_wins_classes"))
        for case in CASES:
            for name, _, kind, _ in FEATURES:
                item = summary[case][name]
                writer.writerow((case, name, kind, *(item[model] for model in MODELS[1:]), item["band_wins_classes"]))

    non_tau = [(name, title) for name, title, _, _ in FEATURES
               if name not in ("tau21", "tau32", "multiplicity")]
    temporary = pdf_path.with_suffix(".tmp.pdf")
    with PdfPages(temporary) as pdf:
        fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
        fig.patches.append(plt.Rectangle((0, 0.93), 1, 0.07, transform=fig.transFigure, color="#1F3A5F"))
        fig.text(0.065, 0.84, "JetNet30 tau-condition ablation", fontsize=27, weight="bold", color="#1F3A5F")
        fig.text(0.065, 0.76, r"Only $\tau_{21}$ and $\tau_{32}$ are plotted; other features use descriptive $\chi^2$/ndf.", fontsize=13)

        fig.text(0.065, 0.67, "Compared samples", fontsize=16, weight="bold", color="#1F3A5F")
        model_notes = (
            ("Test", "Held-out real jets; the reference distribution."),
            ("B0", "Original full-range, five-condition model; 200 epochs."),
            ("Band", r"Six models: class-specific low/middle/high thirds of $\tau_{21}$ or $\tau_{32}$."),
            ("R1/3", r"Random training third, stratified by class and joint $\tau$ bands."),
            ("W2", "Full-range model; condition-MLP hidden width 128 to 256."),
        )
        for row, (label, description) in enumerate(model_notes):
            y = 0.60 - row * 0.095
            fig.text(0.065, y, label, fontsize=12, weight="bold", color="#1F3A5F")
            fig.text(0.145, y, description, fontsize=10.5)

        fig.text(0.64, 0.67, "Training and generation", fontsize=16, weight="bold", color="#1F3A5F")
        settings = (
            r"Conditions: $\log p_T$, $\log m$, $\tau_{21}$, $\tau_{32}$, $N/100$",
            "200 epochs | 4 GPUs | batch 64 per GPU",
            r"Learning rate $5\times10^{-5}$ | Lion | cosine schedule",
            "EMA 0.999 | seed 42 | fp32 | small backbone",
            "Generation: EMA weights, 10-step midpoint",
        )
        for row, setting in enumerate(settings):
            fig.text(0.64, 0.60 - row * 0.07, setting, fontsize=10.5)

        fig.text(0.64, 0.21, "Jet classes", fontsize=14, weight="bold", color="#1F3A5F")
        fig.text(0.64, 0.16, "0 gluon  |  1 light quark  |  2 top quark", fontsize=10.5)
        fig.text(0.64, 0.11, "3 W boson  |  4 Z boson", fontsize=10.5)
        fig.text(0.065, 0.055, "Band thresholds come from the training split, separately for each jet class; comparisons use matched test rows.",
                 fontsize=9.5, color="#555555")
        pdf.savefig(fig)
        plt.close(fig)

        for case in CASES:
            axis, band = case.split("_", 1)
            rows = rows_by_case[case]
            for feature in ("tau21", "tau32"):
                feature_index = 6 if feature == "tau21" else 7
                fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
                fig.suptitle(f"{axis.upper()} / {band.upper()} band  |  {feature} distribution  |  {len(rows):,} matched test jets",
                             fontsize=17, weight="bold", y=0.97)
                outer = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.88,
                                         bottom=0.15, wspace=0.25, hspace=0.38)
                legend_handles = legend_labels = None
                for cls in range(5):
                    inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[cls // 3, cls % 3],
                                                    height_ratios=(3, 1), hspace=0.08)
                    top = fig.add_subplot(inner[0])
                    ratio = fig.add_subplot(inner[1], sharex=top)
                    edges, counts = matched_counts(data, case, cls, feature, "jet", feature_index)
                    draw_histogram(top, ratio, edges, counts, CLASSES[cls], small=True,
                                   x_label=feature)
                    top.tick_params(labelbottom=False)
                    if legend_handles is None:
                        legend_handles, legend_labels = top.get_legend_handles_labels()
                info = fig.add_subplot(outer[1, 2])
                info.axis("off")
                info.legend(legend_handles, legend_labels, loc="upper left", ncol=2,
                            frameon=False, fontsize=9, bbox_to_anchor=(0, 1))
                item = summary[case][feature]
                lines = ["Median $\\chi^2$/ndf (5 classes)"] + [
                    f"{DISPLAY[model]:5s}  {item[model]:.2f}" for model in MODELS[1:]
                ]
                if feature == axis:
                    errors = {}
                    for model in MODELS[1:]:
                        errors[model] = float(np.mean([
                            np.median(np.abs(residual_values(data, case, cls, test_conditions)[model]))
                            for cls in range(5)
                        ]))
                    lines += ["", "Target $\\tau$ median |error|", "(mean of 5 class medians)"] + [
                        f"{DISPLAY[model]:5s}  {errors[model]:.3f}" for model in MODELS[1:]
                    ]
                info.text(0.02, 0.54, "\n".join(lines), va="top", fontsize=8.6,
                          linespacing=1.27, family="monospace")
                fig.text(0.055, 0.055, "Top: normalized density. Bottom: generated/test ratio; shaded bands are approximate 68.3% counting intervals.",
                         fontsize=9, color="#555555")
                fig.text(0.985, 0.025, str(2 + CASES.index(case) * 3 + (0 if feature == "tau21" else 1)),
                         ha="right", fontsize=9, color="#888888")
                pdf.savefig(fig)
                plt.close(fig)

            fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
            fig.suptitle(f"{axis.upper()} / {band.upper()} band  |  Other feature shape scores",
                         fontsize=19, weight="bold", y=0.95)
            ax = fig.add_axes((0.065, 0.19, 0.87, 0.66))
            ax.axis("off")
            cell_text = []
            for name, _ in non_tau:
                item = summary[case][name]
                cell_text.append([
                    TABLE_FEATURE_LABELS[name],
                    *(f"{item[model]:.2f}" for model in MODELS[1:]),
                    f"{item['band_wins_classes']}/5",
                ])
            table = ax.table(cellText=cell_text,
                             colLabels=("Feature", "B0", "Band", "R1/3", "W2", "Band wins"),
                             colWidths=(0.28, 0.13, 0.13, 0.13, 0.13, 0.16),
                             cellLoc="center", loc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2.05)
            for column in range(6):
                table[0, column].set_facecolor("#DCE7F1")
                table[0, column].set_text_props(weight="bold")
            for row_index, (name, _) in enumerate(non_tau, 1):
                item = summary[case][name]
                table[row_index, 2].set_facecolor(
                    "#DDF2E3" if item["band"] < item["B0"] else "#F9E0DC"
                )
            fig.text(0.065, 0.105, "Entries: median two-sample $\\chi^2$/ndf over five jet classes; lower is closer to test. Green/red marks Band vs B0.",
                     fontsize=10, color="#444444")
            fig.text(0.065, 0.065, "Same bins and test rows within each class. Multiplicity is copied from the condition and excluded. Full class scores: outputs/quality/chi2_by_class.csv.",
                     fontsize=9, color="#555555")
            fig.text(0.985, 0.025, str(4 + CASES.index(case) * 3), ha="right", fontsize=9, color="#888888")
            pdf.savefig(fig)
            plt.close(fig)
        from plot_tau_mechanisms import append_mechanism_pages

        mechanism_pages = append_mechanism_pages(pdf)
        from plot_original_jet_conditioning import append_original_jet_pages

        original_jet_pages = append_original_jet_pages(pdf, data, rows_by_case, test_conditions)
    temporary.replace(pdf_path)
    print(f"Saved {pdf_path}: {1 + 3 * len(CASES) + mechanism_pages + original_jet_pages} slides", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1 or (args.render_only and args.prepare_only):
        parser.error("Invalid worker/chunk count or incompatible modes")
    if not args.render_only:
        samples = [*FULL, *CASES]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(samples))) as pool:
            list(pool.map(process_sample, samples, [args.chunk_size] * len(samples), [args.rebuild] * len(samples)))
    if not args.prepare_only:
        make_slide_deck(load_caches(), PDF)


if __name__ == "__main__":
    main()
