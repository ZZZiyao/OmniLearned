"""Compare 3-condition and 5-condition tau models, with and without fine-tuning.

The generated HDF5 files are left untouched. Small HDF5 views expose the
three common global fields to the existing comparison plotter, after checking
all five tau conditions against the matched test rows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
import plot_jetnet30_generated as comparison


OUTPUT = Path("experiment/jetnet30_tau_condition_comparison/outputs")
SOURCE_GENERATED = Path("/pscratch/sd/x/xziyao/omnilearned_generation")
TAU_TEST = Path("/pscratch/sd/x/xziyao/omnilearned_data_tau/jetnet30/test/test_30.h5")
SOURCE_FOLDERS = {
    "baseline": "jetnet30_full_nsteps10",
    "baseline_finetune": "jetnet30_full_finetune_nsteps10",
    "tau": "jetnet30_full_tau_nsteps10",
    "tau_finetune": "jetnet30_full_tau_finetune_nsteps10",
}
SAMPLES = {
    "test": ("Test", None, None, None),
    "baseline": ("3 cond. baseline", "baseline", "midpoint", 10),
    "baseline_finetune": ("3 cond. + FT", "baseline_finetune", "midpoint", 10),
    "tau": ("5 cond. + tau", "tau", "midpoint", 10),
    "tau_finetune": ("5 cond. + tau + FT", "tau_finetune", "midpoint", 10),
}
COLORS = {
    "test": "#161616",
    "baseline": "#0072B2",
    "baseline_finetune": "#CC79A7",
    "tau": "#D55E00",
    "tau_finetune": "#009E73",
}


def make_views(output_dir: Path, chunk_size: int) -> Path:
    views = output_dir / "generated_views"
    views.mkdir(parents=True, exist_ok=True)
    with h5py.File(comparison.TEST, "r") as baseline_test, h5py.File(TAU_TEST, "r") as tau_test:
        if len(baseline_test["data"]) != len(tau_test["data"]):
            raise ValueError("Baseline and tau test views have different event counts")
        if tau_test["global"].shape[1] != 5:
            raise ValueError("Tau test global must have five columns")
        for key, folder in SOURCE_FOLDERS.items():
            sources = sorted((SOURCE_GENERATED / folder).glob("generated_*_rank*.h5"))
            if len(sources) != 4:
                raise FileNotFoundError(f"Expected four generated rank files in {folder}")
            destination = views / key
            destination.mkdir(exist_ok=True)
            reference = baseline_test if key.startswith("baseline") else tau_test
            expected_width = 3 if key.startswith("baseline") else 5
            for source_path in sources:
                with h5py.File(source_path, "r") as source:
                    n = len(source["data"])
                    if source["global"].shape != (n, expected_width):
                        raise ValueError(f"Wrong global width in {source_path}")
                    if source.attrs.get("solver") != "midpoint" or source.attrs.get("nsteps") != 10:
                        raise ValueError(f"Wrong sampler in {source_path}")
                    for start in range(0, n, chunk_size):
                        stop = min(start + chunk_size, n)
                        rows = np.asarray(source["source_row"][start:stop], dtype=np.int64)
                        if np.any((rows < 0) | (rows >= len(reference["global"]))):
                            raise ValueError(f"Source row outside test in {source_path}")
                        order = np.argsort(rows)
                        restore = np.argsort(order)
                        selected = rows[order]
                        if np.any(np.diff(selected) == 0):
                            raise ValueError(f"Repeated source row in {source_path}")
                        expected_global = reference["global"][selected][restore]
                        expected_pid = reference["pid"][selected][restore]
                        if not np.allclose(source["global"][start:stop], expected_global, rtol=0, atol=1e-6):
                            raise ValueError(f"Global conditions differ from test in {source_path}")
                        if not np.array_equal(source["pid"][start:stop], expected_pid):
                            raise ValueError(f"Class labels differ from test in {source_path}")
                    view_path = destination / source_path.name
                    with h5py.File(view_path, "w") as view:
                        view.attrs.update(source.attrs)
                        for name in source:
                            if name != "global":
                                view[name] = h5py.ExternalLink(str(source_path.resolve()), name)
                        if expected_width == 3:
                            view["global"] = h5py.ExternalLink(str(source_path.resolve()), "global")
                        else:
                            original = h5py.VirtualSource(
                                str(source_path.resolve()), "global", shape=(n, 5)
                            )
                            layout = h5py.VirtualLayout(shape=(n, 3), dtype="f4")
                            layout[:, :2] = original[:, :2]
                            layout[:, 2] = original[:, 4]
                            view.create_virtual_dataset("global", layout, fillvalue=np.nan)
    return views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--events-per-rank", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()
    if args.events_per_rank < 0 or args.chunk_size < 1:
        parser.error("Events per rank must be nonnegative and chunk size must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.GENERATED = make_views(args.output_dir, args.chunk_size)
    if not args.reuse_cache:
        for key in SAMPLES:
            cache = args.output_dir / f"observables_{key}.npz"
            if args.events_per_rank == 0 and cache.exists():
                continue
            comparison.process_sample(
                key, args.output_dir, args.events_per_rank, args.chunk_size,
                SAMPLES, "baseline",
            )
    # Reuse the existing plot implementation after building matched caches.
    args.workers = 1
    args.reuse_cache = True
    comparison.run_comparison(
        args, samples=SAMPLES, colors=COLORS,
        smoke_reference="baseline", show_errors=True,
    )


if __name__ == "__main__":
    main()
