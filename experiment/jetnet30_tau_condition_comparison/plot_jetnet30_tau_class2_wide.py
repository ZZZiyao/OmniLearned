"""Class-2 density and ratio panels matching the model comparison report."""

import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
from plot_jetnet30_generated import JET, PARTICLE, jet_edges, plot_one
from plot_jetnet30_tau_comparison import COLORS, OUTPUT, SAMPLES


def main() -> None:
    matplotlib.use("Agg")
    caches = {}
    for key in SAMPLES:
        with np.load(OUTPUT / f"observables_{key}.npz") as saved:
            caches[key] = {name: saved[name] for name in saved.files}
    output = OUTPUT / "plots/class_2/errors"
    output.mkdir(parents=True, exist_ok=True)
    for index, (name, title, edges) in enumerate(PARTICLE):
        counts = {
            key: caches[key]["particle_hist"][3, index, : len(edges) - 1]
            for key in SAMPLES
        }
        plot_one(
            f"{name}_wide", f"Class 2: {title}", edges, counts, output,
            SAMPLES, COLORS, show_errors=True, wide=True,
        )
    for index, (name, title) in enumerate(JET):
        edges = jet_edges(index, caches, class_id=2)
        counts = {}
        for key in SAMPLES:
            sample = caches[key]
            values = sample["observables"][sample["labels"] == 2, index]
            counts[key] = np.histogram(values[np.isfinite(values)], bins=edges)[0]
        plot_one(
            f"{name}_wide", f"Class 2: {title}", edges, counts, output,
            SAMPLES, COLORS, show_errors=True, wide=True,
        )
    print(f"Wrote {len(PARTICLE) + len(JET)} wide plots to {output}", flush=True)


if __name__ == "__main__":
    main()
