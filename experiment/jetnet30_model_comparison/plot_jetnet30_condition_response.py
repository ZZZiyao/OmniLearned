"""Plot how fine-tuned class-2 jets respond to matched source conditions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_model_comparison/outputs"
OUTPUT = RESULTS / "plots"
SAMPLES = (
    ("test", "Real test jets", "#161616"),
    ("conditional_finetune", "With global inputs", "#009E73"),
    ("unconditional_finetune", "Without global inputs", "#CC79A7"),
)


def load_sample(name):
    with np.load(RESULTS / f"observables_{name}.npz") as saved:
        return {key: saved[key] for key in ("observables", "rows", "labels", "conditions")}


def main():
    samples = {name: load_sample(name) for name, _, _ in SAMPLES}
    test = samples["test"]
    for name, sample in samples.items():
        for key in ("rows", "labels", "conditions"):
            if not np.array_equal(test[key], sample[key]):
                raise ValueError(f"{name} does not match test {key}")

    selected = test["labels"] == 2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    panels = (
        (0, 0, r"Input jet $p_T$ [GeV]", r"Jet $p_T$ from particles [GeV]"),
        (1, 1, "Input jet mass [GeV]", "Jet mass from particles [GeV]"),
    )
    for ax, (condition_column, observable_column, xlabel, ylabel) in zip(axes, panels):
        # The first two stored global fields are log jet pT and log jet mass.
        condition = np.exp(test["conditions"][selected, condition_column])
        edges = np.quantile(condition, np.linspace(0, 1, 11))
        if len(np.unique(edges)) != len(edges):
            raise ValueError(f"Condition {condition_column} has duplicate decile edges")
        decile = np.searchsorted(edges[1:-1], condition, side="right")
        centers = [np.median(condition[decile == i]) for i in range(10)]
        for name, label, color in SAMPLES:
            values = samples[name]["observables"][selected, observable_column]
            medians = [np.median(values[decile == i]) for i in range(10)]
            ax.plot(centers, medians, marker="o", markersize=3.5, linewidth=2, color=color, label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Class 2: Does the generated jet follow the input pT or mass?")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        target = OUTPUT / f"condition_response_class2.{extension}"
        fig.savefig(target, dpi=180)
        print(f"Wrote {target}")
    plt.close(fig)


if __name__ == "__main__":
    main()
