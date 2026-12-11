"""Summarize the completed JetNet30 tau mechanism probes with equal class weight."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE / "outputs" / "mechanisms"
CASES = ("tau32_low", "tau32_middle", "tau32_high", "tau21_low", "tau21_middle", "tau21_high")
MODELS = ("B0", "Band", "R1/3", "W2")


def read(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def anchor_means(rows: list[dict], value: str, predicate=lambda row: True) -> dict[tuple[str, int, int], float]:
    groups = defaultdict(list)
    for row in rows:
        if predicate(row):
            groups[row["model"], int(row["class"]), int(row["row"])].append(float(row[value]))
    return {key: float(np.mean(values)) for key, values in groups.items()}


def equal_class_mean(values: dict, model: str) -> float:
    per_class = [np.mean([value for (name, cls, _), value in values.items() if name == model and cls == label])
                 for label in range(5)]
    if not np.isfinite(per_class).all():
        raise ValueError(f"Incomplete {model} class means")
    return float(np.mean(per_class))


def paired_delta(values: dict, candidate: str, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    groups = []
    for cls in range(5):
        rows = sorted(row for model, label, row in values if model == "B0" and label == cls)
        if not rows or any((candidate, cls, row) not in values for row in rows):
            raise ValueError(f"Unpaired {candidate}/class {cls}")
        groups.append(np.asarray([values[candidate, cls, row] - values["B0", cls, row] for row in rows]))
    observed = float(np.mean([group.mean() for group in groups]))
    samples = np.mean([
        group[rng.integers(0, len(group), size=(5000, len(group)))].mean(axis=1)
        for group in groups
    ], axis=0)
    low, high = np.quantile(samples, (0.025, 0.975))
    return observed, float(low), float(high)


def main() -> None:
    endpoints = {(row["case"], row["model"]): float(row["mean"])
                 for row in read(HERE / "outputs" / "response_analysis" / "interpretability_summary.csv")
                 if row["class"] == "all" and row["metric"] == "target_slope"}
    records = []
    print("case model slope velocity_jvp embedding_change particle_G2_change hard soft inner outer")
    for case in CASES:
        source = ROOT / case
        if not (source / "complete.json").exists():
            raise FileNotFoundError(f"Mechanism probe incomplete: {case}")
        velocity = anchor_means(read(source / "velocity.csv"), "jacobian_rms_per_training_sd")
        layers_raw = read(source / "layers.csv")
        embedding = anchor_means(
            layers_raw, "relative_rms_change_per_training_sd",
            lambda row: row["layer"] == "embedding" and int(row["stage"]) == 8,
        )
        particle_token = anchor_means(
            layers_raw, "relative_rms_change_per_training_sd",
            lambda row: row["layer"] == "generator.1" and row["token_type"] == "particle_tokens" and int(row["stage"]) == 8,
        )
        particle_raw = read(source / "particles.csv")
        particle_groups = {}
        for name, kind, third in (("hard", "pt_rank", 0), ("soft", "pt_rank", 2),
                                  ("inner", "radial_rank", 0), ("outer", "radial_rank", 2)):
            particle_groups[name] = anchor_means(
                particle_raw, "jacobian_rms_per_training_sd",
                lambda row, kind=kind, third=third: row["kind"] == kind and int(row["third"]) == third and int(row["stage"]) >= 12,
            )
        for model in MODELS:
            record = {
                "case": case, "model": model, "target_slope": endpoints[case, "band" if model == "Band" else model],
                "velocity_jvp": equal_class_mean(velocity, model),
                "embedding_change": equal_class_mean(embedding, model),
                "particle_G2_change": equal_class_mean(particle_token, model),
                **{name: equal_class_mean(values, model) for name, values in particle_groups.items()},
            }
            records.append(record)
            print(" ".join([case, model, *(f"{record[key]:.3f}" for key in list(record)[2:])]))
        for metric_index, (name, values) in enumerate((("velocity_jvp", velocity), ("embedding_change", embedding),
                             ("particle_G2_change", particle_token))):
            for model_index, model in enumerate(("Band", "W2")):
                seed = 20261207 + CASES.index(case) * 100 + metric_index * 10 + model_index
                point, low, high = paired_delta(values, model, seed)
                print(f"  {name} {model}-B0: {point:+.3f} [{low:+.3f}, {high:+.3f}]")
    destination = ROOT / "summary.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
