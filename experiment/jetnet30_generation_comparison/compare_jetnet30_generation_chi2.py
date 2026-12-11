"""Binned two-sample Pearson chi-square for JetNet30 test versus generation.

Use exactly the displayed per-class bins from plot_jetnet30_generated.py. The
pooled histogram supplies expected counts for each sample. Report chi2/ndf as
a descriptive shape score, without a p-value: particle entries within a jet
are correlated and the generated jets share test conditions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from plot_jetnet30_generated import JET, PARTICLE, SAMPLES, jet_edges


ROOT = Path("experiment/jetnet30_generation_comparison/outputs")
FAMILIES = {
    "particle": [name for name, _, _ in PARTICLE],
    "jet": [name for name, _ in JET if name not in ("multiplicity", "tau21", "tau32")],
    "tau": ["tau21", "tau32"],
}


def two_sample_chi2(test, generated):
    test = np.asarray(test, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    n_test, n_generated = test.sum(), generated.sum()
    if n_test == 0 or n_generated == 0:
        raise ValueError("Empty histogram")
    pooled = test + generated
    used = pooled > 0
    expected_test = pooled[used] * n_test / (n_test + n_generated)
    expected_generated = pooled[used] * n_generated / (n_test + n_generated)
    chi2 = np.sum((test[used] - expected_test) ** 2 / expected_test)
    chi2 += np.sum((generated[used] - expected_generated) ** 2 / expected_generated)
    ndf = int(used.sum() - 1)
    return {
        "chi2": float(chi2),
        "ndf": ndf,
        "chi2_per_ndf": float(chi2 / ndf),
        "test_entries": int(n_test),
        "generated_entries": int(n_generated),
        "bins_used": int(used.sum()),
        "bins_with_expected_below_5": int(np.count_nonzero((expected_test < 5) | (expected_generated < 5))),
    }


def build_comparison(root=ROOT, samples=None):
    samples = SAMPLES if samples is None else samples
    caches = {}
    for key in samples:
        with np.load(root / f"observables_{key}.npz") as saved:
            caches[key] = {name: saved[name] for name in saved.files}
    test = caches["test"]
    results = {key: {"label": samples[key][0], "classes": {}} for key in samples if key != "test"}

    for class_id in range(5):
        test_mask = test["labels"] == class_id
        for key in results:
            results[key]["classes"][str(class_id)] = {}
            if int(np.count_nonzero(caches[key]["labels"] == class_id)) != int(np.count_nonzero(test_mask)):
                raise ValueError(f"Class {class_id} jet count mismatch for {key}")

        for index, (name, _, edges) in enumerate(PARTICLE):
            test_counts = test["particle_hist"][class_id + 1, index, : len(edges) - 1]
            for key in results:
                gen_counts = caches[key]["particle_hist"][class_id + 1, index, : len(edges) - 1]
                results[key]["classes"][str(class_id)][name] = two_sample_chi2(test_counts, gen_counts)

        for index, (name, _) in enumerate(JET):
            if name == "multiplicity":
                continue
            edges = jet_edges(index, caches, class_id)
            test_values = test["observables"][test_mask, index]
            test_counts = np.histogram(test_values[np.isfinite(test_values)], bins=edges)[0]
            for key in results:
                generated = caches[key]
                values = generated["observables"][generated["labels"] == class_id, index]
                gen_counts = np.histogram(values[np.isfinite(values)], bins=edges)[0]
                results[key]["classes"][str(class_id)][name] = two_sample_chi2(test_counts, gen_counts)

    for key, method in results.items():
        method["family_mean_chi2_per_ndf"] = {
            family: float(np.mean([
                method["classes"][str(class_id)][name]["chi2_per_ndf"]
                for class_id in range(5) for name in names
            ]))
            for family, names in FAMILIES.items()
        }

    report = {
        "definition": "Two-sample Pearson chi-square homogeneity using pooled expected counts, per class and observable",
        "bins": "Same fixed particle bins and class-specific jet quantile bins as the generated/test plots",
        "ndf": "Number of pooled nonempty bins minus one",
        "interpretation": "Descriptive score only; no calibrated p-value because particles within jets are correlated and generated jets share test conditions",
        "excluded": "multiplicity, copied from test conditions",
        "methods": results,
    }
    (root / "chi2.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# JetNet30 full-test binned chi-square",
        "",
        "Two-sample Pearson chi-square using the same per-class bins as the plots. Lower chi2/ndf means closer binned shapes. These are descriptive scores, not calibrated p-values. Multiplicity is excluded because it is copied from test conditions.",
        "",
        "| Method | Particle mean chi2/ndf | Jet mean chi2/ndf | Tau mean chi2/ndf |",
        "|---|---:|---:|---:|",
    ]
    for key, method in results.items():
        scores = method["family_mean_chi2_per_ndf"]
        lines.append(f"| {method['label']} | {scores['particle']:.2f} | {scores['jet']:.2f} | {scores['tau']:.2f} |")
    lines.extend(["", "Full chi2, ndf, in-range counts and sparse-bin counts for each class and variable are in chi2.json.", ""])
    (root / "chi2.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    return report


def main():
    build_comparison()


if __name__ == "__main__":
    main()
