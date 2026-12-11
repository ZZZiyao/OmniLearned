"""Build the Beamer comparison and append the four tau-conditioning studies."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_tau_condition_comparison/outputs"
PLOTS = RESULTS / "plots"
TEX = ROOT / "experiment/jetnet30_tau_condition_comparison/jetnet30_tau_condition_comparison.tex"
METHODS = ("baseline", "baseline_finetune", "tau", "tau_finetune")
METHOD_HEADERS = ("3C", "3C+FT", r"5C+$\tau$", r"5C+$\tau$+FT")
CLASSES = {
    0: "gluon",
    1: "light quark",
    2: "top quark",
    3: "W boson",
    4: "Z boson",
}
VARIABLES = (
    ("particle", "particle features", ("delta_eta", "delta_phi", "log_pt", "log_energy")),
    ("jet", "jet features", ("jet_pt", "jet_mass", "jet_width", "jet_ptd", "mass_over_pt")),
    ("subjettiness", "subjettiness", ("tau21", "tau32")),
)
CLASS2_VARIABLES = (
    "delta_eta", "delta_phi", "log_pt", "log_energy",
    "jet_pt", "jet_mass", "jet_width", "jet_ptd",
    "mass_over_pt", "multiplicity", "tau21", "tau32",
)
TITLES = {
    "delta_eta": r"$\Delta\eta$",
    "delta_phi": r"$\Delta\phi$",
    "log_pt": r"$\log p_T$",
    "log_energy": r"$\log E$",
    "jet_pt": r"Jet $p_T$",
    "jet_mass": "Jet mass",
    "jet_width": "Jet width",
    "jet_ptd": r"Jet $p_T^D$",
    "mass_over_pt": r"Jet mass/$p_T$",
    "multiplicity": "Multiplicity",
    "tau21": r"$\tau_{21}$",
    "tau32": r"$\tau_{32}$",
}
ROW_END = r"\\"
RESPONSE = ROOT / "experiment/jetnet30_tau_response/outputs/study"
CALIBRATION = ROOT / "experiment/jetnet30_tau_calibration/outputs"
GRADIENTS = ROOT / "experiment/jetnet30_tau_gradients/outputs/study"
TRANSFORMER = ROOT / "experiment/jetnet30_tau_transformer/outputs/study"
PRIORITY = (
    ("class2_tau32", "Top quark", r"$\tau_{32}$"),
    ("class3_tau21", "W boson", r"$\tau_{21}$"),
    ("class4_tau21", "Z boson", r"$\tau_{21}$"),
)


def figure(path: str) -> str:
    if not (PLOTS / path).is_file():
        raise FileNotFoundError(PLOTS / path)
    return path


def study_figure(path: Path) -> str:
    """Return a path relative to this experiment, checking the PDF exists."""
    if not path.is_file():
        raise FileNotFoundError(path)
    return "../" + str(path.relative_to(ROOT / "experiment"))


def study_image_frame(title: str, path: Path, caption: str, height: str = "0.74") -> list[str]:
    return [
        rf"\begin{{frame}}{{{title}}}",
        r"\centering",
        rf"\includegraphics[width=0.99\textwidth,height={height}\textheight,keepaspectratio]{{{study_figure(path)}}}",
        r"\vfill\scriptsize " + caption,
        r"\end{frame}",
        "",
    ]


def validate_studies() -> None:
    response = json.loads((RESPONSE / "study.json").read_text())
    calibration = json.loads((CALIBRATION / "summary.json").read_text())
    gradients = json.loads((GRADIENTS / "summary.json").read_text())
    transformer = json.loads((TRANSFORMER / "summary.json").read_text())
    if (response["nsteps"], response["draws_per_anchor"], response["grid_points"]) != (10, 4, 7):
        raise ValueError("Response settings changed; update the appended slides")
    if any(item["accepted"] != 30 for item in response["selection"].values()):
        raise ValueError("Response anchor count changed; update the appended slides")
    if calibration["test_events"] != 264002 or calibration["bins_per_class_tau"] != 10:
        raise ValueError("Calibration settings changed; update the appended slides")
    if any((study["anchors_per_class_scan"], study["draws"], study["nsteps"]) != (4, 2, 10)
           for study in (gradients, transformer)):
        raise ValueError("Internal-study settings changed; update the appended slides")


def response_slope_rows() -> list[str]:
    with (RESPONSE / "response_summary.csv").open(newline="") as stream:
        summary = {(row["model"], int(row["class"]), row["scan"]): row
                   for row in csv.DictReader(stream)}
    rows = []
    for class_id, label, scan in ((2, "Top", "tau32"), (3, "W", "tau21"), (4, "Z", "tau21")):
        values = [float(summary[model, class_id, scan]["median_slope"]) for model in ("5C", "5C+FT")]
        rows.append(rf"{label} $\tau_{{{scan[-2:]}}}$ & {values[0]:.2f} & {values[1]:.2f} " + ROW_END)
    return rows


def chi2_table(chi2: dict, class_id: int, variables: tuple[str, ...]) -> list[str]:
    rows = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule $\chi^2/\mathrm{ndf}$ & " + " & ".join(METHOD_HEADERS) + r" \\ \midrule",
    ]
    for variable in variables:
        scores = [
            chi2["methods"][method]["classes"][str(class_id)][variable]["chi2_per_ndf"]
            for method in METHODS
        ]
        rows.append(TITLES[variable] + " & " + " & ".join(f"{score:.2f}" for score in scores) + " " + ROW_END)
    return [*rows, r"\bottomrule\end{tabular}"]


def class2_frame(chi2: dict, variable: str) -> list[str]:
    rows = (
        [r"\scriptsize Multiplicity is copied from the matched test row; its generated/test ratio is identically one."]
        if variable == "multiplicity"
        else [r"\small", *chi2_table(chi2, 2, (variable,))]
    )
    return [
        rf"\begin{{frame}}{{Class 2 (top quark): {TITLES[variable]}}}",
        r"\centering",
        rf"\includegraphics[width=\textwidth,height=0.67\textheight,keepaspectratio]{{{figure(f'class_2/errors/{variable}_wide.pdf')}}}",
        *rows,
        r"\end{frame}",
        "",
    ]


def overview_frame(chi2: dict, class_id: int, group: str, title: str, variables: tuple[str, ...]) -> list[str]:
    return [
        rf"\begin{{frame}}{{Class {class_id} ({CLASSES[class_id]}): {title}}}",
        r"\centering",
        rf"\includegraphics[width=\textwidth,height=0.58\textheight,keepaspectratio]{{{figure(f'class_{class_id}/all_{group}.pdf')}}}",
        r"\vspace{1mm}\scriptsize",
        *chi2_table(chi2, class_id, variables),
        r"\end{frame}",
        "",
    ]


def study_slides() -> list[str]:
    """Append settings and every distinct PDF figure from studies 1--4."""
    lines = [
        r"\begin{frame}{Tau-conditioning studies: common setup}",
        r"\small",
        r"\begin{itemize}",
        r"\item JetNet30 test jets, five classes: gluon, light quark, top, W, Z.",
        r"\item 3C uses jet $p_T$, mass, multiplicity; 5C adds $\tau_{21}$ and $\tau_{32}$; 5C+FT is its fine-tuned checkpoint. The new internal studies compare 5C and 5C+FT.",
        r"\item The same 10-point time grid with the midpoint solver gives 9 intervals and 18 velocity-network evaluations, from $t=1$ (noise) to $t=0$ (data).",
        r"\item Tau, jet $p_T$, mass, and other observables are reconstructed from particles. Multiplicity follows the supplied particle mask.",
        r"\end{itemize}",
        r"\vfill\scriptsize Results below are conditional diagnostics; the earlier $\chi^2$ slides compare marginal distributions.",
        r"\end{frame}",
        "",
        r"\begin{frame}{Experiment 1: supported conditional tau scans}",
        r"\small",
        r"\begin{itemize}",
        r"\item 30 test-jet anchors per class and scanned tau; 7 tau values and 4 fixed-noise draws per anchor.",
        r"\item Hold class, jet $p_T$, mass, multiplicity, the other tau, and initial noise fixed. Scan only $\tau_{21}$ or $\tau_{32}$.",
        r"\item Candidate values are 10th--90th percentile quantiles of 128 nearby training jets with the same class and multiplicity. Require full-condition support within 0.75 training standard deviations and a tau span of at least 0.08.",
        r"\item 3C receives no tau input: its virtual tau scan is an exact invariance control.",
        r"\end{itemize}",
        r"\vfill\scriptsize Curves show the median generated observable; shaded bands describe anchor/noise variation. Dashed line is ideal $y=x$ where applicable.",
        r"\end{frame}",
        "",
    ]
    for name, title, caption in (
        ("response_tau21", r"Experiment 1: $\tau_{21}$ response", r"All five classes. The 3C curve is flat under a virtual tau scan; 5C+FT generally follows the requested value more closely."),
        ("response_tau32", r"Experiment 1: $\tau_{32}$ response", r"All five classes. Top-quark response is the primary $\tau_{32}$ diagnostic."),
        ("cross_response_tau21", r"Experiment 1: side effects of $\tau_{21}$ scans", r"Reconstructed non-scanned tau, jet mass, jet $p_T$, and multiplicity are checked for unintended drift."),
        ("cross_response_tau32", r"Experiment 1: side effects of $\tau_{32}$ scans", r"Changes in correlated observables are descriptive; physically supported conditions can still have correlated effects."),
    ):
        lines.extend(study_image_frame(title, RESPONSE / f"{name}.pdf", caption))

    lines.extend([
        r"\begin{frame}{Experiment 2: calibration with original test conditions}",
        r"\small",
        r"\begin{itemize}",
        r"\item Use all 264,002 JetNet30 test jets and their original conditions; no artificial tau perturbation.",
        r"\item Compare generated and real particle-reconstructed tau in 10 bins per class and input tau. Plot medians, 16th--84th percentiles, and $\Delta\tau=\tau_{\rm gen}-\tau_{\rm input}$.",
        r"\item Residual-median uncertainty uses 300 event-bootstrap resamples with 95\% intervals. Real reconstructed tau matches its stored input exactly in this cache.",
        r"\item 3C is a reference without event-level tau conditioning; stochastic samples need not reproduce each event exactly.",
        r"\end{itemize}",
        r"\vfill\scriptsize Extreme-condition residuals reveal regression toward the mean despite improved conditional slopes.",
        r"\end{frame}",
        "",
    ])
    for name, title, caption in (
        ("calibration_tau21", r"Experiment 2: $\tau_{21}$ calibration", r"Top panels: generated medians and 16th--84th percentile spread. Bottom panels: median residual versus input tau."),
        ("calibration_tau32", r"Experiment 2: $\tau_{32}$ calibration", r"The same binned calibration view for $\tau_{32}$; the most extreme bins expose remaining bias."),
        ("conditional_distributions", "Experiment 2: distributions within condition bins", r"Conditional generated/test distributions test more than agreement of one-dimensional marginals."),
    ):
        lines.extend(study_image_frame(title, CALIBRATION / f"{name}.pdf", caption))

    lines.extend([
        r"\begin{frame}{Experiment 3: direct velocity sensitivity}",
        r"\small",
        r"\begin{itemize}",
        r"\item 4 supported anchors per class and tau scan, 2 matched-noise draws, 5C and 5C+FT. Evaluate all 18 midpoint velocity calls.",
        r"\item Compute a forward-mode Jacobian-vector product for each of five conditions, with one training-set standard deviation as the tangent; summarize RMS over valid particle velocity components.",
        r"\item Center-trajectory curves are direct partial derivatives at fixed particle state, time, and mask. Low/high tau trajectories are evaluated separately; they do not give a total trajectory derivative.",
        r"\item Multiplicity-token sensitivity holds the mask fixed and does not represent adding a particle. Central finite differences agree with tau JVPs within 0.4\% in the validation check.",
        r"\end{itemize}",
        r"\end{frame}",
        "",
    ])
    for class_id in (2, 3, 4, 0, 1):
        lines.extend(study_image_frame(
            rf"Experiment 3: Class {class_id} ({CLASSES[class_id]}) velocity sensitivity",
            GRADIENTS / f"gradient_class_{class_id}.pdf",
            r"Median RMS derivative per valid velocity component versus flow time; shaded 16th--84th percentile across anchors and draws. One training SD per condition.",
        ))

    lines.extend([
        r"\begin{frame}{Experiment 4: Transformer attention and representations}",
        r"\small",
        r"\begin{itemize}",
        r"\item Same 4 anchors per class and tau scan, 2 noise draws, and 18 solver calls. Compare supported low and high tau values.",
        r"\item Five conditions are embedded into one body prefix token, alongside four learned tokens and a time token; the generator also receives a class token. Tau is not its own attention token.",
        r"\item Fixed state: change tau at identical $x_t,t$. Full trajectory: evolve identical noise under different tau values, then compare each solver evaluation state.",
        r"\item Capture particle-to-particle attention, hidden states, attention branch, MLP branch, velocity, and local-neighbor topology. Attention reconstruction matches the network to $1.9\times10^{-6}$ relative error.",
        r"\end{itemize}",
        r"\vfill\scriptsize Heatmaps are medians over anchors, noise draws, and heads for attention; B0--B7 are body layers, G0--G1 generator layers. Attention weights are descriptive, not causal explanations.",
        r"\end{frame}",
        "",
    ])
    for stem, label, tau in PRIORITY:
        for suffix, metric_title, caption in (
            ("attention_js", "particle-query attention JS divergence",
             r"JS divergence in bits, averaged over particle query rows and summarized over heads, anchors, and draws. Head identities are not aligned across checkpoints."),
            ("hidden_rms", "particle hidden-state change",
             r"Relative RMS change in particle hidden states. Fixed-state comparisons isolate direct condition effects; full trajectories include accumulated state differences."),
            ("attention_output_rms", "attention-branch output change",
             r"Value-dependent attention output change, normalized by the reference branch RMS within the same model and layer."),
            ("mlp_output_rms", "MLP-branch output change",
             r"MLP output change, normalized by the reference branch RMS within the same model and layer; numerical magnitude is not causal importance."),
        ):
            lines.extend(study_image_frame(
                rf"Experiment 4: {label} {tau} {metric_title}",
                TRANSFORMER / f"{stem}_{suffix}.pdf", caption, height="0.78",
            ))
    for stem, label, tau in PRIORITY:
        lines.extend(study_image_frame(
            rf"Experiment 4: representative {label} {tau} attention head",
            TRANSFORMER / f"{stem}_representative_head.pdf",
            r"5C+FT, fixed particle state, last velocity call. The displayed head has the largest change within this example; the $\eta$--$\phi$ map colors query-row change, not particle causal influence.",
        ))
    lines.extend([
        r"\begin{frame}{Across studies: response is not one local derivative}",
        r"\small\centering",
        r"\begin{tabular}{lrr}",
        r"\toprule Median response slope & 5C & 5C+FT \\ \midrule",
        *response_slope_rows(),
        r"\bottomrule\end{tabular}",
        r"\vspace{4mm}\begin{itemize}",
        r"\item Fine-tuning improves these final-particle response slopes; calibration still shows residual bias at extreme inputs.",
        r"\item Direct velocity Jacobian magnitudes are of similar order in the two checkpoints. Attention and hidden states change under tau perturbations; differences accumulate along full trajectories.",
        r"\item These diagnostics connect conditions, representations, velocities, and observables. Attention shifts and correlations alone do not establish a causal path.",
        r"\end{itemize}",
        r"\end{frame}",
        "",
    ])
    return lines


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text())
    chi2 = json.loads((RESULTS / "chi2.json").read_text())
    if set(summary["samples"]) != {"test", *METHODS} or set(chi2["methods"]) != set(METHODS):
        raise ValueError("Comparison samples do not match the slide methods")
    if summary["n_test_jets"] != 264002:
        raise ValueError("Expected the full 264,002-jet test set")
    for method in ("test", *METHODS):
        sample = summary["samples"][method]
        if sample["events"] != summary["n_test_jets"]:
            raise ValueError(f"Incomplete {method} sample")
        if method != "test" and (sample["nsteps"], sample["solver"]) != (10, "midpoint"):
            raise ValueError(f"Unexpected sampler for {method}")
        if sample["classes"] != summary["samples"]["test"]["classes"]:
            raise ValueError(f"Class counts differ from test for {method}")
    validate_studies()

    lines = [
        r"\documentclass[aspectratio=169,10pt]{beamer}",
        r"\usepackage{graphicx,booktabs,amsmath}",
        r"\setbeamersize{text margin left=7mm,text margin right=7mm}",
        r"\setbeamertemplate{navigation symbols}{}",
        r"\setbeamertemplate{footline}{\hfill\insertframenumber\hspace{3mm}\vspace{2mm}}",
        r"\setbeamercolor{normal text}{fg=black,bg=white}",
        r"\setbeamercolor{frametitle}{fg=black,bg=white}",
        r"\setbeamerfont{frametitle}{size=\large,series=\bfseries}",
        r"\graphicspath{{outputs/plots/}}",
        r"\begin{document}",
    ]
    for variable in CLASS2_VARIABLES:
        lines.extend(class2_frame(chi2, variable))
    for class_id in (0, 1, 3, 4):
        for group, title, variables in VARIABLES:
            lines.extend(overview_frame(chi2, class_id, group, title, variables))
    lines.extend([
        r"\begin{frame}{Binned $\chi^2/\mathrm{ndf}$ summary}",
        r"\centering\large Lower is closer to test\par",
        r"\vspace{5mm}",
        r"\normalsize",
        r"\begin{tabular}{lrrrr}",
        r"\toprule Feature family & " + " & ".join(METHOD_HEADERS) + r" \\ \midrule",
    ])
    for title, family in (("Particle features", "particle"), ("Jet features", "jet"), ("Subjettiness", "tau")):
        scores = [chi2["methods"][method]["family_mean_chi2_per_ndf"][family] for method in METHODS]
        lines.append(title + " & " + " & ".join(f"{score:.2f}" for score in scores) + " " + ROW_END)
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\vfill\scriptsize 3C = original three global conditions; 5C+$\tau$ adds $\tau_{21}$ and $\tau_{32}$. Means cover five classes and variables within each family. Multiplicity is copied from test. These descriptive scores do not imply statistical significance.",
        r"\end{frame}",
        "",
    ])
    lines.extend(study_slides())
    lines.append(r"\end{document}")
    TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote {TEX}: 58 slides, 51 source figures")


if __name__ == "__main__":
    main()
