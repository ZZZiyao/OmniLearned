"""Build a standalone LaTeX source for the JetNet30 generation comparison."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_generation_comparison/outputs"
PLOTS = RESULTS / "plots"
REPORT = ROOT / "experiment/jetnet30_generation_comparison/jetnet30_generation_comparison.tex"
CLASS_NAMES = {
    0: "Gluon ($g$)",
    1: "Light quark ($q$)",
    2: "Top quark ($t$)",
    3: "$W$ boson",
    4: "$Z$ boson",
}
CLASS_SHORT = {0: "gluon", 1: "light-quark", 2: "top-quark", 3: "W-boson", 4: "Z-boson"}
METHODS = ("midpoint100", "midpoint10", "euler100", "euler10")
METHOD_NAMES = ("Midpoint 100", "Midpoint 10", "Euler 100", "Euler 10")
FAMILIES = {
    "Particle features": ("delta_eta", "delta_phi", "log_pt", "log_energy"),
    "Jet features": ("jet_pt", "jet_mass", "jet_width", "jet_ptd", "mass_over_pt"),
    "Subjettiness": ("tau21", "tau32"),
}
FEATURE_TITLES = {
    "delta_eta": r"Particle $\Delta\eta$",
    "delta_phi": r"Particle $\Delta\phi$",
    "log_pt": r"Particle $\log p_T$",
    "log_energy": r"Particle $\log E$",
    "jet_pt": r"Jet $p_T$",
    "jet_mass": "Jet mass",
    "jet_width": "Jet width",
    "jet_ptd": r"Jet $p_T^D$",
    "multiplicity": "Particle multiplicity",
    "mass_over_pt": r"Jet mass/$p_T$",
    "tau21": r"$\tau_{21}$",
    "tau32": r"$\tau_{32}$",
}


def figure(path: str, caption: str, label: str) -> list[str]:
    if not (PLOTS / path).is_file():
        raise FileNotFoundError(PLOTS / path)
    return [
        r"\begin{figure}[htbp]",
        r"\centering",
        rf"\includegraphics[width=\linewidth,height=0.73\textheight,keepaspectratio]{{{path}}}",
        rf"\caption{{{caption}}}",
        rf"\label{{fig:{label}}}",
        r"\end{figure}",
        r"\clearpage",
        "",
    ]


def per_class_family_score(chi2, method, class_id, variables):
    return mean(chi2["methods"][method]["classes"][str(class_id)][name]["chi2_per_ndf"] for name in variables)


def main():
    chi2 = json.loads((RESULTS / "chi2.json").read_text())
    summary = json.loads((RESULTS / "summary.json").read_text())
    expected_counts = {0: 53176, 1: 51204, 2: 53384, 3: 53152, 4: 53086}
    for class_id, count in expected_counts.items():
        assert summary["samples"]["test"]["classes"][str(class_id)] == count
        for method in METHODS:
            assert summary["samples"][method]["classes"][str(class_id)] == count

    lines = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[margin=24mm]{geometry}",
        r"\usepackage{graphicx,booktabs,amsmath,hyperref}",
        r"\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=blue}",
        r"\graphicspath{{outputs/plots/}}",
        r"\title{JetNet30 Generation: Solver and Step Comparison}",
        r"\author{OmniLearned JetNet30 study}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"\begin{abstract}",
        "We compare four full-test generations from one conditional OmniLearned checkpoint: midpoint and Euler solvers at 10 and 100 integration steps. All 264,002 held-out JetNet30 jets are used in each sample. We show test/generated distributions for all five jet classes, detailed class-2 distributions with statistical uncertainty bands, and binned two-sample Pearson $\\chi^2$ results. The class labels denote the initiating jet type, not constituent-particle identity.",
        r"\end{abstract}",
        r"\section{Samples and definitions}",
        r"Each generated jet is matched to one test row by \texttt{source\_row}. The four samples use the same trained checkpoint and differ only in ODE solver and integration step count. Test is shown in black; midpoint 100, midpoint 10, Euler 100, and Euler 10 are shown in blue, amber, green, and red, respectively. Histogram curves are normalized to unit area within their displayed ranges.",
        r"\begin{table}[h]",
        r"\centering",
        r"\begin{tabular}{llr}",
        r"\toprule Class ID & Jet type & Test jets per curve \\ \midrule",
    ]
    for class_id in range(5):
        lines.append(f"{class_id} & {CLASS_NAMES[class_id]} & {expected_counts[class_id]:,} " + r"\\")
    lines.extend([
        r"\midrule Total & All five classes & 264,002 \\ \bottomrule",
        r"\end{tabular}",
        r"\caption{Class mapping and full-test jet counts. The mapping is cross-checked against the five original JetNet30 class totals: 177,252 ($g$), 170,679 ($q$), 177,945 ($t$), 177,172 ($W$), and 176,952 ($Z$). Thirty percent of each total rounds up to the test counts shown here. Source: \url{https://zenodo.org/records/6975118}.}",
        r"\label{tab:classes}",
        r"\end{table}",
        "",
        "Particle features are $\\Delta\\eta$, $\\Delta\\phi$, $\\log p_T$, and $\\log E$ for retained constituents. Jet observables are computed from retained massless constituent four-vectors, using $p_T=\\exp(\\log p_T)$ and relative $\\eta,\\phi$. The jet plots include $p_T$, invariant mass, width, $p_T^D$, multiplicity, and mass/$p_T$. Subjettiness uses exclusive-$k_T$ axes, $R=0.8$, $\\beta=1$, $\\tau_{21}=\\tau_2/\\tau_1$, and $\\tau_{32}=\\tau_3/\\tau_2$. Multiplicity is copied from the matched test condition and is therefore omitted from the quality metrics.",
        r"\clearpage",
        r"\section{Full-test overview}",
    ])
    for group, title in (("particle", "particle features"), ("jet", "jet observables"), ("subjettiness", "subjettiness ratios")):
        lines += figure(f"all_{group}.pdf", f"All five classes combined: test and four generated samples for {title}.", f"inclusive-{group}")

    lines.append(r"\section{Class-specific comparisons}")
    for class_id in (0, 1, 3, 4):
        lines.append(rf"\subsection{{Class {class_id}: {CLASS_NAMES[class_id]}}}")
        for group, title in (("particle", "particle features"), ("jet", "jet observables"), ("subjettiness", "subjettiness ratios")):
            lines += figure(
                f"class_{class_id}/all_{group}.pdf",
                f"Class {class_id} ({CLASS_NAMES[class_id]}) {title}: test and four generated samples.",
                f"class{class_id}-{group}",
            )

    lines.extend([
        r"\subsection{Class 2: top-quark jets with statistical errors}",
        "The shaded bands in the upper panels show approximate $1\\sigma$ bin-count uncertainty $\\sqrt{n_i}/(N\\Delta x_i)$ for normalized density. The lower panels show generated/test ratios with propagated uncertainty $\\sigma_R\\simeq R\\sqrt{1/n_{G,i}+1/n_{T,i}}$ where both bins are populated and $n_{T,i}\\geq20$. These bands are descriptive: they omit bin correlations, normalization covariance, and systematic uncertainty.",
    ])
    for heading, names in (
        ("Particle features", ("delta_eta", "delta_phi", "log_pt", "log_energy")),
        ("Jet features", ("jet_pt", "jet_mass", "jet_width", "jet_ptd", "multiplicity", "mass_over_pt")),
        ("Subjettiness", ("tau21", "tau32")),
    ):
        lines.append(rf"\subsubsection{{{heading}}}")
        for name in names:
            note = (
                "Particle multiplicity is copied from the matched test condition, so its generated/test ratio is exactly one."
                if name == "multiplicity" else
                r"Shaded regions are approximate $1\sigma$ statistical errors; the lower panel shows generated/test ratios."
            )
            lines += figure(
                f"class_2/errors/{name}.pdf",
                f"Top-quark jets (class 2): {FEATURE_TITLES[name]}. {note}",
                f"class2-{name.replace('_', '-')}",
            )

    lines.extend([
        r"\section{Binned two-sample $\chi^2$}",
        "For each variable and class, test bin counts $T_i$ and generated counts $G_i$ are compared using pooled expected counts $E_{T,i}=N_T(T_i+G_i)/(N_T+N_G)$ and $E_{G,i}=N_G(T_i+G_i)/(N_T+N_G)$. We report $\\chi^2=\\sum_i[(T_i-E_{T,i})^2/E_{T,i}+(G_i-E_{G,i})^2/E_{G,i}]$, with $\\mathrm{ndf}$ equal to the number of nonempty pooled bins minus one. These are descriptive shape scores; no calibrated $p$-values are claimed because particles within a jet are correlated and generation uses shared test conditions. All methods use the same bin edges for a given class and variable.",
        r"\begin{table}[h]",
        r"\centering",
        r"\begin{tabular}{lrrrr}",
        r"\toprule Feature family & Midpoint 100 & Midpoint 10 & Euler 100 & Euler 10 \\ \midrule",
    ])
    for family_name, key in (("Particle features", "particle"), ("Jet observables", "jet"), ("Subjettiness", "tau")):
        cells = [f"{chi2['methods'][method]['family_mean_chi2_per_ndf'][key]:.2f}" for method in METHODS]
        lines.append(f"{family_name} & " + " & ".join(cells) + " " + r"\\")
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\caption{Mean $\chi^2/\mathrm{ndf}$ across the five classes and variables in each family. Smaller values indicate closer binned shapes. Multiplicity is excluded.}",
        r"\label{tab:family-chi2}",
        r"\end{table}",
        "Midpoint 100 has the lowest mean $\\chi^2/\\mathrm{ndf}$ for particle features and subjettiness, while midpoint 10 has the lowest mean for jet observables. The two midpoint configurations are close compared with Euler 10. The full per-class, per-variable results follow.",
        r"\clearpage",
        r"\appendix",
        r"\section{Complete per-class $\chi^2/\mathrm{ndf}$ tables}",
    ])
    for class_id in range(5):
        lines.extend([
            rf"\subsection{{Class {class_id}: {CLASS_NAMES[class_id]}}}",
            r"\begin{table}[h]",
            r"\centering\small",
            r"\begin{tabular}{lrrrr}",
            r"\toprule Observable & Midpoint 100 & Midpoint 10 & Euler 100 & Euler 10 \\ \midrule",
        ])
        for family_name, names in FAMILIES.items():
            lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{family_name}}}}} " + r"\\")
            for name in names:
                cells = [f"{chi2['methods'][method]['classes'][str(class_id)][name]['chi2_per_ndf']:.2f}" for method in METHODS]
                lines.append(FEATURE_TITLES[name] + " & " + " & ".join(cells) + " " + r"\\")
            lines.append(r"\addlinespace")
        lines.extend([
            r"\bottomrule\end{tabular}",
            rf"\caption{{Full binned $\chi^2/\mathrm{{ndf}}$ values for class {class_id} ({CLASS_NAMES[class_id]}). Raw $\chi^2$, degrees of freedom, and in-range counts are in the machine-readable \texttt{{chi2.json}}.}}",
            rf"\label{{tab:chi2-class{class_id}}}",
            r"\end{table}",
            r"\clearpage",
        ])
    lines.extend([
        r"\section{Source data and reproducibility}",
        r"The input consists of four native OmniLearned generation runs and the held-out JetNet30 test file. Histograms, derived observables, and the complete $\chi^2$ results are cached with the plots in the project's comparison output directory. Reproduction scripts are in the project's \texttt{experiment/jetnet30\_generation\_comparison/} directory. The dataset source and jet-type definitions are documented at \url{https://zenodo.org/records/6975118} and \url{https://jetnet.readthedocs.io/en/latest/pages/datasets.html}.",
        r"\end{document}",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT} with 27 figures and five complete class chi2 tables")


if __name__ == "__main__":
    main()
