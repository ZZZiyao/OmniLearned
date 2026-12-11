"""Build a 16:9 Beamer deck comparing the four JetNet30 checkpoints."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_model_comparison/outputs"
PLOTS = RESULTS / "plots"
TEX = ROOT / "experiment/jetnet30_model_comparison/jetnet30_model_comparison.tex"
METHODS = ("conditional", "unconditional", "conditional_finetune", "unconditional_finetune")
METHOD_HEADERS = ("Conditional", "Unconditional", "Cond. + FT", "Uncond. + FT")
CLASSES = {
    0: ("gluon", r"$g$"),
    1: ("light quark", r"$q$"),
    2: ("top quark", r"$t$"),
    3: ("W boson", r"$W$"),
    4: ("Z boson", r"$Z$"),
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


def figure(path: str) -> str:
    if not (PLOTS / path).is_file():
        raise FileNotFoundError(PLOTS / path)
    return path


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
    name = CLASSES[class_id][0]
    return [
        rf"\begin{{frame}}{{Class {class_id} ({name}): {title}}}",
        r"\centering",
        rf"\includegraphics[width=\textwidth,height=0.58\textheight,keepaspectratio]{{{figure(f'class_{class_id}/all_{group}.pdf')}}}",
        r"\vspace{1mm}\scriptsize",
        *chi2_table(chi2, class_id, variables),
        r"\end{frame}",
        "",
    ]


def main():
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
            raise ValueError(f"Unexpected sampling method for {method}")
        if sample["classes"] != summary["samples"]["test"]["classes"]:
            raise ValueError(f"Class counts differ from test for {method}")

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
        r"\vfill\scriptsize Means cover five classes and variables within each family. Multiplicity is excluded because it is copied from test. No statistical significance is inferred from these descriptive scores.",
        r"\end{frame}",
        "",
        r"\end{document}",
    ])
    TEX.parent.mkdir(parents=True, exist_ok=True)
    TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote {TEX}: 25 slides, 24 source figures")


if __name__ == "__main__":
    main()
