"""Build a compact 16:9 Beamer deck from the JetNet30 comparison outputs."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiment/jetnet30_generation_comparison/outputs"
PLOTS = RESULTS / "plots"
TEX = ROOT / "experiment/jetnet30_generation_comparison/jetnet30_generation_comparison.tex"
METHODS = ("midpoint100", "midpoint10", "euler100", "euler10")
# One warm-batch benchmark (64 jets, one A100) and completed Slurm runs
# (264,002 jets, four A100 GPUs). Wall seconds are from sacct Elapsed.
GENERATION_COST = {
    "midpoint100": (3.005, 52 * 60 + 12, 60519535),
    "midpoint10": (0.280, 9 * 60 + 3, 60520641),
    "euler100": (1.501, 29 * 60 + 21, 60525742),
    "euler10": (0.138, 6 * 60 + 51, 60525740),
}
CLASSES = {
    0: ("gluon", r"$g$", 53176),
    1: ("light quark", r"$q$", 51204),
    2: ("top quark", r"$t$", 53384),
    3: ("W boson", r"$W$", 53152),
    4: ("Z boson", r"$Z$", 53086),
}
VARIABLES = (
    ("Particle features", ("delta_eta", "delta_phi", "log_pt", "log_energy")),
    ("Jet features", ("jet_pt", "jet_mass", "jet_width", "jet_ptd", "mass_over_pt")),
    ("Subjettiness", ("tau21", "tau32")),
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
    "tau21": r"$\tau_{21}$",
    "tau32": r"$\tau_{32}$",
}
END_ROW = r"\\"


def image(path: str) -> str:
    if not (PLOTS / path).is_file():
        raise FileNotFoundError(PLOTS / path)
    return path


def chi2_rows(chi2: dict, class_id: int, variables: tuple[str, ...]) -> list[str]:
    rows = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule $\chi^2/\mathrm{ndf}$ & Midpoint 100 & Midpoint 10 & Euler 100 & Euler 10 \\ \midrule",
    ]
    for variable in variables:
        values = [
            chi2["methods"][method]["classes"][str(class_id)][variable]["chi2_per_ndf"]
            for method in METHODS
        ]
        rows.append(TITLES[variable] + " & " + " & ".join(f"{value:.2f}" for value in values) + " " + END_ROW)
    rows.append(r"\bottomrule\end{tabular}")
    return rows


def summary_figure(title: str, path: str, chi2: dict, class_id: int, variables: tuple[str, ...]) -> list[str]:
    return [
        rf"\begin{{frame}}{{{title}}}",
        r"\centering",
        rf"\includegraphics[width=\textwidth,height=0.60\textheight,keepaspectratio]{{{image(path)}}}",
        r"\vspace{1mm}\scriptsize",
        *chi2_rows(chi2, class_id, variables),
        r"\end{frame}",
        "",
    ]


def error_figure(title: str, path: str, chi2: dict, variable: str) -> list[str]:
    rows = (
        [r"\scriptsize $\chi^2/\mathrm{ndf}$: N/A --- multiplicity is copied from test."]
        if variable == "multiplicity" else
        [r"\small", *chi2_rows(chi2, 2, (variable,))]
    )
    return [
        rf"\begin{{frame}}{{{title}}}",
        r"\centering",
        rf"\includegraphics[width=\textwidth,height=0.70\textheight,keepaspectratio]{{{image(path)}}}",
        *rows,
        r"\end{frame}",
        "",
    ]


def main():
    chi2 = json.loads((RESULTS / "chi2.json").read_text())
    summary = json.loads((RESULTS / "summary.json").read_text())
    for class_id, (_, _, expected) in CLASSES.items():
        for key in ("test", *METHODS):
            if summary["samples"][key]["classes"][str(class_id)] != expected:
                raise ValueError(f"Unexpected class {class_id} count for {key}")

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
        r"\begin{frame}{JetNet30 generation comparison}",
        r"\large Four sampling settings; one conditional checkpoint",
        r"\vspace{4mm}",
        r"\begin{columns}[T,onlytextwidth]",
        r"\column{0.48\textwidth}",
        r"\normalsize \textbf{Test and generated sets}",
        r"\vspace{1mm}",
        r"\begin{tabular}{lr}",
        r"\toprule Sample & Jets \\ \midrule",
        r"Test (\texttt{test\_30.h5}) & 264,002 \\",
        r"Midpoint, 10 steps & 264,002 \\",
        r"Midpoint, 100 steps & 264,002 \\",
        r"Euler, 10 steps & 264,002 \\",
        r"Euler, 100 steps & 264,002 \\",
        r"\bottomrule\end{tabular}",
        r"\column{0.50\textwidth}",
        r"\normalsize \textbf{Jet classes}",
        r"\vspace{1mm}",
        r"\begin{tabular}{llr}",
        r"\toprule ID & Type & Test jets \\ \midrule",
    ]
    for class_id, (name, symbol, count) in CLASSES.items():
        lines.append(f"{class_id} & {name} ({symbol}) & {count:,} " + END_ROW)
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\end{columns}",
        r"\vfill",
        r"\small Each setting generated one jet per test row. The four generated sets contain 1,056,008 jets in total; all four reuse the same test set.",
        r"\par\vspace{2mm}",
        r"\scriptsize Class mapping checked against the per-type totals in the JetNet30 dataset record: \url{https://zenodo.org/records/6975118}.",
        r"\end{frame}",
        "",
        r"\begin{frame}{Definitions and statistical uncertainties}",
        r"\setlength{\abovedisplayskip}{3pt}\setlength{\belowdisplayskip}{3pt}",
        r"\setlength{\abovedisplayshortskip}{2pt}\setlength{\belowdisplayshortskip}{2pt}",
        r"\small $T_i$ and $G_i$: test and generated counts in bin $i$; $N_T=\sum_iT_i$, $N_G=\sum_iG_i$; $\Delta_i$: bin width.",
        r"\vspace{1mm}",
        r"\begin{columns}[T,onlytextwidth]",
        r"\column{0.48\textwidth}",
        r"\textbf{Density and counting uncertainty}",
        r"\[\begin{aligned}h_{s,i}&=\frac{n_{s,i}}{N_s\Delta_i},\\[1mm] \sigma_{h_{s,i}}&\simeq\frac{\sqrt{n_{s,i}}}{N_s\Delta_i},\quad s\in\{T,G\}.\end{aligned}\]",
        r"\column{0.50\textwidth}",
        r"\textbf{Generated/test ratio and uncertainty}",
        r"\[\begin{aligned}R_i&=\frac{G_i/N_G}{T_i/N_T},\\[1mm]\sigma_{R_i}&\simeq R_i\sqrt{\frac{1}{G_i}+\frac{1}{T_i}}.\end{aligned}\]",
        r"\end{columns}",
        r"\vspace{1mm}",
        r"\textbf{Two-sample Pearson $\chi^2$}",
        r"\[\begin{aligned}p_i&=\frac{T_i+G_i}{N_T+N_G},\qquad E_{T,i}=N_Tp_i,\quad E_{G,i}=N_Gp_i,\\[1mm] \frac{\chi^2}{\mathrm{ndf}}&=\frac{1}{K-1}\sum_{i:p_i>0}\left[\frac{(T_i-E_{T,i})^2}{E_{T,i}}+\frac{(G_i-E_{G,i})^2}{E_{G,i}}\right].\end{aligned}\]",
        r"\par\vspace{1mm}\footnotesize\textbf{Binning.} $\Delta\eta,\Delta\phi$: 80 bins on $[-0.8,0.8]$; $\log p_T,\log E$: 90 bins on $[-2,7]$.",
        r"\par Jet variables and $\tau$: 80 equal-width bins over class-pooled 0.1\%--99.9\% quantiles; lower edge clipped at zero.",
        r"\par Multiplicity: unit-width integer bins, edges 2.5--31.5; excluded from $\chi^2$.",
        r"\par\vspace{1mm}\scriptsize Same edges for test and all four generations. Finite, in-range entries only. $K$: pooled nonempty bins. Ratio shown for $T_i\geq20$, $G_i>0$. Bands approximate $1\sigma$ counting errors.",
        r"\end{frame}",
        "",
    ])

    class2_variables = (
        "delta_eta", "delta_phi", "log_pt", "log_energy",
        "jet_pt", "jet_mass", "jet_width", "jet_ptd",
        "mass_over_pt", "multiplicity", "tau21", "tau32",
    )
    for variable in class2_variables:
        lines += error_figure(
            f"Class 2 (top quark): {TITLES.get(variable, variable)}",
            f"class_2/errors/{variable}_wide.pdf",
            chi2,
            variable,
        )

    for class_id in (0, 1, 3, 4):
        name = CLASSES[class_id][0]
        for group, label, variables in (
            ("particle", "particle features", VARIABLES[0][1]),
            ("jet", "jet features", VARIABLES[1][1]),
            ("subjettiness", "subjettiness", VARIABLES[2][1]),
        ):
            lines += summary_figure(
                f"Class {class_id} ({name}): {label}",
                f"class_{class_id}/all_{group}.pdf",
                chi2,
                class_id,
                variables,
            )

    lines.extend([
        r"\begin{frame}{Binned $\chi^2/\mathrm{ndf}$ summary}",
        r"\centering\large Lower is closer to test",
        r"\vspace{5mm}",
        r"\normalsize",
        r"\begin{tabular}{lrrrr}",
        r"\toprule Feature family & Midpoint 100 & Midpoint 10 & Euler 100 & Euler 10 \\ \midrule",
    ])
    for title, family in (("Particle features", "particle"), ("Jet features", "jet"), ("Subjettiness", "tau")):
        scores = [chi2["methods"][method]["family_mean_chi2_per_ndf"][family] for method in METHODS]
        lines.append(title + " & " + " & ".join(f"{value:.2f}" for value in scores) + " " + END_ROW)
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\vspace{5mm}",
        r"\begin{itemize}",
        r"\item Midpoint 100 is lowest for particles and subjettiness.",
        r"\item Midpoint 10 is slightly lower for jet features.",
        r"\item Euler 10 is clearly worse in all three groups.",
        r"\end{itemize}",
        r"\vfill\scriptsize Means over five classes and variables within each group. Multiplicity is excluded because it is copied from test. These are descriptive shape scores, not calibrated $p$-values.",
        r"\end{frame}",
        "",
    ])

    lines.extend([
        r"\begin{frame}{Generation computational cost}",
        r"\centering\large Full test set: 264,002 jets per method on one node (4 A100 GPUs)",
        r"\vspace{5mm}",
        r"\normalsize",
        r"\begin{tabular}{lrrr}",
        r"\toprule Method & 1-GPU batch of 64 & Full-run walltime & Allocated GPU-hours \\ \midrule",
    ])
    for method, label in (
        ("midpoint100", "Midpoint 100"),
        ("midpoint10", "Midpoint 10"),
        ("euler100", "Euler 100"),
        ("euler10", "Euler 10"),
    ):
        batch_seconds, wall_seconds, _ = GENERATION_COST[method]
        walltime = f"{wall_seconds // 3600:02d}:{wall_seconds // 60 % 60:02d}:{wall_seconds % 60:02d}"
        gpu_hours = 4 * wall_seconds / 3600
        lines.append(f"{label} & {batch_seconds:.3f} s & {walltime} & {gpu_hours:.2f} " + END_ROW)
    lines.extend([
        r"\bottomrule\end{tabular}",
        r"\vspace{5mm}",
        r"\begin{itemize}",
        r"\item Midpoint 10 took about 5.8 times less walltime than Midpoint 100 in these runs.",
        r"\end{itemize}",
        r"\vfill\scriptsize Batch timing: one 64-jet batch after warm-up on one A100; generation kernel only. Full-run walltime: Slurm \texttt{sacct Elapsed}, including startup and I/O, excluding queue wait. Allocated GPU-hours = 4 $\times$ walltime; not measured GPU utilization.",
        r"\par\scriptsize Job IDs: Midpoint 100 = 60519535; Midpoint 10 = 60520641; Euler 100 = 60525742; Euler 10 = 60525740.",
        r"\end{frame}",
        "",
    ])

    lines.append(r"\end{document}")
    TEX.parent.mkdir(parents=True, exist_ok=True)
    TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote {TEX}: 28 slides, 24 source figures")


if __name__ == "__main__":
    main()
