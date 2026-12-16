"""Combine the completed 50-epoch AE comparison into one browsable PDF.

This only reads existing evaluation outputs. It does not retrain or evaluate a model.
Run with a Python environment containing PyMuPDF (``pymupdf``).
"""

from __future__ import annotations

import csv
import re
import textwrap
from pathlib import Path

import pymupdf


HERE = Path(__file__).resolve().parent
ANALYSIS = HERE / "analysis_50ep"
EVAL = Path("/pscratch/sd/x/xziyao/omnilearned_ae_eval_refined")
ORACLE = Path("/pscratch/sd/x/xziyao/omnilearned_ae_eval_oracle")
OUTPUT = ANALYSIS / "JETNET30_AE_LATENT_COMPARISON_50EP_COMPLETE.pdf"
MODELS = ("AE_2x2", "AE_2x4", "AE_2x8", "AE_4x2", "AE_4x4", "AE_4x8")
CLASSES = ("all", "0", "1", "2", "3", "4")
OBSERVABLES = ("jet_pt", "jet_mass", "multiplicity", "tau21", "tau32")
BLUE = (0.11, 0.23, 0.39)
PALE = (0.92, 0.95, 0.98)
GRAY = (0.35, 0.39, 0.43)
PAGE = (842, 595)
MARGIN = 42


def clean_markdown(value: str) -> str:
    value = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", value)
    value = value.replace("**", "").replace("`", "")
    return value


def page_header(page: pymupdf.Page, title: str, subtitle: str = "") -> None:
    width = page.rect.width
    page.draw_rect(pymupdf.Rect(0, 0, width, 48), color=BLUE, fill=BLUE)
    page.insert_text((MARGIN, 31), title, fontname="helv", fontsize=15, color=(1, 1, 1))
    if subtitle:
        page.insert_text((MARGIN, 64), subtitle, fontname="helv", fontsize=9, color=GRAY)


def footer(page: pymupdf.Page, label: str = "") -> None:
    page.insert_text((MARGIN, page.rect.height - 16), label, fontsize=8, color=GRAY)
    page.insert_text((page.rect.width - 85, page.rect.height - 16), f"Page {page.number + 1}", fontsize=8, color=GRAY)


def add_experiment_notes(doc: pymupdf.Document) -> int:
    """One concise content page, not a title or section-divider page."""
    page = doc.new_page(width=1008, height=720)
    page.insert_text((55, 53), "JetNet30 AE latent-size comparison | 50 epochs", fontsize=20, color=BLUE)
    page.draw_line((55, 68), (953, 68), color=(0.75, 0.80, 0.85), width=0.8)
    y = 105

    def line(value: str, *, heading: bool = False) -> None:
        nonlocal y
        page.insert_text((55 if heading else 72, y), value,
                         fontsize=12 if heading else 10.5,
                         fontname="hebo" if heading else "helv",
                         color=BLUE if heading else (0, 0, 0))
        y += 30 if heading else 24

    line("Input", heading=True)
    line("JetNet30: up to 30 particles per jet; each particle has 4 stored features:")
    line("relative eta, relative phi, log(pT), log(E). Padding is excluded with the particle mask.")
    line("The five dataset labels are gluon, light quark, top, W and Z; labels are used for evaluation splits.")
    y += 12
    line("Shared training configuration", heading=True)
    line("YAMLs: AE_2x2, AE_2x4, AE_2x8, AE_4x2, AE_4x4, AE_4x8 (this experiment folder).")
    line("Baseline: configs/jetnet30_small_encoder_scratch.yaml; this comparison uses 50 epochs.")
    line("Deterministic AE (mode=encoder), small PET: hidden width 128, 8 body blocks, 2 decoder blocks.")
    line("Config batch=64, 50 epochs, LR=5e-5, Lion, cosine schedule, EMA=0.999, seed=42, FP32, 4 A100 GPUs.")
    line("Same JetNet30 train/validation/test splits. Loss = OT matching + EMD + MET/HT; no diffusion.")
    y += 12
    line("Comparison and evaluation", heading=True)
    line("Six latent shapes K x D: 2x2, 2x4, 2x8, 4x2, 4x4 and 4x8 (4 to 32 scalar values).")
    line("K also changes the PET body learnable-token count; D changes latent features per token.")
    line("Best validation checkpoint + EMA; 264,002 common test jets; predicted mask threshold fixed on validation.")
    line("Recompute jet pT, mass, multiplicity, tau21 and tau32 from reconstructed particles.")
    line("Plots show original + all six AEs for pooled test jets and each class; chi-square uses shared bins.")
    line("Curves: empirical distributions. Chi-square CI: 300 paired bootstrap draws; no p-value.")
    page.insert_text((55, 682),
                     "Sources: AE_*.yaml, resolved_*.json, src/omnilearned/dataloader.py, observables.py",
                     fontsize=8, color=GRAY)
    return page.number + 1


def add_cover(doc: pymupdf.Document) -> int:
    page = doc.new_page(width=PAGE[0], height=PAGE[1])
    page.draw_rect(page.rect, color=(1, 1, 1), fill=(1, 1, 1))
    page.draw_rect(pymupdf.Rect(0, 0, PAGE[0], 150), color=BLUE, fill=BLUE)
    page.insert_text((MARGIN, 67), "JetNet30 Autoencoder", fontsize=29, color=(1, 1, 1))
    page.insert_text((MARGIN, 111), "Latent-size comparison | 50 epochs | complete report", fontsize=18, color=(1, 1, 1))
    lines = [
        "Six models: 2x2, 2x4, 2x8, 4x2, 4x4, 4x8",
        "Pure encoder mode; no diffusion or generation training",
        "264,002 common test jets; five physics observables; five jet classes",
        "Predicted-mask primary evaluation; oracle-mask results labeled separately",
        "Includes 81 primary + 36 oracle figure pages and complete numerical tables",
    ]
    y = 205
    for line in lines:
        page.insert_text((MARGIN + 7, y), line, fontsize=13, color=BLUE)
        y += 43
    page.insert_text((MARGIN, 512), "Sources: analysis_50ep/ and /pscratch/sd/x/xziyao/omnilearned_ae_eval_refined/", fontsize=9, color=GRAY)
    page.insert_text((MARGIN, 540), "Generated from existing outputs; all figures retain their original PDF vector content.", fontsize=9, color=GRAY)
    footer(page)
    return page.number + 1


def add_section(doc: pymupdf.Document, name: str, description: str) -> int:
    page = doc.new_page(width=PAGE[0], height=PAGE[1])
    page.draw_rect(page.rect, color=BLUE, fill=BLUE)
    page.insert_text((MARGIN, 215), name, fontsize=29, color=(1, 1, 1))
    for i, line in enumerate(textwrap.wrap(description, 86)):
        page.insert_text((MARGIN, 270 + i * 22), line, fontsize=13, color=(1, 1, 1))
    footer(page, "JetNet30 AE latent comparison")
    return page.number + 1


def add_narrative(doc: pymupdf.Document) -> int:
    """Reflow REPORT.md, replacing its small Markdown tables with the tables below."""
    lines = (ANALYSIS / "REPORT.md").read_text().splitlines()
    page = doc.new_page(width=PAGE[0], height=PAGE[1])
    first_page = page.number + 1
    page_header(page, "Interpretation and methods", "Text from REPORT.md; numerical tables and figures follow")
    y = 87.0
    paragraph: list[str] = []
    in_table = False

    def put(text: str, kind: str = "normal") -> None:
        nonlocal page, y
        if not text:
            return
        text = clean_markdown(text)
        size = 11 if kind == "heading" else 9.3
        font = "hebo" if kind == "heading" else "helv"
        left = MARGIN + (12 if kind == "bullet" else 0)
        chars = 111 if kind == "bullet" else 117
        wrapped = textwrap.wrap(text, chars, break_long_words=False, break_on_hyphens=False) or [""]
        height = (len(wrapped) * (15 if kind == "heading" else 12)) + (7 if kind == "heading" else 5)
        if y + height > page.rect.height - 39:
            footer(page, "Methods and interpretation")
            page = doc.new_page(width=PAGE[0], height=PAGE[1])
            page_header(page, "Interpretation and methods (continued)")
            y = 75
        for line in wrapped:
            page.insert_text((left, y), line, fontsize=size, fontname=font, color=BLUE if kind == "heading" else (0, 0, 0))
            y += 15 if kind == "heading" else 12
        y += 7 if kind == "heading" else 5

    def flush() -> None:
        if paragraph:
            put(" ".join(paragraph))
            paragraph.clear()

    for raw in lines:
        line = raw.strip()
        if line.startswith("|"):
            flush()
            in_table = True
            continue
        if in_table:
            in_table = False
            put("The corresponding numerical table is reproduced in the summary and full-results sections.")
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            flush()
            put(line[3:], "heading")
        elif line.startswith("- "):
            flush()
            put("- " + line[2:], "bullet")
        elif not line:
            flush()
        else:
            paragraph.append(line)
    flush()
    footer(page, "Methods and interpretation")
    return first_page


def add_table(
    doc: pymupdf.Document,
    title: str,
    subtitle: str,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    font_size: float = 8.5,
    row_height: float = 18,
    page_size: tuple[int, int] = PAGE,
) -> int:
    assert len(headers) == len(widths) and all(len(row) == len(headers) for row in rows)
    first = len(doc) + 1
    usable = page_size[0] - 2 * MARGIN
    factor = usable / sum(widths)
    widths = [w * factor for w in widths]
    per_page = int((page_size[1] - 134) // row_height)
    for start in range(0, max(len(rows), 1), per_page):
        page = doc.new_page(width=page_size[0], height=page_size[1])
        page_header(page, title, subtitle + (f" | rows {start + 1}-{min(start + per_page, len(rows))}" if len(rows) > per_page else ""))
        y = 78
        for i, row in enumerate([headers] + rows[start : start + per_page]):
            is_head = i == 0
            if is_head or i % 2 == 0:
                page.draw_rect(pymupdf.Rect(MARGIN - 3, y - 12, page_size[0] - MARGIN + 3, y + 6), color=None, fill=BLUE if is_head else PALE)
            x = MARGIN
            for cell, width in zip(row, widths):
                page.insert_text((x + 2, y), str(cell), fontsize=font_size, fontname="hebo" if is_head else "helv", color=(1, 1, 1) if is_head else (0, 0, 0))
                x += width
            y += row_height
        footer(page, title)
    return first


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(value: str, digits: int = 3) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (ValueError, TypeError):
        return value


def add_numeric_results(doc: pymupdf.Document) -> list[tuple[int, str, int]]:
    toc: list[tuple[int, str, int]] = []
    summary = read_csv(ANALYSIS / "factorial" / "summary.csv")
    toc.append((1, "Pooled test MAE", len(doc) + 1))
    add_table(
        doc,
        "Pooled test MAE",
        "Predicted mask; 264,002 common test jets",
        ["Model", "Latent KxD", "Jet pT", "Mass", "Multiplicity", "tau21", "tau32"],
        [[r["model"], f'{r["num_tokens"]}x{r["latent_dim"]}',
          fmt(r["jet_pt_mae"]), fmt(r["jet_mass_mae"]), fmt(r["multiplicity_mae"]),
          fmt(r["tau21_mae"]), fmt(r["tau32_mae"])] for r in summary],
        [100, 95, 95, 95, 110, 95, 95],
        font_size=9.5,
        row_height=29,
    )

    toc.append((1, "Predicted versus oracle mask metrics", len(doc) + 1))
    add_table(
        doc,
        "Predicted vs oracle mask",
        "Oracle uses test-truth multiplicity and is only a diagnostic, not a deployable result",
        ["Model", "Observable", "Pred MAE", "Oracle MAE", "Pred RMSE", "Oracle RMSE",
         "Pred bias", "Oracle bias", "Pred Pearson", "Oracle Pearson"],
        [[r["model"], obs, fmt(r[f"{obs}_mae"]), fmt(r[f"{obs}_mae_oracle"]),
          fmt(r[f"{obs}_rmse"]), fmt(r[f"{obs}_rmse_oracle"]),
          fmt(r[f"{obs}_bias"]), fmt(r[f"{obs}_bias_oracle"]),
          fmt(r[f"{obs}_pearson"]), fmt(r[f"{obs}_pearson_oracle"])]
         for r in summary for obs in OBSERVABLES],
        [90, 110, 86, 86, 86, 86, 86, 86, 100, 100],
        font_size=8.5, row_height=17, page_size=(1190, 842),
    )

    metrics = read_csv(ANALYSIS / "refined_comparison" / "comparison.csv")
    for cls in CLASSES:
        subset = [r for r in metrics if r["class"] == cls]
        toc.append((1, f"Per-jet metrics: {cls}", len(doc) + 1))
        add_table(
            doc,
            f"Per-jet metrics | {cls}",
            "Predicted mask; paired original vs reconstructed jets; bias = reconstructed - original",
            ["Model", "Observable", "N", "MAE", "RMSE", "Bias", "Pearson", "Spearman", "Invalid orig", "Invalid reco"],
            [[r["model"], r["observable"], r["events"], fmt(r["mae"]), fmt(r["rmse"]), fmt(r["bias"]),
              fmt(r["pearson"]), fmt(r["spearman"]), r["original_invalid"], r["reconstructed_invalid"]] for r in subset],
            [85, 105, 72, 75, 75, 75, 75, 80, 85, 85], font_size=8.5, row_height=17,
            page_size=(1190, 842),
        )

    chi = read_csv(ANALYSIS / "distribution_chi2_uncertainty" / "chi2_uncertainty.csv")
    for cls in CLASSES:
        subset = [r for r in chi if r["class"] == cls]
        toc.append((1, f"Histogram chi-square: {cls}", len(doc) + 1))
        add_table(
            doc,
            f"Histogram chi-square | {cls}",
            "Two-sample descriptive chi-square; paired bootstrap 95% interval (300 draws); no p-value",
            ["Model", "Observable", "N", "chi2/ndf", "95% low", "95% high", "shape chi2", "shape low", "shape high", "ndf"],
            [[r["model"], r["observable"], r["events"], fmt(r["chi2_per_ndf"]),
              fmt(r["chi2_per_ndf_ci95_low"]), fmt(r["chi2_per_ndf_ci95_high"]),
              fmt(r["chi2_shape"], 5), fmt(r["chi2_shape_ci95_low"], 5),
              fmt(r["chi2_shape_ci95_high"], 5), r["ndf"]] for r in subset],
            [90, 115, 76, 88, 88, 88, 91, 91, 91, 44], font_size=8.5, row_height=17,
            page_size=(1190, 842),
        )
    return toc


def append_pdf(doc: pymupdf.Document, path: Path, label: str, toc: list[tuple[int, str, int]], level: int = 1) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    toc.append((level, label, len(doc) + 1))
    with pymupdf.open(path) as source:
        doc.insert_pdf(source)


def main() -> None:
    doc = pymupdf.open()
    toc: list[tuple[int, str, int]] = []
    toc.append((1, "Experiment notes", add_experiment_notes(doc)))
    append_pdf(doc, ANALYSIS / "loss_components_50ep.pdf",
               "AE total and three loss terms: train / validation", toc)

    for cls in CLASSES:
        append_pdf(doc, ANALYSIS / "all_model_overlays" / f"overlays_{cls}.pdf",
                   f"Original + six AE models | {cls}", toc)

    doc.set_toc(toc)
    doc.set_metadata({
        "title": "JetNet30 AE latent-size comparison: loss and distribution overlays",
        "author": "OmniLearned experiment",
        "subject": "Loss curves and 30 original-plus-six-model distribution overlays with chi-square",
    })
    doc.save(OUTPUT, garbage=4, deflate=True)
    print(f"Wrote {OUTPUT} | {len(doc)} pages | {OUTPUT.stat().st_size / 1024 / 1024:.1f} MiB")


if __name__ == "__main__":
    main()
