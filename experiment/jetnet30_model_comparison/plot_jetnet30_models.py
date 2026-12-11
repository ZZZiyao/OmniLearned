"""Compare JetNet30 test jets with four 10-step midpoint model samples.

The generated samples use the same held-out test rows: conditional and
unconditional models, each before and after fine-tuning. All five samples are
checked for matching source rows and class labels before plotting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
from plot_jetnet30_generated import run_comparison


OUTPUT = Path("experiment/jetnet30_model_comparison/outputs")
SAMPLES = {
    "test": ("Test", None, None, None),
    "conditional": ("Conditional", "jetnet30_full_nsteps10", "midpoint", 10),
    "unconditional": ("Unconditional", "jetnet30_full_no_global_nsteps10", "midpoint", 10),
    "conditional_finetune": (
        "Conditional + fine-tune",
        "jetnet30_full_finetune_nsteps10",
        "midpoint",
        10,
    ),
    "unconditional_finetune": (
        "Unconditional + fine-tune",
        "jetnet30_full_no_global_finetune_b64_nsteps10",
        "midpoint",
        10,
    ),
}
COLORS = {
    "test": "#161616",
    "conditional": "#0072B2",
    "unconditional": "#D55E00",
    "conditional_finetune": "#009E73",
    "unconditional_finetune": "#CC79A7",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument(
        "--events-per-rank",
        type=int,
        default=0,
        help="0 uses the full test set; positive values select a small matched subset",
    )
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reuse-cache", action="store_true", help="Replot existing observable caches")
    run_comparison(
        parser.parse_args(),
        samples=SAMPLES,
        colors=COLORS,
        smoke_reference="conditional",
        show_errors=True,
    )


if __name__ == "__main__":
    main()
