"""Build the class-wise binned shape comparison for the four JetNet30 models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
from compare_jetnet30_generation_chi2 import build_comparison
from plot_jetnet30_models import OUTPUT, SAMPLES


if __name__ == "__main__":
    build_comparison(OUTPUT, SAMPLES)
