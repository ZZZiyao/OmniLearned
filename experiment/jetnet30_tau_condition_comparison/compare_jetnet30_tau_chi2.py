"""Binned shape scores for the 3-condition baseline and tau models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jetnet30_generation_comparison"))
from compare_jetnet30_generation_chi2 import build_comparison
from plot_jetnet30_tau_comparison import OUTPUT, SAMPLES


if __name__ == "__main__":
    build_comparison(OUTPUT, SAMPLES)
