#!/bin/bash
#SBATCH --job-name=jetnet30-tau-comparison
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-tau-comparison-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-tau-comparison-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export PYTHONPATH=/global/u1/x/xziyao/OmniBelle/.local_deps/omnilearned_plot_deps${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python experiment/jetnet30_tau_condition_comparison/plot_jetnet30_tau_comparison.py
python experiment/jetnet30_tau_condition_comparison/compare_jetnet30_tau_chi2.py
python experiment/jetnet30_tau_condition_comparison/plot_jetnet30_tau_class2_wide.py
python experiment/jetnet30_tau_condition_comparison/build_jetnet30_tau_slides.py

module load texlive/2024
cd reports
export TEXMFVAR=${SLURM_TMPDIR:-/tmp}/jetnet30-tau-texmf-var
latexmk -pdf -interaction=nonstopmode -halt-on-error jetnet30_tau_condition_comparison.tex
