#!/bin/bash
#SBATCH --job-name=j30-tau-mech-pdf
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/pscratch/sd/x/xziyao/j30-tau-mech-pdf-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/j30-tau-mech-pdf-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/j30-tau-mech-matplotlib
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -B experiment/jetnet30_tau_condition_ablation/build_generation_quality_report.py --render-only
