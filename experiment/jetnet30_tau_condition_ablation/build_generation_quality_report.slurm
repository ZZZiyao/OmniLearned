#!/bin/bash
#SBATCH --job-name=j30-tau-quality
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/pscratch/sd/x/xziyao/j30-tau-quality-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/j30-tau-quality-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export PYTHONPATH=/global/u1/x/xziyao/OmniLearned/.local_deps/jetnet_tau${PYTHONPATH:+:$PYTHONPATH}
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/j30-tau-quality-matplotlib
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -B experiment/jetnet30_tau_condition_ablation/build_generation_quality_report.py \
    --workers 8 --chunk-size 512
