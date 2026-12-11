#!/bin/bash
#SBATCH --job-name=jetnet30-diagnostics
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_generation_comparison/outputs/logs/jetnet30-diagnostics-%j.out
#SBATCH --error=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_generation_comparison/outputs/logs/jetnet30-diagnostics-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
srun -n 1 bash experiment/jetnet30_diagnostics/jetnet30_diagnostics_run.sh "$@"
