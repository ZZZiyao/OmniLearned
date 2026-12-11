#!/bin/bash
#SBATCH --job-name=jetnet30-class-plots
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_generation_comparison/outputs/logs/jetnet30-class-plots-%j.out
#SBATCH --error=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_generation_comparison/outputs/logs/jetnet30-class-plots-%j.err

set -euo pipefail
cd "$HOME/OmniLearned"
module load pytorch
export PYTHONPATH=/global/u1/x/xziyao/OmniBelle/.local_deps/omnilearned_plot_deps${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python experiment/jetnet30_generation_comparison/plot_jetnet30_generated.py --reuse-cache
