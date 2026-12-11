#!/bin/bash
#SBATCH --job-name=jetnet30-tau-response-study
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=00:40:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-tau-response-study-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-tau-response-study-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export PYTHONPATH=/global/u1/x/xziyao/OmniBelle/.local_deps/omnilearned_plot_deps${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -B experiment/jetnet30_tau_response/jetnet30_tau_response.py \
    --output experiment/jetnet30_tau_response/outputs/study/study.npz \
    --anchors-per-class 30 \
    --seeds 4 \
    --points 7 \
    --nsteps 10
