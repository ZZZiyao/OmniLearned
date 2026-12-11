#!/bin/bash
#SBATCH --job-name=j30-tau-mech
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --time=00:50:00
#SBATCH --array=0-5%2
#SBATCH --output=/pscratch/sd/x/xziyao/j30-tau-mech-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/j30-tau-mech-%A_%a.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export PYTHONPATH=/global/u1/x/xziyao/OmniLearned/.local_deps/jetnet_tau${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cases=(tau32_low tau32_middle tau32_high tau21_low tau21_middle tau21_high)
python -B experiment/jetnet30_tau_condition_ablation/probe_tau_mechanisms.py \
    --case "${cases[$SLURM_ARRAY_TASK_ID]}" \
    --anchors-per-class 8 \
    --draws 1
