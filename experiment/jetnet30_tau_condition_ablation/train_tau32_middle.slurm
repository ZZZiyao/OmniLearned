#!/bin/bash
#SBATCH --job-name=j30-t32-md
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-tau-ablation-%x-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-tau-ablation-%x-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
python -B experiment/jetnet30_tau_condition_ablation/prepare_selections.py
bash shell/run.sh experiment/jetnet30_tau_condition_ablation/tau32_middle.yaml
