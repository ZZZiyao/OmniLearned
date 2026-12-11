#!/bin/bash
#SBATCH --job-name=j30-cond2
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=07:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-tau-ablation-%x-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-tau-ablation-%x-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
bash shell/run.sh experiment/jetnet30_tau_condition_ablation/cond_mlp_x2.yaml
