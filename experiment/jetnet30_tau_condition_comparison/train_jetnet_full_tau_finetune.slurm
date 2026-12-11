#!/bin/bash
#SBATCH --job-name=jetnet30-full-tau-ft
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=10:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-full-tau-ft-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-full-tau-ft-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
bash shell/run.sh experiment/jetnet30/jetnet30_full_tau_finetune.yaml
