#!/bin/bash
#SBATCH --job-name=jetnet30-tau-ft-mid10
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/evaluate-jetnet30-tau-ft-mid10-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/evaluate-jetnet30-tau-ft-mid10-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
bash shell/evaluate.sh experiment/jetnet30/evaluate_jetnet30_full_tau_finetune.yaml
