#!/bin/bash
#SBATCH --job-name=jetnet30-ng-ft-b64-mid10
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/omnilearned_checkpoints/evaluate-jetnet30-ng-ft-b64-mid10-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/omnilearned_checkpoints/evaluate-jetnet30-ng-ft-b64-mid10-%j.err

set -euo pipefail
cd "$HOME/OmniLearned"
bash shell/evaluate.sh experiment/jetnet30/evaluate_jetnet30_full_no_global_finetune_nsteps10.yaml
