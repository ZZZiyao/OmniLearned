#!/bin/bash
#SBATCH --job-name=jetnet30-ng-ft-b64
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=10:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-ng-ft-b64-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-ng-ft-b64-%j.err

set -euo pipefail

cd "$HOME/OmniLearned"
module load pytorch

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

bash shell/run.sh experiment/jetnet30/jetnet30_full_no_global_finetune.yaml
