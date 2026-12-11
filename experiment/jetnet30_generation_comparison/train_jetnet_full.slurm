#!/bin/bash
#SBATCH --job-name=jetnet30-full
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-task=1
#SBATCH --time=30:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-full-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-full-%j.err

set -euo pipefail

cd "$HOME/OmniLearned"

module load pytorch

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $(which python)"

# Check GPU and Python environment
srun -n 1 nvidia-smi
srun -n 1 python -c '
import torch
import omnilearned
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA is unavailable"
'

# Run training
bash shell/run.sh experiment/jetnet30/jetnet30_full.yaml

