#!/bin/bash
#SBATCH --job-name=jetnet-ae-4x8
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=4
#SBATCH --time=05:00:00
#SBATCH --output=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/train_AE_4x8-%j.out
#SBATCH --error=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/train_AE_4x8-%j.err

set -euo pipefail
if [[ "${AE_APPROVED:-}" != "1" ]]; then
    echo "Formal AE training is gated: set AE_APPROVED=1 after config approval." >&2
    exit 2
fi
ROOT=/global/u1/x/xziyao/OmniLearned
cd "$ROOT"
module load pytorch
python -B experiment/jetnet30_ae_latent_comparison/run_segment.py \
    experiment/jetnet30_ae_latent_comparison/AE_4x8.yaml
