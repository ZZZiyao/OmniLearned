#!/bin/bash
#SBATCH --job-name=jetnet-ae-smoke
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:25:00
#SBATCH --output=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/smoke-%j.out
#SBATCH --error=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/smoke-%j.err

set -euo pipefail
if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
    echo "Usage: sbatch smoke.slurm AE_2x2|AE_2x4|AE_2x8|AE_4x2|AE_4x4|AE_4x8 [steps]" >&2
    exit 2
fi
case "$1" in AE_2x2|AE_2x4|AE_2x8|AE_4x2|AE_4x4|AE_4x8) ;; *) exit 2 ;; esac
module load pytorch
cd /global/u1/x/xziyao/OmniLearned
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
srun -n 1 python -B experiment/jetnet30_ae_latent_comparison/smoke.py \
    experiment/jetnet30_ae_latent_comparison/"$1".yaml --steps "${2:-1}"
