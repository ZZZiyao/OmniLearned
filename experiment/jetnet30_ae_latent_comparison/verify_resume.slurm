#!/bin/bash
#SBATCH --job-name=jetnet-ae-resume-smoke
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:20:00
#SBATCH --output=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/resume-smoke-%j.out
#SBATCH --error=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/resume-smoke-%j.err

set -euo pipefail
module load pytorch
cd /global/u1/x/xziyao/OmniLearned
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
python -B experiment/jetnet30_ae_latent_comparison/verify_resume.py
