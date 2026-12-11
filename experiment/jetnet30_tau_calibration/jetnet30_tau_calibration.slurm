#!/bin/bash
#SBATCH --job-name=jetnet30-tau-calibration
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:05:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-tau-calibration-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-tau-calibration-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python -B experiment/jetnet30_tau_calibration/jetnet30_tau_calibration.py --bins 10 --bootstrap 300 --overwrite
