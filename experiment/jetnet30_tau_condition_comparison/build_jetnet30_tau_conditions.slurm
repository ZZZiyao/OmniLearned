#!/bin/bash
#SBATCH --job-name=jetnet30-tau-data
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/jetnet30-tau-data-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/jetnet30-tau-data-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export OMP_NUM_THREADS=1
export PYTHONPATH=/global/u1/x/xziyao/OmniBelle/.local_deps/omnilearned_tau_python${PYTHONPATH:+:$PYTHONPATH}
python experiment/jetnet30_tau_condition_comparison/build_jetnet30_tau_conditions.py
