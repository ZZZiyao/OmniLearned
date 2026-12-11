#!/bin/bash
set -euo pipefail

cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export OMP_NUM_THREADS=1
per_class=${1:-500}
output_file=${2:-experiment/jetnet30_diagnostics/outputs/samples-${SLURM_JOB_ID:-manual}.h5}

python experiment/jetnet30_diagnostics/jetnet30_diagnostics.py generate \
  --checkpoint /pscratch/sd/x/xziyao/omnilearned_checkpoints/best_model_jetnet30_conditional_full.pt \
  --test /pscratch/sd/x/xziyao/omnilearned_data/jetnet30/test/test_30.h5 \
  --output "$output_file" \
  --per-class "$per_class" --batch-size 64 --nsteps 64 --seed 123
