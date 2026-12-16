#!/bin/bash
#SBATCH --job-name=jetnet-ae-eval
#SBATCH --account=m5392
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/eval-%j.out
#SBATCH --error=/global/u1/x/xziyao/OmniLearned/experiment/jetnet30_ae_latent_comparison/logs/eval-%j.err

set -euo pipefail
if [[ "$#" -ne 1 ]]; then
    echo "Usage: sbatch evaluate.slurm AE_2x2|AE_2x4|AE_2x8|AE_4x2|AE_4x4|AE_4x8" >&2
    exit 2
fi
case "$1" in AE_2x2|AE_2x4|AE_2x8|AE_4x2|AE_4x4|AE_4x8) ;; *) exit 2 ;; esac
ROOT=/global/u1/x/xziyao/OmniLearned
CHECKPOINT=/pscratch/sd/x/xziyao/omnilearned_checkpoints/jetnet30_ae_latent_comparison/$1/best_model_jetnet30_ae_${1#AE_}.pt
OUTPUT_ROOT=${EVAL_OUTPUT_ROOT:-/pscratch/sd/x/xziyao/omnilearned_ae_eval}
OUTPUT=$OUTPUT_ROOT/$1
if [[ ! -f "$CHECKPOINT" || -e "$OUTPUT" ]]; then
    echo "Missing checkpoint or existing evaluation output: $CHECKPOINT $OUTPUT" >&2
    exit 2
fi
module load pytorch
cd "$ROOT"
export PYTHONPATH="$ROOT/.local_deps/jetnet_tau${PYTHONPATH:+:$PYTHONPATH}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
EVAL_MASK_ARGS=(--calibrate-mask-on-val)
if [[ "${EVAL_ORACLE_MASK:-0}" == "1" ]]; then
    EVAL_MASK_ARGS=(--oracle-mask)
fi
srun -n 1 python -B experiment/jetnet30_ae_latent_comparison/evaluate_reconstruction.py \
    "$CHECKPOINT" "$OUTPUT" "${EVAL_MASK_ARGS[@]}"
