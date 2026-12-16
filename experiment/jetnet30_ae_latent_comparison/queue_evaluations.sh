#!/bin/bash
# Submit particle-level reconstruction evaluations for the six completed AEs.
set -euo pipefail
ROOT=/global/u1/x/xziyao/OmniLearned
SCRIPT="$ROOT/experiment/jetnet30_ae_latent_comparison/evaluate.slurm"
OUTPUT_ROOT=${1:-/pscratch/sd/x/xziyao/omnilearned_ae_eval}
MASK_MODE=${2:-predicted}
if [[ "$MASK_MODE" != "predicted" && "$MASK_MODE" != "oracle" ]]; then
    echo "Mask mode must be predicted or oracle" >&2
    exit 2
fi
ORACLE_MASK=0
if [[ "$MASK_MODE" == "oracle" ]]; then ORACLE_MASK=1; fi
for model in AE_2x2 AE_2x4 AE_2x8 AE_4x2 AE_4x4 AE_4x8; do
    checkpoint="/pscratch/sd/x/xziyao/omnilearned_checkpoints/jetnet30_ae_latent_comparison/$model/best_model_jetnet30_ae_${model#AE_}.pt"
    output="$OUTPUT_ROOT/$model"
    if [[ ! -f "$checkpoint" || -e "$output" ]]; then
        echo "Missing checkpoint or existing evaluation output: $checkpoint $output" >&2
        exit 2
    fi
    job=$(sbatch --parsable --export="ALL,EVAL_OUTPUT_ROOT=$OUTPUT_ROOT,EVAL_ORACLE_MASK=$ORACLE_MASK" "$SCRIPT" "$model")
    echo "$model evaluation: $job"
done
