#!/bin/bash
# Queue dependent five-hour chunks after the experiment configuration is approved.
set -euo pipefail
if [[ "${AE_APPROVED:-}" != "1" ]]; then
    echo "Set AE_APPROVED=1 only after the experiment configuration is approved." >&2
    exit 2
fi
if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
    echo "Usage: queue_segments.sh AE_2x2|AE_2x4|AE_2x8|AE_4x2|AE_4x4|AE_4x8 [number_of_chunks]" >&2
    exit 2
fi
case "$1" in AE_2x2|AE_2x4|AE_2x8|AE_4x2|AE_4x4|AE_4x8) ;; *) exit 2 ;; esac
CHUNKS=${2:-3}
if ! [[ "$CHUNKS" =~ ^[1-9][0-9]*$ ]]; then
    echo "number_of_chunks must be positive" >&2
    exit 2
fi
ROOT=/global/u1/x/xziyao/OmniLearned
SCRIPT="$ROOT/experiment/jetnet30_ae_latent_comparison/train_$1.slurm"
PREVIOUS=
for ((i=1; i<=CHUNKS; i++)); do
    if [[ -n "$PREVIOUS" ]]; then
        JOB=$(sbatch --parsable --export=ALL,AE_APPROVED=1 --dependency="afterok:$PREVIOUS" "$SCRIPT")
    else
        JOB=$(sbatch --parsable --export=ALL,AE_APPROVED=1 "$SCRIPT")
    fi
    echo "$1 chunk $i/$CHUNKS: job $JOB"
    PREVIOUS=${JOB%%;*}
done
