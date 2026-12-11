#!/bin/bash
# Run one full-test model on all four GPUs inside a Perlmutter allocation.
set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export HDF5_USE_FILE_LOCKING=FALSE
export NCCL_NET_GDR_LEVEL=PHB
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

case_name=${1:?Usage: $0 random_third|cond_mlp_x2}
case "$case_name" in
    random_third) tag=jetnet30_tau_ablation_random_third ;;
    cond_mlp_x2) tag=jetnet30_tau_ablation_cond_mlp_x2 ;;
    *) echo "Unknown full-test case: $case_name" >&2; exit 2 ;;
esac

config=experiment/jetnet30_tau_condition_ablation/ordinary_generation.yaml
outdir="/pscratch/sd/x/xziyao/omnilearned_generation/jetnet30_tau_condition_ablation_midpoint10/$case_name"
if [[ -f "$outdir/validated.json" ]]; then
    echo "Skipping validated $case_name"
    exit 0
fi
mkdir -p "$outdir"
log="$outdir/evaluate-${SLURM_JOB_ID}.log"
echo "Starting $case_name across four GPUs; log: $log"
srun --exclusive --exact --nodes=1 --ntasks=4 --cpus-per-task=16 \
    --gpus-per-task=1 --gpu-bind=none --unbuffered bash -c '
    export RANK=$SLURM_PROCID
    export WORLD_RANK=$SLURM_PROCID
    export LOCAL_RANK=$SLURM_LOCALID
    export WORLD_SIZE=$SLURM_NTASKS
    exec omnilearned evaluate --config "$1" --save-tag "$2" --output_dir "$3"
' bash "$config" "$tag" "$outdir" >"$log" 2>&1

python -B experiment/jetnet30_tau_condition_ablation/validate_ordinary_generation.py \
    --case "$case_name" --outdir "$outdir" --tag "$tag"
