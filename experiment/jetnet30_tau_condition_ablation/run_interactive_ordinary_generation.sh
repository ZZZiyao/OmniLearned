#!/bin/bash
# Run inside a four-GPU Perlmutter interactive allocation. Pass up to four cases.
set -euo pipefail
cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if (( $# < 1 || $# > 4 )); then
    echo "Usage: $0 CASE [CASE ...] (up to four in parallel)" >&2
    exit 2
fi

config=experiment/jetnet30_tau_condition_ablation/ordinary_generation.yaml
base=/pscratch/sd/x/xziyao/omnilearned_generation/jetnet30_tau_condition_ablation_midpoint10
pids=()
names=()
for case_name in "$@"; do
    case "$case_name" in
        tau32_low|tau32_middle|tau32_high|tau21_low|tau21_middle|tau21_high)
            tag="jetnet30_tau_ablation_${case_name}"
            selection="experiment/jetnet30_tau_condition_ablation/outputs/selections/${case_name}/test.npy"
            ;;
        random_third)
            tag=jetnet30_tau_ablation_random_third
            selection=""
            ;;
        cond_mlp_x2)
            tag=jetnet30_tau_ablation_cond_mlp_x2
            selection=""
            ;;
        *) echo "Unknown case: $case_name" >&2; exit 2 ;;
    esac
    outdir="$base/$case_name"
    if [[ -f "$outdir/validated.json" ]]; then
        echo "Skipping validated $case_name"
        continue
    fi
    mkdir -p "$outdir"
    log="$outdir/evaluate-${SLURM_JOB_ID}.log"
    echo "Starting $case_name on one GPU; log: $log"
    (
        srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus=1 --unbuffered \
            omnilearned evaluate --config "$config" --save-tag "$tag" \
            --test-selection "$selection" --output_dir "$outdir" >"$log" 2>&1
        python -B experiment/jetnet30_tau_condition_ablation/validate_ordinary_generation.py \
            --case "$case_name" --outdir "$outdir" --tag "$tag" \
            --selection "$selection"
    ) &
    pids+=("$!")
    names+=("$case_name")
done

failed=0
for ((i=0; i<${#pids[@]}; i++)); do
    if wait "${pids[$i]}"; then
        echo "Completed and validated ${names[$i]}"
    else
        echo "FAILED ${names[$i]}" >&2
        failed=1
    fi
done
exit "$failed"
