#!/bin/bash
# Run inside a four-GPU Perlmutter interactive allocation.
set -euo pipefail

cd /global/u1/x/xziyao/OmniLearned
module load pytorch
export PYTHONPATH=/global/u1/x/xziyao/OmniLearned/.local_deps/jetnet_tau${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cases=(tau32_low tau32_middle tau32_high tau21_low tau21_middle tau21_high)
output=experiment/jetnet30_tau_condition_ablation/outputs/generation
failed=0
for start in 0 4; do
    pids=()
    names=()
    for ((i=start; i<start+4 && i<${#cases[@]}; i++)); do
        case_name=${cases[$i]}
        if [[ -f "$output/$case_name.npz" ]]; then
            echo "Skipping completed $case_name"
            continue
        fi
        log=/pscratch/sd/x/xziyao/jetnet30-tau-interactive-${case_name}-${SLURM_JOB_ID}.out
        echo "Starting $case_name on one GPU; log: $log"
        srun --exclusive --exact --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus=1 --unbuffered \
            python -B experiment/jetnet30_tau_condition_ablation/generate_tau_response.py \
            --case "$case_name" --anchors-per-class 30 --draws 4 --points 5 \
            --seed 42 --nsteps 10 >"$log" 2>&1 &
        pids+=("$!")
        names+=("$case_name")
    done
    for ((i=0; i<${#pids[@]}; i++)); do
        if wait "${pids[$i]}"; then
            echo "Completed ${names[$i]}"
        else
            echo "FAILED ${names[$i]}; inspect its log" >&2
            failed=1
        fi
    done
done
exit "$failed"
