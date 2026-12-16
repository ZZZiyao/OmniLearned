#!/bin/bash
# Submit the six 50-epoch AE runs as independent three-segment chains.
set -euo pipefail
if [[ "${AE_APPROVED:-}" != "1" ]]; then
    echo "Set AE_APPROVED=1 only after the experiment configuration is approved." >&2
    exit 2
fi
ROOT=/global/u1/x/xziyao/OmniLearned
QUEUE="$ROOT/experiment/jetnet30_ae_latent_comparison/queue_segments.sh"
for model in AE_2x2 AE_2x4 AE_2x8 AE_4x2 AE_4x4 AE_4x8; do
    bash "$QUEUE" "$model" 3
done
