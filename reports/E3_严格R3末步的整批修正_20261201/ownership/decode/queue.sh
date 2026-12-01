#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 7>logs/queue.lock
flock -n 7
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
until [ -f ../training.done ]; do sleep 4; done
for arm in rank joint; do
    if [ ! -f "runs/$arm/complete.json" ] && [ ! -f "runs/$arm/reused.json" ]; then
        (
            flock 9
            /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu ../../strict_full40_20261201/decode/run.py "$arm" ownership
        ) 9>../../image_only_pair_reward_20261128/gpu_20261130.lock >>"logs/$arm.log" 2>&1
    fi
done
touch logs/done
