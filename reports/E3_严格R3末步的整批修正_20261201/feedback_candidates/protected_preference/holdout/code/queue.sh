#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p holdout/logs
exec 7>holdout/logs/controller.lock
flock -n 7
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
until test -f training.done; do sleep 3; done
(
    flock 8
    /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu holdout/code/controller.py
) 8>../image_only_pair_reward_20261128/gpu_20261130.lock >>holdout/logs/run.log 2>&1
