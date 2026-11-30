#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 8>logs/train.controller.lock
flock -n 8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
exec 9>../image_only_pair_reward_20261128/gpu_20261130.lock
flock 9
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
for arm in strict new; do
    "$py" -Bu training/run.py "$arm" >>"logs/train_$arm.log" 2>&1
done
touch training.done
