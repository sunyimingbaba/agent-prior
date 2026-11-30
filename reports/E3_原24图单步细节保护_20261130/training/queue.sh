#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 8>logs/train.controller.lock
flock -n 8
while [ ! -f ../detail_recall_validation_20261130/decode_balanced/done ] || [ ! -f decode/endpoints.done ]; do sleep 3; done
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
exec 9>../image_only_pair_reward_20261128/gpu_20261130.lock
flock 9
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
"$py" -Bu training/run.py guard >>logs/train_guard.log 2>&1
touch training.done
