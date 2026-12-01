#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
exec 8>logs/controller.lock
flock -n 8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
(
 flock 9
 /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu code/run.py >logs/run.log 2>&1
) 9>../image_only_pair_reward_20261128/gpu_20261130.lock
CUDA_VISIBLE_DEVICES= /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu code/score.py >logs/score.log 2>&1
touch complete
