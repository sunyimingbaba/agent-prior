#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 8>logs/controller.lock
flock -n 8
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
prior=../image_only_pair_reward_20261128
test -e "$prior/selective_scene/cross448/done"
(
    flock 9
    /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu code/force.py
) 9>"$prior/gpu_20261130.lock" >logs/force.log 2>&1 &
gpu=$!
CUDA_VISIBLE_DEVICES='' /private/AGSE_E1_20261110/legacy/env/bin/python -Bu code/score.py >logs/score.log 2>&1 &
cpu=$!
trap 'kill "$cpu" 2>/dev/null || true' EXIT
wait "$gpu"
wait "$cpu"
touch done
