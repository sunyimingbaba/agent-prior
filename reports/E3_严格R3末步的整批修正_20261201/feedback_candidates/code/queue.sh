#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 8>logs/controller.lock
flock -n 8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
gpu=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
cpu=/private/AGSE_E1_20261110/legacy/env/bin/python
(
    flock 9
    "$gpu" -Bu code/sample.py
) 9>../image_only_pair_reward_20261128/gpu_20261130.lock >logs/sample.log 2>&1 &
sampler=$!
CUDA_VISIBLE_DEVICES='' "$cpu" -Bu code/project.py >logs/project.log 2>&1 &
projector=$!
trap 'kill "$projector" 2>/dev/null || true' EXIT
wait "$sampler"
wait "$projector"
CUDA_VISIBLE_DEVICES='' "$cpu" -Bu code/score.py >logs/score.log 2>&1
test -s evaluation/summary.json
touch complete
