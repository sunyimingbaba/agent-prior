#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 8>logs/controller.lock
flock -n 8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
base=/private/AGSE_E3_1_rebuild_20261112
gpu=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
cpu=/private/AGSE_E1_20261110/legacy/env/bin/python
"$cpu" -Bu blind_run.py seal
(
    flock 9
    "$gpu" -Bu blind_run.py sample
) 9>"$base/image_only_pair_reward_20261128/gpu_20261130.lock" >>logs/sample.log 2>&1 &
sampler=$!
CUDA_VISIBLE_DEVICES='' "$cpu" -Bu blind_run.py score >>logs/score.log 2>&1 &
scorer=$!
trap 'kill "$scorer" 2>/dev/null || true' EXIT
wait "$sampler"
wait "$scorer"
CUDA_VISIBLE_DEVICES='' "$cpu" -Bu blind_run.py extract >>logs/extract.log 2>&1
