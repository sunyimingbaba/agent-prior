#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs
exec 8>logs/controller.lock
flock -n 8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
while ! test -f ../../strict_full40_20261201/feasibility/strict_centroids/holdout/frozen.json; do sleep 3; done
for arm in rank joint; do
 if ! test -f "runs/$arm/complete.json"; then
  flock ../../image_only_pair_reward_20261128/gpu_20261130.lock /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu run.py "$arm" >>"logs/$arm.log" 2>&1
 fi
done
touch decode.done
