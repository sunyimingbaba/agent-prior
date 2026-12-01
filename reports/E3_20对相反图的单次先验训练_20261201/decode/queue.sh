#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 7>logs/controller.lock
flock -n 7
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
for arm in rank pair; do
  until test -f "../batches/a/models/$arm/complete.json"; do sleep 3; done
  if [ ! -f "runs/a/$arm/complete.json" ]; then
    (
      flock 9
      /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu run.py "$arm" >>"logs/$arm.log" 2>&1
    ) 9>../../image_only_pair_reward_20261128/gpu_20261130.lock
  fi
done
touch logs/done
