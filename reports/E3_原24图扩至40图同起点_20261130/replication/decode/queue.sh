#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
seed="${1:?expected b or c}"
case "$seed" in b|c) ;; *) exit 2 ;; esac
mkdir -p logs
exec 7>logs/controller.lock
flock -n 7
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
until test -f ../models/new/complete.json && test -f ../models/strict/complete.json; do sleep 4; done
(
 flock 9
 for arm in strict new; do
  /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu run.py "$seed" "$arm" >>"logs/$arm.log" 2>&1
 done
) 9>/private/AGSE_E3_1_rebuild_20261112/image_only_pair_reward_20261128/gpu_20261130.lock
touch done
