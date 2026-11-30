#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 7>logs/controller.lock
flock -n 7
base=/private/AGSE_E3_1_rebuild_20261112
until test -f "$base/detail_balanced24_20261130/training.done"; do sleep 5; done
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
for arm in strict new; do
 (
  flock 9
  "$py" -Bu run_balanced.py "$arm"
 ) 9>"$base/image_only_pair_reward_20261128/gpu_20261130.lock" >>"logs/$arm.log" 2>&1
done
touch done
