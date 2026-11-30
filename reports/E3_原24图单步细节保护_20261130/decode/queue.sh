#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 7>logs/controller.lock
flock -n 7
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
for tag in strict new guard; do
 if [ "$tag" = guard ]; then touch endpoints.done; until test -f ../training.done; do sleep 4; done; fi
 (
 flock 9
 /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu run.py "$tag"
 ) 9>/private/AGSE_E3_1_rebuild_20261112/image_only_pair_reward_20261128/gpu_20261130.lock >> "logs/$tag.log" 2>&1
done
touch done
