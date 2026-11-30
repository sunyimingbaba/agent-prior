#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag="${1:?margin or new_baseline}"
case "$tag" in new_baseline|margin) ;; *) exit 2 ;; esac
mkdir -p logs
exec 7>"logs/$tag.controller.lock"
flock -n 7
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
for batch in a b c; do
  if [ "$tag" = margin ]; then
    until test -f "../batches/$batch/models/margin/complete.json"; do sleep 3; done
  fi
  if [ ! -e "runs/$batch/$tag/complete.json" ]; then
    (
      flock 9
      /private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu run.py "$batch" "$tag" >>"logs/$tag-$batch.log" 2>&1
    ) 9>/private/AGSE_E3_1_rebuild_20261112/image_only_pair_reward_20261128/gpu_20261130.lock
  fi
done
touch "$tag.done"
