#!/bin/bash
set -euo pipefail
stage=/private/AGSE_E3_1_rebuild_20261112/image_only_pair_reward_20261128
candidates=/private/AGSE_E3_1_rebuild_20261112/image_only_candidates_20261130
cd "$stage/selective_scene/cross448"
exec 8>logs/continuation.lock
flock -n 8
until test -f "$stage/policy_average/done" && test -s "$candidates/records/118/complete.json"; do sleep 10; done
exec 9>"$stage/gpu_20261130.lock"
flock 9
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTORCH_ALLOC_CONF=expandable_segments:True
date
"$py" -Bu code/generate.py verify >logs/verify.continuation.log 2>&1
for tag in a_r2_none a_strict_none b_r2_none b_strict_none; do
  "$py" -Bu code/generate.py "$tag" >"logs/$tag.continuation.log" 2>&1
done
touch done
date
