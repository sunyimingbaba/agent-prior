#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/private/AGSE_E3_1_rebuild_20261112
mkdir -p logs archives
exec 7>logs/controller.lock
flock -n 7
while [[ ! -f ../models/strict/complete.json || ! -f ../models/new/complete.json ]]; do sleep 3; done
exec 9>"$base/image_only_pair_reward_20261128/gpu_20261130.lock"
flock 9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
"$py" -Bu predict_official.py verify > logs/verify.log 2>&1
for tag in strict new; do
    "$py" -Bu predict_official.py "$tag" >> "logs/$tag.log" 2>&1
done
flock -u 9
touch decode.done
