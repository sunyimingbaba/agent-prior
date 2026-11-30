#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs records
exec 9>logs/average.lock
flock -n 9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
CUDA_VISIBLE_DEVICES="" "$py" -Bu code/verify.py remote >logs/weight_check.log 2>&1
CUDA_VISIBLE_DEVICES="" "$py" -Bu code/route.py verify >logs/inputs.log 2>&1
until [[ -f ../scene_evidence/done && -f ../cross_replication/done && -f ../semantic_fusion/cross448/done && -f ../selective_scene/cross448/done ]]; do sleep 5; done
for arm in r2 strict; do "$py" -Bu code/route.py "$arm" >"logs/$arm.log" 2>&1; done
touch done
