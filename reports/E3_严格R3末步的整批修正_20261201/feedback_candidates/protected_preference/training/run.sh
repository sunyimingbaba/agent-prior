#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
exec 8>logs/controller.lock
flock -n 8
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
for mode in ref rank protected; do
 if [ "$mode" = ref ] && [ -f ref.json ]; then continue; fi
 if [ -f "models/$mode/complete.json" ]; then continue; fi
 flock ../image_only_pair_reward_20261128/gpu_20261130.lock "$py" -Bu training/dpo.py "$mode" >>"logs/$mode.log" 2>&1
done
CUDA_VISIBLE_DEVICES= "$py" -Bu training/compare.py > logs/compare.log 2>&1
touch training.done
