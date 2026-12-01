#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
exec 8>logs/branches.lock
flock -n 8
while ! test -f results/reconstruction.json; do sleep 3; done
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
(
flock 9
/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu code/branches.py
) 9>../image_only_pair_reward_20261128/gpu_20261130.lock
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /private/AGSE_E1_20261110/legacy/env/bin/python -Bu code/verify.py
