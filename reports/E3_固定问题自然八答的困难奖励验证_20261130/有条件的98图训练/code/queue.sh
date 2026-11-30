#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec 8>logs/controller.lock
flock -n 8
gpu=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
until test -s ../../image_only_candidates_20261130/results/summary.json; do sleep 5; done
verdict=$("$gpu" -Bu code/gate.py)
if [[ "$verdict" == skip ]]; then touch skipped; exit 0; fi
[[ "$verdict" == advance ]]
until [[ -f ../selective_scene/cross448/done && -s implementation.sha256 ]]; do sleep 5; done
exec 9>../gpu_20261130.lock
flock 9
sha256sum -c implementation.sha256
test "$("$gpu" -Bu code/gate.py)" = advance
for seed in a b; do
    for arm in r2 strict; do
        "$gpu" -Bu code/train.py "$seed" "$arm" >"logs/train_${seed}_${arm}.log" 2>&1
    done
done
touch training.done
for tag in a_r2 a_strict b_r2 b_strict; do
    "$gpu" -Bu code/predict.py "$tag" >"logs/eval_$tag.log" 2>&1
done
touch evaluation.done
