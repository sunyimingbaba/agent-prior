#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 9>logs/queue.lock
flock -n 9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
py=/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python
test "$(sha256sum ../first_round/training/run.py | cut -d' ' -f1)" = c83b96eb6bfc7d7ae0876dc33941a2883aa7e2a22f0054588391c9df481f7d25
patch --batch --silent -o train.py.tmp ../first_round/training/run.py train.patch
mv train.py.tmp train.py
for seed in a b; do
    "$py" -Bu train.py "$seed" r1 >>"logs/train_${seed}_r1.log" 2>&1
done
touch training.done
