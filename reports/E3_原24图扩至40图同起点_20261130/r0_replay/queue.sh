set -euo pipefail
cd "$(dirname "$0")/.."
for t in b c; do
 until test -f "../joint_extended40_${t}_20261130/decode/done"; do sleep 5; done
done
exec 9>../image_only_pair_reward_20261128/gpu_20261130.lock
flock 9
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
/private/AGSE_E1_20261110/e1_prior_compat_20261111/venv/bin/python -Bu r0_replay/replay.py
