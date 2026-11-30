#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
exec 7>logs/balanced_priority.lock
flock -n 7
until test -f ../detail_recall_validation_20261130/decode/done; do sleep 4; done
exec bash training/queue.sh
