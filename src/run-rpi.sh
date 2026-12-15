#!/usr/bin/env bash
# CPU baseline on the Raspberry Pi 4 (test-rpi.py; energy ESTIMATED by PowerJoular): every model.
# Models already evaluated with at least RUNS runs are skipped, so it can be
# interrupted and relaunched with the same command. Run it in tmux, in the Python environment with torch, sinabs and
# PowerJoular, after copying the test frame caches (test-rpi.py --only-cache on a machine with the datasets).
# Usage: bash src/run-rpi.sh [RUNS (default 10)] [OUT_DIR (default src/results/rpi4)]
# Models in src/models; results in <OUT_DIR>.
set -uo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
RUNS=${1:-10}
OUT=${2:-$DIR/results/rpi4}
for dataset in POKERDVS DVSGesture NCALTECH101 NMNIST; do
  echo "[$(date '+%F %T')] $dataset ($RUNS runs)"
  python "$DIR/test-rpi.py" --dataset "$dataset" --models-dir "$DIR/models" --out-dir "$OUT" --runs "$RUNS"
done
echo "[$(date '+%F %T')] done"
