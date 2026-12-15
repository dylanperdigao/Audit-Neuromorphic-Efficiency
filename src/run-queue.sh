#!/usr/bin/env bash
# Runs every study (4 datasets x E=10/100 x THR/LR+THR) on one GPU, longest studies first.
# Launch the same command on several GPUs and they split the queue: a study runs in a single process (train.py
# skips a study that is running elsewhere and exits at once for a finished one), so each GPU takes the next study
# that nobody is running. Can be interrupted and relaunched with the same command.
# 1000 trials per study with the MedianPruner (src/results/optuna, src/checkpoints, src/logs).
# Usage: bash src/run-queue.sh <GPU> [extra train.py args, e.g. --cache-dir /path/to/frames-cache-train]
#        ONLY="NCALTECH101-E100-THRLR DVSGesture-E100-THRLR" bash src/run-queue.sh <GPU>   (only these studies)
# Splitting the search between two servers: on the server that runs everything, write the other server's name to
# <results-dir>/<study>.remote for the studies it will run (train.py skips them); on the other server, use ONLY.
# The GPU is the nvidia-smi number; torch only sees that GPU (cuda:0). OMP_NUM_THREADS defaults to 4.
set -uo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash src/run-queue.sh <GPU> [extra train.py args]"
  exit 1
fi
GPU=$1
shift

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
DIR="$(cd "$(dirname "$0")" && pwd)"
ARGS=(--trials 1000)
LOGS="$DIR/logs"
mkdir -p "$LOGS"

# Longest first (median duration of a full trial on the first server), so the long studies start right away.
QUEUE=(
  "NCALTECH101 100 THR" "NMNIST 100 THRLR" "NMNIST 100 THR" "DVSGesture 100 THR" "NCALTECH101 100 THRLR"
  "DVSGesture 100 THRLR" "NMNIST 10 THR" "NMNIST 10 THRLR" "POKERDVS 100 THRLR" "DVSGesture 10 THR"
  "DVSGesture 10 THRLR" "NCALTECH101 10 THR" "NCALTECH101 10 THRLR" "POKERDVS 100 THR" "POKERDVS 10 THR"
  "POKERDVS 10 THRLR"
)
for ENTRY in "${QUEUE[@]}"; do
  read -r DATASET EPOCHS METHOD <<< "$ENTRY"
  NAME="$DATASET-E$EPOCHS-$METHOD"
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $NAME "* ]]; then
    continue
  fi
  LR=()
  [ "$METHOD" = "THRLR" ] && LR=(--learnlr)
  echo "[$(date '+%F %T')] GPU $GPU: $NAME"
  if ! python "$DIR/train.py" --dataset "$DATASET" --epochs "$EPOCHS" ${LR[@]+"${LR[@]}"} --device cuda:0 "${ARGS[@]}" "$@" \
      2>&1 | tee -a "$LOGS/train-$NAME.log"; then
    echo "[$(date '+%F %T')] GPU $GPU: $NAME FAILED (see $LOGS/train-$NAME.log); next study"
  fi
done
echo "[$(date '+%F %T')] GPU $GPU: queue done"
