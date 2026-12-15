#!/usr/bin/env bash
# Runs one study with K parallel workers (train.py --worker k) on one GPU, each in its own window of a tmux session and
# in the foreground, so that Ctrl-C (SIGINT) in a window stops that worker cleanly (Optuna marks its running trial as
# failed and it does not count towards the budget). Workers of the same study can run on several GPUs of one server
# (the study is one SQLite file, so not across servers). Used for the N-MNIST E=100 studies: 3 workers per
# GPU (about 14.6 GB each on an RTX A6000; only 2 fit on an L40S with torch 2.6).
# Usage: bash src/run-workers.sh <GPU> <DATASET> <EPOCHS> <THR|THRLR> <FIRST_WORKER> <K> [extra train.py args]
#   bash src/run-workers.sh 0 NMNIST 100 THR 0 3     (workers 0-2 on GPU 0)
#   bash src/run-workers.sh 3 NMNIST 100 THR 3 3     (workers 3-5 of the same study on GPU 3)
# TRIALS (default 1000) and OMP_NUM_THREADS (default 4) can be set.
set -uo pipefail

if [ $# -lt 6 ]; then
  echo "Usage: bash src/run-workers.sh <GPU> <DATASET> <EPOCHS> <THR|THRLR> <FIRST_WORKER> <K> [extra train.py args]"
  exit 1
fi
DIR="$(cd "$(dirname "$0")" && pwd)"
GPU=$1 DATASET=$2 EPOCHS=$3 METHOD=$4 FIRST=$5 K=$6
shift 6
LOGS=${LOGS:-$DIR/logs}
mkdir -p "$LOGS"
LR=""
[ "$METHOD" = "THRLR" ] && LR="--learnlr"
EXTRA=$(printf ' %q' "$@")
SESSION="workers-$DATASET-E$EPOCHS-$METHOD-gpu$GPU"
for ((j = 0; j < K; j++)); do
  k=$((FIRST + j))
  CMD="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} python $DIR/train.py"
  CMD+=" --dataset $DATASET --epochs $EPOCHS $LR --trials ${TRIALS:-1000} --device cuda:0 --worker $k$EXTRA"
  CMD+=" >> $LOGS/train-$DATASET-E$EPOCHS-$METHOD-w$k.log 2>&1; exec bash"
  if [ "$j" -eq 0 ]; then
    tmux new-session -d -s "$SESSION" -n "w$k" "$CMD"
  else
    tmux new-window -t "$SESSION" -n "w$k" "$CMD"
  fi
  sleep 15  # one worker at a time opens the study and loads the training frames
done
echo "tmux session $SESSION: workers $FIRST-$((FIRST + K - 1)) on GPU $GPU (logs in $LOGS/train-$DATASET-E$EPOCHS-$METHOD-w<k>.log)"
