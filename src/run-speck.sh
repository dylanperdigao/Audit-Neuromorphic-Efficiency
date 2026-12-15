#!/usr/bin/env bash
# Evaluates on the Speck every model available in src/models (all datasets), to leave it running unattended.
# - Reads the test events exported by export-test-events.py (needs neither the datasets nor tonic).
# - Before evaluating a model, runs test-speck.py --sync-check: confirms on the chip that the barrier catches every
#   spike of each sample (comparison with a long-wait reference). If it fails, the model is not evaluated.
# - Runs per model: RUNS (default 5); N-MNIST uses NMNIST_RUNS (default RUNS; ~3.7 h per run on the Mac: 10 000
#   samples with the state reset of ~52k neurons).
# - Skips models already evaluated with at least that many runs (same model file, by hash, and same protocol
#   version). Asking for more runs than were done only runs the missing ones; a new or re-exported model, or one
#   evaluated with an earlier protocol version, is evaluated from scratch.
# - If a model fails, it is logged and the next one starts. Can be interrupted and relaunched with the same command
#   (runs finished before the interruption are kept; only the interrupted run is redone).
# - Models from src/models; results in src/results/speck; logs in src/logs.
# Usage: bash src/run-speck.sh [EVENTS_DIR]             (default src/test-events)
#        DATASETS="POKERDVS NCALTECH101" bash src/run-speck.sh   (only these datasets, in this order)
#        RUNS=10 bash src/run-speck.sh                   (more runs for the models already evaluated)
#        PYTHON=~/miniforge3/envs/speck/bin/python bash src/run-speck.sh
set -uo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
EVENTS=${1:-$DIR/test-events}
PY=${PYTHON:-python}
RUNS=${RUNS:-5}
NMNIST_RUNS=${NMNIST_RUNS:-$RUNS}
PROTOCOL=$("$PY" -c "import re, sys; print(re.search(r'^PROTOCOL_VERSION = (\d+)', open(sys.argv[1]).read(), re.M).group(1))" "$DIR/test-speck.py")
MODELS="$DIR/models"
OUT="$DIR/results/speck"
LOGS="$DIR/logs"
mkdir -p "$LOGS" "$OUT/.done"

if ! "$PY" -c "import samna, sys; d = samna.device.get_all_devices(); print('Devkits:', d); sys.exit(0 if d else 1)"; then
  echo "Speck not found (connected? USB permissions?). Nothing was run."
  exit 1
fi

FAILED=()
for DATASET in ${DATASETS:-POKERDVS NCALTECH101 DVSGesture NMNIST}; do
  if [ ! -f "$EVENTS/$DATASET/index.json" ]; then
    echo "[$(date '+%F %T')] $DATASET: no exported events in $EVENTS; skipping"
    continue
  fi
  WANT=$RUNS
  [ "$DATASET" = "NMNIST" ] && WANT=$NMNIST_RUNS
  for MODEL_PATH in "$MODELS"/"$DATASET"-*.pth; do
    [ -e "$MODEL_PATH" ] || continue
    MODEL=$(basename "$MODEL_PATH" .pth)
    HASH=$("$PY" -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())" "$MODEL_PATH")
    DONE="$OUT/.done/SPECK-$MODEL.sha256"
    LOG="$LOGS/speck-$MODEL.log"
    FIRST=0
    if [ -f "$DONE" ]; then
      read -r DONE_HASH DONE_RUNS DONE_PROTOCOL < "$DONE"
      if [ "$DONE_HASH" = "$HASH" ] && [ "${DONE_PROTOCOL:-1}" = "$PROTOCOL" ]; then
        if [ "$DONE_RUNS" -ge "$WANT" ]; then
          echo "[$(date '+%F %T')] $MODEL: already evaluated ($DONE_RUNS runs, protocol $PROTOCOL); skipping"
          continue
        fi
        FIRST=$DONE_RUNS
      fi
    fi
    echo "[$(date '+%F %T')] $MODEL: barrier check on the chip (log $LOG)"
    if ! "$PY" "$DIR/test-speck.py" --dataset "$DATASET" --model "$MODEL" --models-dir "$MODELS" --out-dir "$OUT" \
        --events-dir "$EVENTS" --sync-check >> "$LOG" 2>&1; then
      echo "    barrier check FAILED (see $LOG); model not evaluated"
      FAILED+=("$MODEL")
      continue
    fi
    grep -E "^$MODEL: (OK|FAILED)" "$LOG" | tail -n 1 | sed "s/^/    /"
    if [ "$FIRST" -gt 0 ]; then
      echo "[$(date '+%F %T')] $MODEL: adding runs $((FIRST + 1))-$WANT"
    else
      echo "[$(date '+%F %T')] $MODEL: evaluating ($WANT runs)"
    fi
    if "$PY" "$DIR/test-speck.py" --dataset "$DATASET" --model "$MODEL" --models-dir "$MODELS" --out-dir "$OUT" \
        --runs "$WANT" --first-run "$FIRST" --events-dir "$EVENTS" >> "$LOG" 2>&1; then
      echo "$HASH $WANT $PROTOCOL" > "$DONE"
      grep -E "run [0-9]+: acc" "$LOG" | tail -n "$((WANT - FIRST))" | sed "s/^/    /"
      grep -q "^WARNING: $MODEL" "$LOG" && echo "    WARNING: some runs have spikes from other samples (see $LOG)"
    else
      echo "    FAILED (see $LOG)"
      FAILED+=("$MODEL")
    fi
  done
done

echo "[$(date '+%F %T')] Done. Results in $OUT (SPECK-<model>.csv, preds/, *-layers.csv, *-synccheck.csv)."
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "Failed: ${FAILED[*]}"
  exit 1
fi
