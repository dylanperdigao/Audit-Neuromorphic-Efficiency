#!/usr/bin/env bash
# GPU evaluation (test-gpu.py) of several datasets on one GPU, measured only in a clean state: waits until
# that GPU is in exclusive-process mode (sudo nvidia-smi -i <GPU> -c 3), at the given power limit
# (sudo nvidia-smi -i <GPU> -pl <W>) and with no process on it, runs the preflight once (energy counter, this process on
# the measured GPU) and then each dataset in order. Run it in tmux; release the GPU afterwards with sudo nvidia-smi -i <GPU> -c 0.
# The paper's GPU results: RTX A6000 at its stock limit (300 W), 10 runs:
#   bash src/run-gpu-eval.sh 0 300.00 src/results/gpu-300W 10 POKERDVS NMNIST
#   bash src/run-gpu-eval.sh 3 300.00 src/results/gpu-300W 10 DVSGesture NCALTECH101
# Usage: bash src/run-gpu-eval.sh <GPU> <LIMIT_W, e.g. 300.00> <OUT_DIR> <RUNS> <DATASET>...
# Models in src/models; results in <OUT_DIR>.
set -uo pipefail

if [ $# -lt 5 ]; then
  echo "Usage: bash src/run-gpu-eval.sh <GPU> <LIMIT_W> <OUT_DIR> <RUNS> <DATASET>..."
  exit 1
fi
DIR="$(cd "$(dirname "$0")" && pwd)"
GPU=$1 LIMIT=$2 OUT=$3 RUNS=$4
shift 4
mkdir -p "$OUT"
echo "[$(date '+%F %T')] waiting for GPU $GPU at $LIMIT W, in exclusive-process mode and idle"
until read -r mode limit < <(nvidia-smi -i "$GPU" --query-gpu=compute_mode,power.limit --format=csv,noheader,nounits | tr -d ",") \
    && [ "$mode" = "Exclusive_Process" ] && [ "$limit" = "$LIMIT" ] && [ -z "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do
  sleep 30
done
echo "[$(date '+%F %T')] GPU $GPU: $(nvidia-smi -i "$GPU" --query-gpu=name,compute_mode,power.limit --format=csv,noheader)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
[ -f "$OUT/gpu-preflight-gpu$GPU.json" ] || python "$DIR/gpu-preflight.py" --device cuda:0 --out "$OUT/gpu-preflight-gpu$GPU.json"
for dataset in "$@"; do
  echo "[$(date '+%F %T')] GPU $GPU: $dataset ($RUNS runs)"
  python "$DIR/test-gpu.py" --dataset "$dataset" --models-dir "$DIR/models" --out-dir "$OUT" --device cuda:0 --runs "$RUNS"
done
echo "[$(date '+%F %T')] GPU $GPU done; release it with: sudo nvidia-smi -i $GPU -c 0"
