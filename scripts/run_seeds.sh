#!/usr/bin/env bash
# Runs one model type for several seeds; logs to results/logs, metrics to results/runs.
# Usage: bash scripts/run_seeds.sh mlp 0 1 2   |   bash scripts/run_seeds.sh mert 0 1 2
set -euo pipefail
MODEL="$1"; shift
PY="${PYTHON:-python}"
mkdir -p results/logs results/runs
for s in "$@"; do
  name="${MODEL}_seed${s}"
  WANDB_MODE=disabled TQDM_DISABLE=1 "$PY" training/train.py --model-type "$MODEL" \
    --seed "$s" --checkpoint-dir "checkpoints/$name" 2>&1 | tee "results/logs/$name.log"
  cp "checkpoints/$name/metrics.json" "results/runs/$name.json"
done
