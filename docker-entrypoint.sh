#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/outputs/nn_latest.pt}"
BEST_MODEL_PATH="${BEST_MODEL_PATH:-/outputs/nn_best.pt}"

mkdir -p /outputs

if [[ ! -f "$MODEL_PATH" ]]; then
  cp /workspace/python_ai/nn_latest.pt "$MODEL_PATH"
fi

if [[ ! -f "$BEST_MODEL_PATH" ]]; then
  cp /workspace/python_ai/nn_best.pt "$BEST_MODEL_PATH"
fi

exec python python_ai/train.py "$@"