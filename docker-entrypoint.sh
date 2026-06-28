#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/outputs/nn_latest.pt}"
BEST_MODEL_PATH="${BEST_MODEL_PATH:-/outputs/nn_best.pt}"

mkdir -p /outputs

# Seed the output checkpoints from any weights baked into the image, but only
# if those seeds actually exist. train.py creates fresh weights when no
# checkpoint is found, so missing seeds are fine - we must NOT let an absent
# file abort the container under `set -e`.
if [[ ! -f "$MODEL_PATH" && -f /workspace/python_ai/nn_latest.pt ]]; then
  cp /workspace/python_ai/nn_latest.pt "$MODEL_PATH"
fi

if [[ ! -f "$BEST_MODEL_PATH" && -f /workspace/python_ai/nn_best.pt ]]; then
  cp /workspace/python_ai/nn_best.pt "$BEST_MODEL_PATH"
fi

exec python python_ai/train.py "$@"
