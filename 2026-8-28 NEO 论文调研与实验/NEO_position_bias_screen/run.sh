#!/usr/bin/env bash
# Reproduce the committed dataset and analyze existing results. The optional server
# mode requires a reviewed, complete local model snapshot and is not yet validated.
set -euo pipefail
PYTHON="${PYTHON:-python}"
MODE="${1:-check}"
if [[ "$MODE" == "check" ]]; then
  node src/generate_dataset_fallback.mjs
elif [[ "$MODE" == "server" ]]; then
  : "${MODEL_DIR:?Set MODEL_DIR to the reviewed local model snapshot}"
  "$PYTHON" src/run_eval_server.py --model-dir "$MODEL_DIR" --output results/raw_predictions.jsonl
else
  echo "Usage: bash run.sh [check|server]" >&2
  exit 2
fi
if [[ -f results/raw_predictions.jsonl ]]; then
  "$PYTHON" src/analyze.py
fi
