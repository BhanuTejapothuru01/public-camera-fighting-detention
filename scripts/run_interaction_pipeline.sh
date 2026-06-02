#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing virtualenv python at .venv/bin/python"
  echo "Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

MANIFEST="${1:-data/raw/manifest.csv}"
SOURCE="${2:-0}"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Manifest not found: $MANIFEST"
  exit 1
fi

echo "==> Extracting interaction dataset from: $MANIFEST"
PYTHONPATH=. "$PYTHON" scripts/extract_interaction_dataset.py \
  --manifest "$MANIFEST" \
  --sequence-length 30 \
  --stride 10 \
  --top-k-pairs 3 \
  --yolo-model yolo11n-pose.pt

echo "==> Training interaction model"
PYTHONPATH=. "$PYTHON" scripts/train_interaction.py \
  --features data/processed/interaction_features.npy \
  --labels data/processed/interaction_labels.npy \
  --output models/interaction_lstm.pt

echo "==> Starting live/video inference with source: $SOURCE"
PYTHONPATH=. "$PYTHON" scripts/infer_interaction.py \
  --weights models/interaction_lstm.pt \
  --source "$SOURCE" \
  --top-k-pairs 3 \
  --smooth-window 7 \
  --smooth-trigger-count 5 \
  --pre-event-frames 60 \
  --post-event-frames 90 \
  --events-dir logs/events \
  --yolo-model yolo11n-pose.pt

