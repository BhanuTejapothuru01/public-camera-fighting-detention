#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHONPATH=. .venv/bin/python scripts/infer_interaction.py \
  --weights models/interaction_lstm.pt \
  --source 0 \
  --threshold 0.60 \
  --smooth-window 5 \
  --smooth-trigger-count 4 \
  --fight-gestures-dir data/processed/gestures/fighting_gestures/live_alerts
