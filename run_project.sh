#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHONPATH=. .venv/bin/python scripts/infer_interaction.py \
  --weights models/interaction_lstm.pt \
  --source 0 \
  --threshold 0.75 \
  --smooth-window 9 \
  --smooth-trigger-count 7 \
  --min-people 2 \
  --min-motion 0.012 \
  --min-margin 0.12 \
  --fight-gestures-dir data/processed/gestures/fighting_gestures/live_alerts
