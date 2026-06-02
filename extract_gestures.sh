#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHONPATH=. .venv/bin/python scripts/extract_gesture_clips.py \
  --manifest data/raw/manifest.csv \
  --out-dir data/processed/gestures \
  --sequence-length 30 \
  --stride 10
