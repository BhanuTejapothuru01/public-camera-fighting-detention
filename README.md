# CCTV Fight Detection (MVP)

This project helps you detect possible fights from camera videos. It works with webcam, video files, and RTSP camera links. It can draw body pose on screen, track multiple people, and save a short clip when it thinks a fight happened.

Your main files are simple: `scripts/extract_interaction_dataset.py` prepares training data, `scripts/train_interaction.py` trains the model, and `scripts/infer_interaction.py` runs live detection. Put your input videos in `data/raw/`, trained model files in `models/`, and saved alert clips in `logs/events/`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `torch` fails to install, install it first from [pytorch.org](https://pytorch.org/get-started/locally/), then run `pip install -r requirements.txt` again.

You can quickly check if setup is correct:

```bash
.venv/bin/python -c "import torch, cv2, ultralytics, requests; print('all good')"
```

## Add Your Training Videos

Put videos inside `data/raw/` and update `data/raw/manifest.csv`.
Each line has `path,label`.
Use `1` for fight and `0` for non-fight.
Example:

```csv
# path,label
# 1 = fight, 0 = non_fight
data/raw/fight_01.mp4,1
data/raw/fight_02.mp4,1
data/raw/nonfight_01.mp4,0
data/raw/nonfight_02.mp4,0
```

## Train the Model

Step 1: Build training data from videos.

```bash
PYTHONPATH=. .venv/bin/python scripts/extract_interaction_dataset.py \
  --manifest data/raw/manifest.csv \
  --sequence-length 30 \
  --stride 10 \
  --top-k-pairs 3 \
  --yolo-model yolo11n-pose.pt
```

Step 2: Train model using that data.

```bash
PYTHONPATH=. .venv/bin/python scripts/train_interaction.py \
  --features data/processed/interaction_features.npy \
  --labels data/processed/interaction_labels.npy \
  --output models/interaction_lstm.pt
```

## Start Live Webcam Detection

Run this command to start live detection:

```bash
PYTHONPATH=. .venv/bin/python scripts/infer_interaction.py \
  --weights models/interaction_lstm.pt \
  --source 0 \
  --max-det 30 \
  --top-k-pairs 3 \
  --smooth-window 7 \
  --smooth-trigger-count 5 \
  --pre-event-frames 60 \
  --post-event-frames 90 \
  --events-dir logs/events \
  --yolo-model yolo11n-pose.pt
```

Press `q` to close the live window.

## Use Video File or RTSP

For a video file, run:

```bash
PYTHONPATH=. .venv/bin/python scripts/infer_interaction.py --weights models/interaction_lstm.pt --source /path/to/video.mp4
```

For an RTSP stream, run:

```bash
PYTHONPATH=. .venv/bin/python scripts/infer_interaction.py --weights models/interaction_lstm.pt --source "rtsp://user:pass@ip:port/stream"
```

## Run Everything in One Command

After updating `data/raw/manifest.csv`, you can run full flow (extract + train + infer) using:

```bash
./scripts/run_interaction_pipeline.sh
```

You can also pass RTSP (or another source) for the final live step:

```bash
./scripts/run_interaction_pipeline.sh data/raw/manifest.csv "rtsp://user:pass@ip:port/stream"
```

## Check Model Quality (Recommended)

You can test how good your model is on labeled videos using:

```bash
PYTHONPATH=. .venv/bin/python scripts/evaluate_interaction.py \
  --manifest data/raw/manifest.csv \
  --weights models/interaction_lstm.pt \
  --report-out logs/eval/eval_report.json
```

For automatic threshold tuning, run:

```bash
PYTHONPATH=. .venv/bin/python scripts/evaluate_interaction.py \
  --manifest data/raw/manifest.csv \
  --weights models/interaction_lstm.pt \
  --report-out logs/eval/eval_report.json \
  --sweep
```

This writes a JSON report with precision, recall, F1, accuracy, and false alerts per hour.

For full auto-calibration (threshold + smoothing), run:

```bash
PYTHONPATH=. .venv/bin/python scripts/evaluate_interaction.py \
  --manifest data/raw/manifest.csv \
  --weights models/interaction_lstm.pt \
  --report-out logs/eval/eval_report_calibrated.json \
  --calibrate
```

This also prints one recommended live command you can copy and run.

## Helpful Options

You can use `--no-draw-pose` to hide body drawing, `--threshold` to make alerts stricter, `--smooth-window` and `--smooth-trigger-count` to reduce false alerts, `--max-det` to control how many people are tracked, `--events-dir` to choose where clips are saved, and `--webhook-url` to send alerts to your own server.

## Troubleshooting

If webcam does not open on macOS, allow camera access for Cursor in `System Settings -> Privacy & Security -> Camera`. If no person is detected, try lower confidence (example: `--conf 0.25`). If it alerts too often, increase `--threshold` or `--smooth-trigger-count`. If it runs slowly, lower `--max-det` or use a smaller video size.

## Notes

The first run may download YOLO model files automatically. This is an MVP project, so for real production use you should train with more real data and tune settings for your camera location.

# public-camera-fighting-detention
