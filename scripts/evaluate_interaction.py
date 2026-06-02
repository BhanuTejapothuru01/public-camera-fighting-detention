import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.fight_detection.interaction_features import InteractionFeatureExtractor, interaction_feature_dim
from src.fight_detection.model import PoseSequenceLSTM


def parse_manifest(path: str) -> list[tuple[str, int]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        video_path, label = line.split(",")
        rows.append((video_path.strip(), int(label.strip())))
    return rows


def load_model(path: str, device: torch.device) -> PoseSequenceLSTM:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = PoseSequenceLSTM(
        input_size=int(ckpt["feature_dim"]),
        hidden_size=int(ckpt["hidden_size"]),
        num_layers=int(ckpt["num_layers"]),
        num_classes=2,
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model


def frame_feature(
    frame,
    detector: YOLO,
    extractor: InteractionFeatureExtractor,
    conf_threshold: float,
    top_k_pairs: int,
    max_det: int,
) -> torch.Tensor:
    frame_h, frame_w = frame.shape[:2]
    result = detector.track(
        frame,
        persist=True,
        verbose=False,
        conf=conf_threshold,
        max_det=max_det,
        classes=[0],
    )[0]
    boxes = result.boxes
    kpts = result.keypoints

    if boxes is None or boxes.xyxy is None or boxes.id is None:
        return torch.zeros((interaction_feature_dim(top_k_pairs),), dtype=torch.float32)

    boxes_xyxy = boxes.xyxy.detach().cpu().numpy()
    track_ids = boxes.id.detach().cpu().numpy().astype(int)
    keypoints_xy = None
    if kpts is not None and kpts.xy is not None:
        keypoints_xy = kpts.xy.detach().cpu().numpy()

    raw_feat = extractor.frame_features(
        boxes_xyxy=boxes_xyxy,
        track_ids=track_ids,
        keypoints_xy=keypoints_xy,
        frame_w=frame_w,
        frame_h=frame_h,
        top_k_pairs=top_k_pairs,
    )
    return torch.from_numpy(raw_feat)


def collect_video_confidences(
    video_path: str,
    label: int,
    model: PoseSequenceLSTM,
    detector: YOLO,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    duration_sec = (frame_count / fps) if frame_count > 0 else 0.0

    extractor = InteractionFeatureExtractor()
    seq = deque(maxlen=args.sequence_length)
    fight_confs: list[float] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        feat = frame_feature(
            frame=frame,
            detector=detector,
            extractor=extractor,
            conf_threshold=args.conf,
            top_k_pairs=args.top_k_pairs,
            max_det=args.max_det,
        )
        seq.append(feat)

        if len(seq) < args.sequence_length:
            continue

        x = torch.stack(list(seq), dim=0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        fight_confs.append(float(probs[1].item()))

    cap.release()
    return {
        "video_path": video_path,
        "label": label,
        "fight_confs": fight_confs,
        "duration_sec": duration_sec,
        "max_fight_conf": max(fight_confs) if fight_confs else 0.0,
    }


def score_video_from_confidences(
    cache: dict,
    threshold: float,
    smooth_window: int,
    smooth_trigger_count: int,
) -> dict:
    smooth = deque(maxlen=smooth_window)
    alert_frames = 0
    for fight_conf in cache["fight_confs"]:
        smooth.append(1 if fight_conf >= threshold else 0)
        if len(smooth) == smooth_window and sum(smooth) >= smooth_trigger_count:
            alert_frames += 1

    return {
        "video_path": cache["video_path"],
        "label": cache["label"],
        "predicted_label": 1 if alert_frames > 0 else 0,
        "max_fight_conf": cache["max_fight_conf"],
        "frame_predictions": len(cache["fight_confs"]),
        "alert_frames": alert_frames,
        "duration_sec": cache["duration_sec"],
    }


def evaluate_video(
    video_path: str,
    label: int,
    model: PoseSequenceLSTM,
    detector: YOLO,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    cache = collect_video_confidences(video_path, label, model, detector, device, args)
    return score_video_from_confidences(
        cache,
        threshold=args.threshold,
        smooth_window=args.smooth_window,
        smooth_trigger_count=args.smooth_trigger_count,
    )


def compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    accuracy = (tp + tn) / max(1, len(y_true))
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def threshold_sweep(
    caches: list[dict],
    args: argparse.Namespace,
) -> list[dict]:
    sweep_results = []
    for threshold in np.arange(args.sweep_start, args.sweep_end + 1e-9, args.sweep_step):
        video_results = [
            score_video_from_confidences(
                cache,
                threshold=float(threshold),
                smooth_window=args.smooth_window,
                smooth_trigger_count=args.smooth_trigger_count,
            )
            for cache in caches
        ]
        y_true = [r["label"] for r in video_results]
        y_pred = [r["predicted_label"] for r in video_results]
        metrics = compute_binary_metrics(y_true, y_pred)
        total_duration_hours = sum(r["duration_sec"] for r in video_results) / 3600.0
        false_alerts_per_hour = metrics["fp"] / max(1e-9, total_duration_hours)
        sweep_results.append(
            {
                "threshold": float(threshold),
                "metrics": metrics,
                "false_alerts_per_hour": false_alerts_per_hour,
            }
        )
    return sweep_results


def calibrate_grid(
    caches: list[dict],
    args: argparse.Namespace,
) -> dict:
    thresholds = np.arange(args.sweep_start, args.sweep_end + 1e-9, args.sweep_step)
    windows = [int(x.strip()) for x in args.calib_windows.split(",") if x.strip()]
    trigger_counts = [int(x.strip()) for x in args.calib_trigger_counts.split(",") if x.strip()]
    grid_results = []

    for threshold in thresholds:
        for smooth_window in windows:
            for trigger_count in trigger_counts:
                if trigger_count > smooth_window:
                    continue
                video_results = [
                    score_video_from_confidences(
                        cache,
                        threshold=float(threshold),
                        smooth_window=int(smooth_window),
                        smooth_trigger_count=int(trigger_count),
                    )
                    for cache in caches
                ]
                y_true = [r["label"] for r in video_results]
                y_pred = [r["predicted_label"] for r in video_results]
                metrics = compute_binary_metrics(y_true, y_pred)
                total_duration_hours = sum(r["duration_sec"] for r in video_results) / 3600.0
                false_alerts_per_hour = metrics["fp"] / max(1e-9, total_duration_hours)
                score = (
                    metrics["f1"] * args.score_weight_f1
                    + metrics["recall"] * args.score_weight_recall
                    - false_alerts_per_hour * args.score_weight_false_alert_rate
                )
                grid_results.append(
                    {
                        "threshold": float(threshold),
                        "smooth_window": int(smooth_window),
                        "smooth_trigger_count": int(trigger_count),
                        "metrics": metrics,
                        "false_alerts_per_hour": false_alerts_per_hour,
                        "score": score,
                    }
                )

    if not grid_results:
        raise RuntimeError("Calibration grid produced no combinations.")

    best = max(grid_results, key=lambda r: r["score"])
    recommended_command = (
        "PYTHONPATH=. .venv/bin/python scripts/infer_interaction.py "
        f"--weights {args.weights} --source 0 --top-k-pairs {args.top_k_pairs} "
        f"--threshold {best['threshold']:.2f} --smooth-window {best['smooth_window']} "
        f"--smooth-trigger-count {best['smooth_trigger_count']} "
        f"--max-det {args.max_det} --conf {args.conf} --yolo-model {args.yolo_model}"
    )
    return {
        "grid_results": grid_results,
        "best": best,
        "recommended_live_command": recommended_command,
    }


def main(args: argparse.Namespace) -> None:
    rows = parse_manifest(args.manifest)
    if not rows:
        raise RuntimeError("Manifest is empty.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    detector = YOLO(args.yolo_model)

    print(f"Processing {len(rows)} videos (pose + LSTM once per video)...")
    caches = [
        collect_video_confidences(video_path, label, model, detector, device, args)
        for video_path, label in rows
    ]
    video_results = [
        score_video_from_confidences(
            cache,
            threshold=args.threshold,
            smooth_window=args.smooth_window,
            smooth_trigger_count=args.smooth_trigger_count,
        )
        for cache in caches
    ]

    y_true = [r["label"] for r in video_results]
    y_pred = [r["predicted_label"] for r in video_results]
    metrics = compute_binary_metrics(y_true, y_pred)
    total_duration_hours = sum(r["duration_sec"] for r in video_results) / 3600.0
    false_alerts_per_hour = metrics["fp"] / max(1e-9, total_duration_hours)

    report = {
        "config": {
            "threshold": args.threshold,
            "smooth_window": args.smooth_window,
            "smooth_trigger_count": args.smooth_trigger_count,
            "sequence_length": args.sequence_length,
            "top_k_pairs": args.top_k_pairs,
            "max_det": args.max_det,
            "conf": args.conf,
        },
        "metrics": metrics,
        "false_alerts_per_hour": false_alerts_per_hour,
        "video_results": video_results,
    }

    if args.sweep:
        print("Running threshold sweep on cached confidences...")
        report["threshold_sweep"] = threshold_sweep(caches, args)
    if args.calibrate:
        print("Running calibration grid on cached confidences...")
        report["calibration"] = calibrate_grid(caches, args)

    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))

    print(f"Saved report: {out_path}")
    print(
        "precision={:.3f} recall={:.3f} f1={:.3f} accuracy={:.3f} false_alerts_per_hour={:.3f}".format(
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["accuracy"],
            false_alerts_per_hour,
        )
    )
    if args.calibrate:
        best = report["calibration"]["best"]
        print(
            "best_calibration threshold={:.2f} smooth_window={} smooth_trigger_count={} f1={:.3f} false_alerts_per_hour={:.3f}".format(
                best["threshold"],
                best["smooth_window"],
                best["smooth_trigger_count"],
                best["metrics"]["f1"],
                best["false_alerts_per_hour"],
            )
        )
        print(report["calibration"]["recommended_live_command"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate interaction fight model on labeled videos.")
    parser.add_argument("--manifest", required=True, help="CSV with video_path,label per line")
    parser.add_argument("--weights", default="models/interaction_lstm.pt")
    parser.add_argument("--yolo-model", default="yolo11n-pose.pt")
    parser.add_argument("--report-out", default="logs/eval/eval_report.json")
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--top-k-pairs", type=int, default=3)
    parser.add_argument("--max-det", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--smooth-window", type=int, default=7)
    parser.add_argument("--smooth-trigger-count", type=int, default=5)
    parser.add_argument("--sweep", action="store_true", help="Run threshold sweep")
    parser.add_argument("--sweep-start", type=float, default=0.5)
    parser.add_argument("--sweep-end", type=float, default=0.9)
    parser.add_argument("--sweep-step", type=float, default=0.05)
    parser.add_argument("--calibrate", action="store_true", help="Run threshold+smoothing grid calibration")
    parser.add_argument("--calib-windows", default="5,7,9")
    parser.add_argument("--calib-trigger-counts", default="3,4,5,6")
    parser.add_argument("--score-weight-f1", type=float, default=1.0)
    parser.add_argument("--score-weight-recall", type=float, default=0.2)
    parser.add_argument("--score-weight-false-alert-rate", type=float, default=0.005)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())

