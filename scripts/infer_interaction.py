import argparse
import shutil
import subprocess
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from time import time

import cv2
import numpy as np
import requests
import torch
from ultralytics import YOLO

from src.fight_detection.interaction_features import (
    InteractionFeatureExtractor,
    frame_activity_scores,
    interaction_feature_dim,
    is_active_interaction,
)
from src.fight_detection.model import PoseSequenceLSTM

# COCO-style skeleton edges for pose keypoints used by YOLO pose models.
SKELETON_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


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


def build_frame_feature(
    frame,
    detector: YOLO,
    extractor: InteractionFeatureExtractor,
    conf_threshold: float,
    top_k_pairs: int,
    max_det: int,
) -> tuple[torch.Tensor, object]:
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
        return torch.zeros((interaction_feature_dim(top_k_pairs),), dtype=torch.float32), result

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
    return torch.from_numpy(raw_feat), result


def predict_sequence(
    model: PoseSequenceLSTM,
    seq: deque,
    device: torch.device,
    sequence_length: int,
    threshold: float,
) -> tuple[str, float, float]:
    if len(seq) < sequence_length:
        return "collecting...", 0.0, 0.0

    x = torch.stack(list(seq), dim=0).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    fight_prob = float(probs[1].item())
    non_fight_prob = float(probs[0].item())
    margin = fight_prob - non_fight_prob
    if fight_prob >= threshold and margin >= 0.0:
        return "fight", fight_prob, margin
    return "non_fight", non_fight_prob, margin


def count_tracked_people(result) -> int:
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None:
        return 0
    return len(boxes.xyxy)


@dataclass
class EventState:
    decision_buffer: deque
    pre_buffer: deque
    recording_frames: list
    recording_left: int
    last_event_time: float
    was_alert: bool = field(default=False)


def should_raise_alert(
    pred_label: str,
    conf: float,
    threshold: float,
    margin: float,
    people_count: int,
    motion_score: float,
    iou_score: float,
    approach_score: float,
    decision_buffer: deque,
    smooth_window: int,
    smooth_trigger_count: int,
    min_people: int,
    min_motion: float,
    min_iou: float,
    min_approach: float,
    min_margin: float,
) -> bool:
    active = is_active_interaction(
        people_count=people_count,
        motion_score=motion_score,
        iou_score=iou_score,
        approach_score=approach_score,
        min_people=min_people,
        min_motion=min_motion,
        min_iou=min_iou,
        min_approach=min_approach,
    )
    is_fight = (
        pred_label == "fight"
        and conf >= threshold
        and margin >= min_margin
        and active
    )
    decision_buffer.append(1 if is_fight else 0)
    return len(decision_buffer) == smooth_window and sum(decision_buffer) >= smooth_trigger_count


def save_event_clip(frames: list, fps: float, width: int, height: int, events_dir: str) -> str | None:
    if not frames:
        return None
    event_dir = Path(events_dir)
    event_dir.mkdir(parents=True, exist_ok=True)
    clip_path = event_dir / f"fight_event_{int(time())}.mp4"
    writer = cv2.VideoWriter(
        str(clip_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, fps),
        (width, height),
    )
    for f in frames:
        writer.write(f)
    writer.release()
    return str(clip_path)


def send_webhook(webhook_url: str, clip_path: str, confidence: float) -> None:
    if not webhook_url:
        return
    payload = {"event": "fight_detected", "confidence": confidence, "clip_path": clip_path}
    try:
        requests.post(webhook_url, json=payload, timeout=3)
    except requests.RequestException:
        pass


def update_event_recording(
    args: argparse.Namespace,
    state: EventState,
    frame,
    conf: float,
    is_alert: bool,
    cap: cv2.VideoCapture,
) -> None:
    state.pre_buffer.append(frame.copy())
    now = time()
    cooldown_ok = (now - state.last_event_time) >= args.cooldown_seconds
    if is_alert and state.recording_left == 0 and cooldown_ok:
        state.recording_frames = list(state.pre_buffer)
        state.recording_left = max(1, args.post_event_frames)
        state.last_event_time = now

    if state.recording_left <= 0:
        return

    state.recording_frames.append(frame.copy())
    state.recording_left -= 1
    if state.recording_left > 0:
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    h, w = frame.shape[:2]
    clip_path = save_event_clip(
        state.recording_frames, fps=fps, width=w, height=h, events_dir=args.events_dir
    )
    if clip_path:
        send_webhook(args.webhook_url, clip_path, conf)
        print(f"Saved event clip: {clip_path}")
        if args.fight_gestures_dir:
            dest_dir = Path(args.fight_gestures_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / Path(clip_path).name
            shutil.copy2(clip_path, dest_path)
            print(f"Copied fighting gesture clip: {dest_path}")
    state.recording_frames = []


def trigger_fight_alert(conf: float, args: argparse.Namespace) -> None:
    print("\n" + "=" * 44)
    print("  FIGHT DETECTED — ALERT")
    print(f"  confidence: {conf:.2f}")
    print("=" * 44 + "\n", flush=True)
    if args.alert_sound:
        sys.stdout.write("\a")
        sys.stdout.flush()
        if args.alert_sound_path:
            sound = Path(args.alert_sound_path)
            if sound.exists():
                subprocess.Popen(
                    ["afplay", str(sound)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )


def draw_fight_alert_overlay(frame, is_alert: bool, pred_label: str, conf: float):
    canvas = frame
    h, w = canvas.shape[:2]
    if is_alert:
        cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (0, 0, 255), 14)
        banner = canvas.copy()
        cv2.rectangle(banner, (0, 0), (w, 90), (0, 0, 180), -1)
        cv2.addWeighted(banner, 0.65, canvas, 0.35, 0, canvas)
        cv2.putText(
            canvas,
            "!!! FIGHTING GESTURE — ALERT !!!",
            (16, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
        gesture_text = "Gesture type: FIGHTING"
        gesture_color = (0, 0, 255)
    else:
        gesture_text = "Gesture type: NON-FIGHTING" if pred_label != "fight" else "Gesture type: possible fight"
        gesture_color = (0, 255, 0) if pred_label != "fight" else (0, 165, 255)

    cv2.putText(
        canvas,
        gesture_text,
        (20, h - 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        gesture_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"score={conf:.2f}",
        (20, h - 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _is_valid_point(x: float, y: float) -> bool:
    return not (np.isnan(x) or np.isnan(y) or x <= 0 or y <= 0)


def _draw_person_box(canvas, box, person_id: int) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)
    label_text = f"ID {person_id}" if person_id >= 0 else "Person"
    cv2.putText(
        canvas,
        label_text,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.circle(canvas, (cx, cy), 4, (255, 255, 0), -1)


def _draw_person_skeleton(canvas, person_kpts: np.ndarray) -> None:
    for j, (kx, ky) in enumerate(person_kpts):
        if not _is_valid_point(kx, ky):
            continue
        joint_color = (255, 140, 0) if j in (9, 10, 15, 16) else (0, 220, 255)
        cv2.circle(canvas, (int(kx), int(ky)), 4, joint_color, -1)

    for a, b in SKELETON_EDGES:
        if a >= len(person_kpts) or b >= len(person_kpts):
            continue
        x_a, y_a = person_kpts[a]
        x_b, y_b = person_kpts[b]
        if not (_is_valid_point(x_a, y_a) and _is_valid_point(x_b, y_b)):
            continue
        cv2.line(
            canvas,
            (int(x_a), int(y_a)),
            (int(x_b), int(y_b)),
            (255, 100, 255),
            2,
            cv2.LINE_AA,
        )


def _draw_people(
    canvas,
    boxes_xyxy: np.ndarray,
    track_ids,
    keypoints_xy,
) -> None:
    for i, box in enumerate(boxes_xyxy):
        person_id = int(track_ids[i]) if track_ids is not None and i < len(track_ids) else -1
        _draw_person_box(canvas, box.tolist(), person_id)
        if keypoints_xy is not None and i < len(keypoints_xy):
            _draw_person_skeleton(canvas, keypoints_xy[i])


def draw_structural_frame(
    frame,
    result,
    pred_label: str,
    conf: float,
):
    boxes = result.boxes
    kpts = result.keypoints
    if boxes is None or boxes.xyxy is None:
        return frame

    canvas = frame.copy()
    boxes_xyxy = boxes.xyxy.detach().cpu().numpy().astype(int)
    track_ids = None
    if boxes.id is not None:
        track_ids = boxes.id.detach().cpu().numpy().astype(int)
    keypoints_xy = None
    if kpts is not None and kpts.xy is not None:
        keypoints_xy = kpts.xy.detach().cpu().numpy()

    _draw_people(
        canvas,
        boxes_xyxy,
        track_ids,
        keypoints_xy,
    )

    person_count = len(boxes_xyxy)
    cv2.putText(
        canvas,
        f"tracked_people={person_count}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    status = f"{pred_label} ({conf:.2f})"
    cv2.putText(canvas, status, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)
    detector = YOLO(args.yolo_model)
    extractor = InteractionFeatureExtractor()

    cap = cv2.VideoCapture(args.source if args.source != "0" else 0)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    seq = deque(maxlen=args.sequence_length)
    state = EventState(
        decision_buffer=deque(maxlen=args.smooth_window),
        pre_buffer=deque(maxlen=max(1, args.pre_event_frames)),
        recording_frames=[],
        recording_left=0,
        last_event_time=0.0,
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        feat, result = build_frame_feature(
            frame, detector, extractor, args.conf, args.top_k_pairs, args.max_det
        )
        seq.append(feat)
        people_count = count_tracked_people(result)
        motion_score, iou_score, approach_score = frame_activity_scores(
            feat.numpy(), top_k_pairs=args.top_k_pairs
        )
        pred_label, conf, margin = predict_sequence(
            model, seq, device, args.sequence_length, args.threshold
        )

        is_alert = should_raise_alert(
            pred_label=pred_label,
            conf=conf,
            threshold=args.threshold,
            margin=margin,
            people_count=people_count,
            motion_score=motion_score,
            iou_score=iou_score,
            approach_score=approach_score,
            decision_buffer=state.decision_buffer,
            smooth_window=args.smooth_window,
            smooth_trigger_count=args.smooth_trigger_count,
            min_people=args.min_people,
            min_motion=args.min_motion,
            min_iou=args.min_iou,
            min_approach=args.min_approach,
            min_margin=args.min_margin,
        )
        if is_alert and not state.was_alert:
            trigger_fight_alert(conf, args)
        state.was_alert = is_alert

        update_event_recording(args, state, frame, conf, is_alert, cap)

        display_frame = (
            draw_structural_frame(
                frame,
                result,
                pred_label,
                conf,
            )
            if not args.no_draw_pose
            else frame.copy()
        )
        display_frame = draw_fight_alert_overlay(display_frame, is_alert, pred_label, conf)
        color = (0, 0, 255) if is_alert else (0, 255, 0)
        cv2.putText(
            display_frame,
            f"{pred_label} ({conf:.2f}) smooth={sum(state.decision_buffer)}/{args.smooth_window}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display_frame,
            f"people={people_count} motion={motion_score:.3f} margin={margin:.2f}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Fight Detection — Fighting vs Non-Fighting", display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run interaction-based fight inference.")
    parser.add_argument("--weights", default="models/interaction_lstm.pt")
    parser.add_argument("--yolo-model", default="yolo11n-pose.pt")
    parser.add_argument("--source", default="0")
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--max-det", type=int, default=20, help="Maximum people to track each frame")
    parser.add_argument("--top-k-pairs", type=int, default=3)
    parser.add_argument("--smooth-window", type=int, default=9)
    parser.add_argument("--smooth-trigger-count", type=int, default=7)
    parser.add_argument(
        "--min-people",
        type=int,
        default=2,
        help="Require at least this many tracked people before fight alert",
    )
    parser.add_argument(
        "--min-motion",
        type=float,
        default=0.012,
        help="Minimum body motion (speed_sum) to allow fight alert",
    )
    parser.add_argument("--min-iou", type=float, default=0.08, help="Min box overlap for close interaction")
    parser.add_argument("--min-approach", type=float, default=0.006, help="Min approach speed between people")
    parser.add_argument(
        "--min-margin",
        type=float,
        default=0.12,
        help="fight_prob - non_fight_prob must be at least this",
    )
    parser.add_argument("--pre-event-frames", type=int, default=60)
    parser.add_argument("--post-event-frames", type=int, default=90)
    parser.add_argument("--cooldown-seconds", type=int, default=20)
    parser.add_argument("--events-dir", default="logs/events")
    parser.add_argument(
        "--fight-gestures-dir",
        default="data/processed/gestures/fighting_gestures/live_alerts",
        help="Copy fight alert clips here (fighting gesture library)",
    )
    parser.add_argument("--webhook-url", default="")
    parser.add_argument(
        "--no-alert-sound",
        action="store_true",
        help="Disable alert beep when fight is detected",
    )
    parser.add_argument(
        "--alert-sound-path",
        default="",
        help="Optional .aiff/.wav path for macOS afplay (empty = terminal beep only)",
    )
    parser.add_argument(
        "--no-draw-pose",
        action="store_true",
        help="Disable drawing person boxes and pose skeleton on output frame",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    cli_args.alert_sound = not cli_args.no_alert_sound
    main(cli_args)

