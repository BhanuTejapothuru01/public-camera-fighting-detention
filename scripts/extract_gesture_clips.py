"""
Export short video clips for each interaction window (gesture moment) in labeled videos.
Clips include white person boxes and pose skeleton, matching live inference style.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from src.fight_detection.interaction_features import InteractionFeatureExtractor, interaction_feature_dim

SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def parse_manifest(path: str) -> list[tuple[str, int]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        video_path, label = line.split(",")
        rows.append((video_path.strip(), int(label.strip())))
    return rows


def _is_valid_point(x: float, y: float) -> bool:
    return not (np.isnan(x) or np.isnan(y) or x <= 0 or y <= 0)


def draw_pose_frame(frame, result) -> np.ndarray:
    boxes = result.boxes
    kpts = result.keypoints
    if boxes is None or boxes.xyxy is None:
        return frame.copy()

    canvas = frame.copy()
    boxes_xyxy = boxes.xyxy.detach().cpu().numpy().astype(int)
    track_ids = boxes.id.detach().cpu().numpy().astype(int) if boxes.id is not None else None
    keypoints_xy = kpts.xy.detach().cpu().numpy() if kpts is not None and kpts.xy is not None else None

    for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)
        pid = int(track_ids[i]) if track_ids is not None and i < len(track_ids) else -1
        label = f"ID {pid}" if pid >= 0 else "Person"
        cv2.putText(canvas, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        if keypoints_xy is None or i >= len(keypoints_xy):
            continue
        person_kpts = keypoints_xy[i]
        for j, (kx, ky) in enumerate(person_kpts):
            if _is_valid_point(kx, ky):
                color = (255, 140, 0) if j in (9, 10, 15, 16) else (0, 220, 255)
                cv2.circle(canvas, (int(kx), int(ky)), 4, color, -1)
        for a, b in SKELETON_EDGES:
            if a >= len(person_kpts) or b >= len(person_kpts):
                continue
            xa, ya = person_kpts[a]
            xb, yb = person_kpts[b]
            if _is_valid_point(xa, ya) and _is_valid_point(xb, yb):
                cv2.line(canvas, (int(xa), int(ya)), (int(xb), int(yb)), (255, 100, 255), 2, cv2.LINE_AA)
    return canvas


def window_intensity(feats: list[np.ndarray]) -> float:
    """Higher = more interaction / motion in the window."""
    if not feats:
        return 0.0
    stacked = np.stack(feats, axis=0)
    return float(np.linalg.norm(stacked) / max(1, len(feats)))


def people_count(result) -> int:
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None:
        return 0
    return len(boxes.xyxy)


def process_video(
    model: YOLO,
    video_path: str,
    label: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    extractor = InteractionFeatureExtractor()
    frames: list[np.ndarray] = []
    overlays: list[np.ndarray] = []
    feats: list[np.ndarray] = []
    people_per_frame: list[int] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_h, frame_w = frame.shape[:2]
        result = model.track(frame, persist=True, verbose=False, conf=args.conf, classes=[0])[0]
        boxes = result.boxes
        kpts = result.keypoints

        if boxes is None or boxes.xyxy is None or boxes.id is None:
            feat = np.zeros((interaction_feature_dim(args.top_k_pairs),), dtype=np.float32)
            people_per_frame.append(0)
        else:
            boxes_xyxy = boxes.xyxy.detach().cpu().numpy()
            track_ids = boxes.id.detach().cpu().numpy().astype(int)
            keypoints_xy = kpts.xy.detach().cpu().numpy() if kpts is not None and kpts.xy is not None else None
            feat = extractor.frame_features(
                boxes_xyxy=boxes_xyxy,
                track_ids=track_ids,
                keypoints_xy=keypoints_xy,
                frame_w=frame_w,
                frame_h=frame_h,
                top_k_pairs=args.top_k_pairs,
            )
            people_per_frame.append(people_count(result))

        frames.append(frame)
        overlays.append(draw_pose_frame(frame, result))
        feats.append(feat)

    cap.release()
    if len(frames) < args.sequence_length:
        return 0

    label_name = "fighting_gestures" if label == 1 else "non_fighting_gestures"
    video_stem = Path(video_path).stem
    target_dir = out_dir / label_name / video_stem
    target_dir.mkdir(parents=True, exist_ok=True)

    windows: list[tuple[int, float, int]] = []
    for start in range(0, len(frames) - args.sequence_length + 1, args.stride):
        end = start + args.sequence_length
        win_feats = feats[start:end]
        win_people = people_per_frame[start:end]
        if np.mean(np.array(win_people) >= 2) < args.min_two_person_ratio:
            continue
        intensity = window_intensity(win_feats)
        if intensity < args.min_intensity:
            continue
        windows.append((start, intensity, end))

    if args.top_k_per_video > 0 and len(windows) > args.top_k_per_video:
        windows.sort(key=lambda x: x[1], reverse=True)
        windows = windows[: args.top_k_per_video]
        windows.sort(key=lambda x: x[0])

    saved = 0
    h, w = frames[0].shape[:2]
    for idx, (start, intensity, end) in enumerate(windows):
        clip_path = target_dir / f"moment_{idx:04d}_i{intensity:.2f}.mp4"
        writer = cv2.VideoWriter(
            str(clip_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )
        for frame_idx in range(start, end):
            writer.write(overlays[frame_idx])
        writer.release()
        saved += 1

    return saved


def main(args: argparse.Namespace) -> None:
    rows = parse_manifest(args.manifest)
    if not rows:
        raise RuntimeError("Manifest is empty.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.yolo_model)

    total = 0
    for video_path, label in tqdm(rows, desc="Extracting gesture clips"):
        total += process_video(model, video_path, label, out_dir, args)

    print(f"Saved {total} gesture clips under: {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export pose gesture moment clips from labeled videos.")
    parser.add_argument("--manifest", default="data/raw/manifest.csv")
    parser.add_argument("--yolo-model", default="yolo11n-pose.pt")
    parser.add_argument("--out-dir", default="data/processed/gestures")
    parser.add_argument("--sequence-length", type=int, default=30, help="Frames per gesture clip")
    parser.add_argument("--stride", type=int, default=10, help="Step between clip start frames")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--top-k-pairs", type=int, default=3)
    parser.add_argument("--min-intensity", type=float, default=0.0, help="Skip low-interaction windows")
    parser.add_argument(
        "--min-two-person-ratio",
        type=float,
        default=0.5,
        help="Fraction of frames in window that must have 2+ people",
    )
    parser.add_argument(
        "--top-k-per-video",
        type=int,
        default=0,
        help="Keep only top N highest-intensity windows per video (0 = keep all)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
