import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

from src.fight_detection.interaction_features import (
    InteractionFeatureExtractor,
    interaction_feature_dim,
    rolling_sequences,
)


def parse_manifest(path: str) -> list[tuple[str, int]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        video_path, label = line.split(",")
        rows.append((video_path.strip(), int(label.strip())))
    return rows


def extract_video_sequences(
    model: YOLO,
    video_path: str,
    label: int,
    sequence_length: int,
    stride: int,
    conf: float,
    top_k_pairs: int,
) -> tuple[np.ndarray, np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    extractor = InteractionFeatureExtractor()
    frame_feats = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_h, frame_w = frame.shape[:2]
        result = model.track(frame, persist=True, verbose=False, conf=conf)[0]
        boxes = result.boxes
        kpts = result.keypoints

        if boxes is None or boxes.xyxy is None or boxes.id is None:
            frame_feats.append(np.zeros((interaction_feature_dim(top_k_pairs),), dtype=np.float32))
            continue

        boxes_xyxy = boxes.xyxy.detach().cpu().numpy()
        track_ids = boxes.id.detach().cpu().numpy().astype(np.int64)
        keypoints_xy = None
        if kpts is not None and kpts.xy is not None:
            keypoints_xy = kpts.xy.detach().cpu().numpy()

        feat = extractor.frame_features(
            boxes_xyxy=boxes_xyxy,
            track_ids=track_ids,
            keypoints_xy=keypoints_xy,
            frame_w=frame_w,
            frame_h=frame_h,
            top_k_pairs=top_k_pairs,
        )
        frame_feats.append(feat)

    cap.release()

    windows = rolling_sequences(frame_feats, sequence_length=sequence_length, stride=stride)
    if len(windows) == 0:
        return (
            np.empty((0, sequence_length, interaction_feature_dim(top_k_pairs)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    labels = np.full((len(windows),), label, dtype=np.int64)
    return windows, labels


def main(args: argparse.Namespace) -> None:
    rows = parse_manifest(args.manifest)
    model = YOLO(args.yolo_model)
    all_x, all_y = [], []

    for video_path, label in tqdm(rows, desc="Videos"):
        x, y = extract_video_sequences(
            model=model,
            video_path=video_path,
            label=label,
            sequence_length=args.sequence_length,
            stride=args.stride,
            conf=args.conf,
            top_k_pairs=args.top_k_pairs,
        )
        if len(x) > 0:
            all_x.append(x)
            all_y.append(y)

    if not all_x:
        raise RuntimeError("No interaction windows extracted. Check videos and detector confidence.")

    features = np.concatenate(all_x, axis=0).astype(np.float32)
    labels = np.concatenate(all_y, axis=0).astype(np.int64)
    Path(args.features_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.labels_out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.features_out, features)
    np.save(args.labels_out, labels)
    print(f"Saved features: {args.features_out}, shape={features.shape}")
    print(f"Saved labels:   {args.labels_out}, shape={labels.shape}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract multi-person interaction sequences from videos.")
    parser.add_argument("--manifest", required=True, help="CSV with video_path,label per line")
    parser.add_argument("--yolo-model", default="yolo11n-pose.pt", help="YOLO pose model path/name")
    parser.add_argument("--sequence-length", type=int, default=30)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--conf", type=float, default=0.35, help="Detector confidence threshold")
    parser.add_argument(
        "--top-k-pairs",
        type=int,
        default=3,
        help="Number of highest-risk interacting pairs to encode per frame",
    )
    parser.add_argument("--features-out", default="data/processed/interaction_features.npy")
    parser.add_argument("--labels-out", default="data/processed/interaction_labels.npy")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())

