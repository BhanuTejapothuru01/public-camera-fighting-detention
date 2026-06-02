from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np

PAIR_FEATURE_DIM = 12


def bbox_center_xywh(xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = xyxy
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, w, h], dtype=np.float32)


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = max(1e-6, area_a + area_b - inter)
    return float(inter / union)


def keypoint_distance_norm(kpts_a: np.ndarray, kpts_b: np.ndarray, ia: int, ib: int) -> float:
    if kpts_a is None or kpts_b is None:
        return 1.0
    if ia >= len(kpts_a) or ib >= len(kpts_b):
        return 1.0
    pa = kpts_a[ia]
    pb = kpts_b[ib]
    d = np.linalg.norm(pa - pb)
    return float(d)


class InteractionFeatureExtractor:
    """
    Extracts pairwise interaction features from tracked people.
    Returns a fixed feature vector per frame by selecting the highest-risk pair.
    """

    def __init__(self):
        self.prev_centers: Dict[int, np.ndarray] = {}
        self.prev_pair_dists: Dict[Tuple[int, int], float] = {}

    def _person_speed(self, track_id: int, center_xy: np.ndarray) -> float:
        prev = self.prev_centers.get(track_id)
        if prev is None:
            self.prev_centers[track_id] = center_xy
            return 0.0
        speed = float(np.linalg.norm(center_xy - prev))
        self.prev_centers[track_id] = center_xy
        return speed

    def frame_features(
        self,
        boxes_xyxy: np.ndarray,
        track_ids: np.ndarray,
        keypoints_xy: np.ndarray | None,
        frame_w: int,
        frame_h: int,
        top_k_pairs: int = 1,
    ) -> np.ndarray:
        # Per-pair feature layout:
        # [center_dist, iou, speed_a, speed_b, rel_speed, area_ratio,
        #  wrist_to_head_min, wrist_to_wrist, head_to_head, approach_speed,
        #  speed_sum, pair_rank]
        # Final frame vector = concat of top_k pair vectors by risk.
        pair_feature_dim = PAIR_FEATURE_DIM
        default = np.zeros((pair_feature_dim * max(1, top_k_pairs),), dtype=np.float32)
        if len(track_ids) < 2:
            return default

        people: List[Tuple[int, np.ndarray, np.ndarray | None]] = []
        norm = np.array([frame_w, frame_h], dtype=np.float32)
        for i, tid in enumerate(track_ids):
            center = bbox_center_xywh(boxes_xyxy[i])
            kp = keypoints_xy[i] / np.maximum(norm, 1.0) if keypoints_xy is not None else None
            people.append((int(tid), center, kp))

        candidates: List[Tuple[float, np.ndarray]] = []
        pair_count = 0
        for a, b in combinations(range(len(people)), 2):
            pair_count += 1
            tid_a, c_a, kp_a = people[a]
            tid_b, c_b, kp_b = people[b]
            speed_a = self._person_speed(tid_a, c_a[:2] / np.maximum(norm, 1.0))
            speed_b = self._person_speed(tid_b, c_b[:2] / np.maximum(norm, 1.0))

            dist = float(np.linalg.norm((c_a[:2] - c_b[:2]) / np.maximum(norm, 1.0)))
            iou = iou_xyxy(boxes_xyxy[a], boxes_xyxy[b])
            rel_speed = abs(speed_a - speed_b)
            area_ratio = float(
                min(c_a[2] * c_a[3], c_b[2] * c_b[3]) / max(1e-6, max(c_a[2] * c_a[3], c_b[2] * c_b[3]))
            )

            # COCO keypoints: wrists(9,10), nose(0)
            wrist_head_a = min(
                keypoint_distance_norm(kp_a, kp_b, 9, 0),
                keypoint_distance_norm(kp_a, kp_b, 10, 0),
            )
            wrist_head_b = min(
                keypoint_distance_norm(kp_b, kp_a, 9, 0),
                keypoint_distance_norm(kp_b, kp_a, 10, 0),
            )
            wrist_to_head_min = min(wrist_head_a, wrist_head_b)
            wrist_to_wrist = min(
                keypoint_distance_norm(kp_a, kp_b, 9, 9),
                keypoint_distance_norm(kp_a, kp_b, 10, 10),
                keypoint_distance_norm(kp_a, kp_b, 9, 10),
                keypoint_distance_norm(kp_a, kp_b, 10, 9),
            )
            head_to_head = keypoint_distance_norm(kp_a, kp_b, 0, 0)
            speed_sum = speed_a + speed_b

            pair_key = (min(tid_a, tid_b), max(tid_a, tid_b))
            prev_dist = self.prev_pair_dists.get(pair_key, dist)
            approach_speed = max(0.0, prev_dist - dist)
            self.prev_pair_dists[pair_key] = dist

            # Heuristic risk score for selecting primary interacting pair
            risk = (
                (1.0 - dist)
                + 1.5 * iou
                + 0.5 * speed_sum
                + 0.5 * (1.0 - wrist_to_head_min)
                + 0.5 * (1.0 - wrist_to_wrist)
                + 0.4 * approach_speed
            )
            feat = np.array(
                [
                    dist,
                    iou,
                    speed_a,
                    speed_b,
                    rel_speed,
                    area_ratio,
                    wrist_to_head_min,
                    wrist_to_wrist,
                    head_to_head,
                    approach_speed,
                    speed_sum,
                    float(pair_count),
                ],
                dtype=np.float32,
            )
            candidates.append((risk, feat))

        if not candidates:
            return default
        candidates.sort(key=lambda x: x[0], reverse=True)
        selected = candidates[: max(1, top_k_pairs)]
        merged = np.zeros((pair_feature_dim * max(1, top_k_pairs),), dtype=np.float32)
        for i, (_, pair_feat) in enumerate(selected):
            pair_feat[-1] = float(i + 1)  # encode rank instead of raw pair index
            start = i * pair_feature_dim
            merged[start : start + pair_feature_dim] = pair_feat
        return merged


def interaction_feature_dim(top_k_pairs: int) -> int:
    return PAIR_FEATURE_DIM * max(1, top_k_pairs)


def frame_activity_scores(feat: np.ndarray, top_k_pairs: int = 3) -> tuple[float, float, float]:
    """
    Summarize motion / closeness from a frame feature vector.
    Returns (max_speed_sum, max_iou, max_approach_speed).
    """
    dim = PAIR_FEATURE_DIM
    max_speed = 0.0
    max_iou = 0.0
    max_approach = 0.0
    for i in range(max(1, top_k_pairs)):
        start = i * dim
        block = feat[start : start + dim]
        if block.size < dim or float(np.sum(np.abs(block))) < 1e-8:
            continue
        max_speed = max(max_speed, float(block[10]))
        max_iou = max(max_iou, float(block[1]))
        max_approach = max(max_approach, float(block[9]))
    return max_speed, max_iou, max_approach


def is_active_interaction(
    people_count: int,
    motion_score: float,
    iou_score: float,
    approach_score: float,
    min_people: int,
    min_motion: float,
    min_iou: float,
    min_approach: float,
) -> bool:
    """Suppress alerts when scene is static or only one person is visible."""
    if people_count < min_people:
        return False
    if motion_score < min_motion:
        return False
    return iou_score >= min_iou or approach_score >= min_approach or motion_score >= (min_motion * 2.0)


def rolling_sequences(frame_features: List[np.ndarray], sequence_length: int, stride: int) -> np.ndarray:
    if len(frame_features) < sequence_length:
        return np.empty((0, sequence_length, len(frame_features[0]) if frame_features else 0), dtype=np.float32)
    windows = []
    for start in range(0, len(frame_features) - sequence_length + 1, stride):
        windows.append(np.array(frame_features[start : start + sequence_length], dtype=np.float32))
    return np.array(windows, dtype=np.float32)

