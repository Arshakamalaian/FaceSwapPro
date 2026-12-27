"""Lightweight temporal face tracker + scene-cut detector.

Why this matters:
Running full-frame RetinaFace (640x640) on every single frame wastes GPU time
and increases landmark jitter. This tracker:
1. Detects full-frame every `detect_interval` frames or when a scene cut occurs.
2. On intermediate frames, tracks the face inside a padded crop around the
   previous bounding box (much smaller, faster, and locked onto the same face).
3. Matches detections by IoU so it doesn't jump to random background faces.
"""

from __future__ import annotations

import cv2
import numpy as np


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


class FaceTracker:
    """Tracks the primary target face across frames using IoU + ROI crop hints."""

    def __init__(self, detect_interval: int = 5, scene_cut_threshold: float = 35.0, max_gap_frames: int = 4):
        self.detect_interval = max(1, int(detect_interval))
        self.scene_cut_threshold = float(scene_cut_threshold)
        self.max_gap_frames = max(1, int(max_gap_frames))
        self.last_bbox: np.ndarray | None = None
        self.last_kps: np.ndarray | None = None
        self.frames_since_full_detect: int = 999
        self.lost_frames: int = 0
        self._prev_thumb: np.ndarray | None = None

    def reset(self) -> None:
        self.last_bbox = None
        self.last_kps = None
        self.frames_since_full_detect = 999
        self.lost_frames = 0
        self._prev_thumb = None

    def check_scene_cut(self, frame_bgr: np.ndarray) -> bool:
        """Fast downscaled mean-absolute-difference scene-cut detector."""
        step = max(1, min(frame_bgr.shape[:2]) // 360)  # 4K: stride before area resize
        thumb = cv2.resize(frame_bgr[::step, ::step], (64, 36), interpolation=cv2.INTER_AREA)
        thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(np.float32)
        is_cut = False
        if self._prev_thumb is not None:
            diff = float(np.mean(np.abs(thumb - self._prev_thumb)))
            if diff >= self.scene_cut_threshold:
                is_cut = True
        self._prev_thumb = thumb
        return is_cut

    def should_full_detect(self) -> bool:
        return (
            self.last_bbox is None
            or self.last_kps is None
            or self.frames_since_full_detect >= self.detect_interval
        )

    def force_full_detect(self) -> None:
        """Make the next frame run full-frame detection (ROI search missed)."""
        self.frames_since_full_detect = self.detect_interval

    def get_roi(self, frame_h: int, frame_w: int, pad_ratio: float = 0.65) -> tuple[int, int, int, int] | None:
        """Return a padded (x1, y1, x2, y2) crop around the last tracked face."""
        if self.last_bbox is None:
            return None
        x1, y1, x2, y2 = self.last_bbox[:4]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        side = max(bw, bh) * (1.0 + 2.0 * pad_ratio)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        rx1 = max(0, int(round(cx - side * 0.5)))
        ry1 = max(0, int(round(cy - side * 0.5)))
        rx2 = min(frame_w, int(round(cx + side * 0.5)))
        ry2 = min(frame_h, int(round(cy + side * 0.5)))
        if (rx2 - rx1) < 32 or (ry2 - ry1) < 32:
            return None
        return rx1, ry1, rx2, ry2

    def pick_best_face(self, detections: list[tuple[np.ndarray, np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Choose the tracked face by highest IoU, or largest area on initial frame."""
        if not detections:
            return None
        if self.last_bbox is None:
            return max(
                detections,
                key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]) * max(0.1, d[2]),
            )
        best = max(detections, key=lambda d: _iou(self.last_bbox, d[0]))
        if _iou(self.last_bbox, best[0]) < 0.12:
            # Don't silently jump to a background face on a brief occlusion — only re-acquire
            # after the previous track has been lost for more than max_gap_frames.
            if self.lost_frames <= self.max_gap_frames:
                self.lost_frames += 1
                return None
            self.lost_frames = 0
            return max(
                detections,
                key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]) * max(0.1, d[2]),
            )
        self.lost_frames = 0
        return best

    def update(self, bbox: np.ndarray, kps: np.ndarray, full_detect: bool) -> None:
        self.last_bbox = bbox.astype(np.float32).copy()
        self.last_kps = kps.astype(np.float32).copy()
        self.lost_frames = 0
        if full_detect:
            self.frames_since_full_detect = 1
        else:
            self.frames_since_full_detect += 1

    def reuse_last(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.last_bbox is None or self.last_kps is None:
            return None
        self.frames_since_full_detect += 1
        return self.last_bbox.copy(), self.last_kps.copy()
