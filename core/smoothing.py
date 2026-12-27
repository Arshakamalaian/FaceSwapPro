"""Temporal smoothing filters to stop face-swap flicker almost for free.

Contains:
- OneEuroFilter: adaptive low-pass filter for 5-point facial landmarks (kps).
  Steady when the head is still (zero jitter), responsive during fast turns.
- EMAStatsSmoother: exponential moving average for LAB color-match statistics
  so skin tone and brightness never pulse between consecutive frames.
"""

from __future__ import annotations

import math
import numpy as np


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * max(dt, 1e-6)
    return r / (r + 1.0)


class OneEuroFilter:
    """Vectorized One-Euro filter for arbitrary NumPy array shapes (e.g. (5, 2) kps)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.08, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def __call__(self, x: np.ndarray, dt: float = 1.0 / 30.0) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self._x_prev is None or self._x_prev.shape != x.shape:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return x.copy()

        dt = max(float(dt), 1e-4)
        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (x - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = (2.0 * math.pi * cutoff * dt) / (2.0 * math.pi * cutoff * dt + 1.0)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


class EMAStatsSmoother:
    """Smooths (mean, std) LAB color statistics across video frames."""

    def __init__(self, alpha: float = 0.25):
        self.alpha = float(np.clip(alpha, 0.02, 1.0))
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    def reset(self) -> None:
        self._mean = None
        self._std = None

    def update(self, mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)
        if self._mean is None or self._std is None:
            self._mean = mean.copy()
            self._std = std.copy()
        else:
            a = self.alpha
            self._mean = a * mean + (1.0 - a) * self._mean
            self._std = a * std + (1.0 - a) * self._std
        return self._mean.copy(), self._std.copy()


class RobustLandmarkTracker:
    """FreeMoCap-style PointGate + Velocity-Decay Gap Fill around OneEuroFilter.

    - Teleportation Gate: rejects impossible 1-frame landmark jumps without a
      scene cut (prevents 1-frame background-face swaps).
    - Velocity-Decay Gap Fill: extrapolates previous landmarks for up to
      `max_gap_frames` on brief detection misses (prevents 1-frame unswapped flashes).
    """

    def __init__(
        self,
        one_euro: OneEuroFilter,
        max_gap_frames: int = 4,
        vel_decay: float = 0.70,
        max_jump_ratio: float = 0.38,
    ):
        self.euro = one_euro
        self.max_gap_frames = max_gap_frames
        self.vel_decay = vel_decay
        self.max_jump_ratio = max_jump_ratio
        self.prev_pts: np.ndarray | None = None
        self.prev_bbox: np.ndarray | None = None
        self.vel: np.ndarray | None = None
        self.gap_count: int = 0

    def reset(self) -> None:
        self.prev_pts = None
        self.prev_bbox = None
        self.vel = None
        self.gap_count = 0
        self.euro.reset()

    def update(
        self,
        raw_bbox: np.ndarray | None,
        raw_pts: np.ndarray | None,
        dt: float,
        *,
        smooth: bool = True,
        scene_cut: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, bool] | None:
        """Return (bbox, kps, is_gap_filled) or None if track is lost."""
        if scene_cut:
            self.reset()

        if raw_pts is None or raw_bbox is None:
            if (
                self.prev_pts is not None
                and self.prev_bbox is not None
                and self.vel is not None
                and self.gap_count < self.max_gap_frames
            ):
                self.gap_count += 1
                self.vel = self.vel * self.vel_decay
                self.prev_pts = self.prev_pts + self.vel
                shift = self.vel.mean(axis=0)
                self.prev_bbox = self.prev_bbox + np.array(
                    [shift[0], shift[1], shift[0], shift[1]], dtype=np.float32
                )
                return self.prev_bbox.copy(), self.prev_pts.copy(), True
            self.reset()
            return None

        raw_pts = np.asarray(raw_pts, dtype=np.float32)
        raw_bbox = np.asarray(raw_bbox, dtype=np.float32)
        face_px = float(max(raw_bbox[2] - raw_bbox[0], raw_bbox[3] - raw_bbox[1]))

        if self.prev_pts is not None and self.gap_count == 0:
            jump_px = float(np.linalg.norm(raw_pts - self.prev_pts, axis=-1).mean())
            if jump_px > max(28.0, face_px * self.max_jump_ratio):
                self.gap_count += 1
                if self.vel is not None and self.prev_bbox is not None:
                    self.vel = self.vel * self.vel_decay
                    self.prev_pts = self.prev_pts + self.vel
                    shift = self.vel.mean(axis=0)
                    self.prev_bbox = self.prev_bbox + np.array(
                        [shift[0], shift[1], shift[0], shift[1]], dtype=np.float32
                    )
                    return self.prev_bbox.copy(), self.prev_pts.copy(), True

        out_pts = self.euro(raw_pts, dt=dt) if smooth else raw_pts.copy()
        self.vel = (out_pts - self.prev_pts) if self.prev_pts is not None else np.zeros_like(out_pts)
        self.prev_pts = out_pts
        self.prev_bbox = raw_bbox.copy()
        self.gap_count = 0
        return self.prev_bbox.copy(), out_pts.copy(), False
