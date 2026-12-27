"""Multi-angle Yaw-indexed Face Atlas (zero extra AI models, ~5 KB on disk).

Instead of blindly averaging 5 photos into one blurry identity vector,
the Face Atlas keeps each photo's embedding indexed by its horizontal yaw
angle. For every video frame, it picks the closest-angle source embedding
and smoothly blends the two nearest angles via SLERP on the unit sphere!

Works seamlessly with 1 photo too (falls back directly to that vector).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _slerp(v0: np.ndarray, v1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two unit vectors."""
    a = v0.reshape(-1).astype(np.float32)
    b = v1.reshape(-1).astype(np.float32)
    a /= max(1e-6, float(np.linalg.norm(a)))
    b /= max(1e-6, float(np.linalg.norm(b)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        out = (1.0 - t) * a + t * b
        return (out / max(1e-6, float(np.linalg.norm(out)))).reshape(1, -1)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    if abs(sin_theta_0) < 1e-6:
        return a.reshape(1, -1)
    s0 = np.sin((1.0 - t) * theta_0) / sin_theta_0
    s1 = np.sin(t * theta_0) / sin_theta_0
    out = s0 * a + s1 * b
    return (out / max(1e-6, float(np.linalg.norm(out)))).reshape(1, -1)


@dataclass
class AtlasEntry:
    path: str
    yaw: float             # roughly -1.0 (left) .. 0.0 (frontal) .. +1.0 (right)
    latent: np.ndarray     # (1, 512) unit-normalized projected embedding
    thumb_bgr: np.ndarray  # (112, 112, 3) uint8 preview thumbnail


class FaceAtlas:
    """Collection of source face embeddings indexed by yaw angle."""

    def __init__(self, entries: list[AtlasEntry] | None = None):
        self.entries: list[AtlasEntry] = sorted(entries or [], key=lambda e: e.yaw)

    def __len__(self) -> int:
        return len(self.entries)

    def is_empty(self) -> bool:
        return len(self.entries) == 0

    def primary_thumb(self) -> np.ndarray | None:
        if not self.entries:
            return None
        # Prefer the most frontal entry as preview thumbnail
        best = min(self.entries, key=lambda e: abs(e.yaw))
        return best.thumb_bgr

    def summary(self) -> str:
        if not self.entries:
            return "Empty"
        if len(self.entries) == 1:
            return f"1 photo (yaw={self.entries[0].yaw:+.2f})"
        y_min = self.entries[0].yaw
        y_max = self.entries[-1].yaw
        return f"{len(self.entries)} angles (yaw {y_min:+.2f}..{y_max:+.2f})"

    def query(self, target_yaw: float) -> np.ndarray:
        """Return the best (1, 512) latent vector for `target_yaw` using SLERP."""
        if not self.entries:
            raise ValueError("FaceAtlas is empty.")
        if len(self.entries) == 1:
            return self.entries[0].latent

        y = float(target_yaw)
        if y <= self.entries[0].yaw:
            return self.entries[0].latent
        if y >= self.entries[-1].yaw:
            return self.entries[-1].latent

        for i in range(len(self.entries) - 1):
            lo = self.entries[i]
            hi = self.entries[i + 1]
            if lo.yaw <= y <= hi.yaw:
                span = max(1e-5, hi.yaw - lo.yaw)
                t = float(np.clip((y - lo.yaw) / span, 0.0, 1.0))
                return _slerp(lo.latent, hi.latent, t)

        return self.entries[0].latent
