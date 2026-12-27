"""Disk cache for source face ArcFace embeddings + estimated yaw angle.

Hashes each source face image (SHA-256 + size) so restarting the app or
queuing multiple videos with the same face skips detection/recognition entirely.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np


def _file_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    h.update(str(path.stat().st_size).encode("utf-8"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:24]


class EmbeddingCache:
    """Stores (512-d embedding, 112x112 BGR thumbnail, yaw) per image hash on disk."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, image_path: Path) -> Path:
        return self.cache_dir / f"{_file_fingerprint(image_path)}.npz"

    def get(self, image_path: str | Path) -> tuple[np.ndarray, np.ndarray, float] | None:
        p = Path(image_path)
        if not p.is_file():
            return None
        entry = self._entry_path(p)
        if not entry.is_file():
            return None
        try:
            data = np.load(entry)
            yaw = float(data["yaw"]) if "yaw" in data else 0.0
            return data["embedding"].astype(np.float32), data["thumb"].astype(np.uint8), yaw
        except Exception:
            return None

    def put(self, image_path: str | Path, embedding: np.ndarray, thumb_bgr: np.ndarray, yaw: float = 0.0) -> None:
        p = Path(image_path)
        if not p.is_file():
            return
        entry = self._entry_path(p)
        np.savez_compressed(
            entry,
            embedding=np.asarray(embedding, dtype=np.float32),
            thumb=np.asarray(thumb_bgr, dtype=np.uint8),
            yaw=np.float32(yaw),
        )
