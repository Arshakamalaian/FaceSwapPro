"""Fast video scanner for Confidence Timeline + Smart Contact Sheet.

Samples evenly-spaced frames (default ~60 samples across the video) using the
existing RetinaFace detector and lightweight image statistics to produce:
  1. Confidence heatmap samples for the Premiere-style timeline:
       - "green"  : clear frontal face
       - "yellow" : profile / small / dark / blurry face
       - "red"    : no face detected
  2. 6 representative keyframes for the Smart Contact Sheet:
       Closest, Widest, Darkest, Brightest, Profile, Mid/Sharp
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from core.face_swapper import FaceSwapperEngine
from core.realism import compute_sharpness, estimate_yaw_signed
from core.session_logger import log_info
from core.video_exporter import detect_video_codec, select_hw_decoder


@dataclass
class ScanSample:
    frame: int
    status: str         # "green" | "yellow" | "red"
    face_px: float
    yaw_abs: float
    brightness: float
    sharpness: float
    score: float
    actor_status: str = "none"  # "locked" | "borderline" | "none"


@dataclass
class KeyframePick:
    label: str
    frame: int
    bgr: np.ndarray
    reason: str


@dataclass
class ScanReport:
    total_frames: int
    fps: float
    samples: list[ScanSample]
    keyframes: list[KeyframePick]
    counts: dict[str, int]


def scan_video(
    engine: FaceSwapperEngine,
    video_path: str,
    *,
    num_samples: int = 60,
    detect_score: float = 0.45,
    progress_cb: Callable[[int, int], None] | None = None,
    prefs=None,
) -> ScanReport:
    """Scan representative frames across `video_path` quickly."""
    codec_hint = detect_video_codec(video_path)
    _hw, _dec, dec_label = select_hw_decoder(codec_hint, prefs=prefs)
    log_info(f"Scene scan started: {video_path} (codec={codec_hint or 'unknown'}, preferred_hw_dec={dec_label})")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for scanning: {video_path}")

    try:
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        n = max(6, min(total, int(num_samples)))
        indices = np.unique(np.linspace(0, total - 1, n, dtype=int)).tolist()

        samples: list[ScanSample] = []
        valid_frames: list[ScanSample] = []
        counts = {"green": 0, "yellow": 0, "red": 0}

        for idx_i, f_idx in enumerate(indices, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, frame = cap.read()
            if not ok:
                continue

            dets = engine.detect_faces(frame, score_thresh=detect_score)
            if not dets:
                s = ScanSample(int(f_idx), "red", 0.0, 0.0, 0.0, 0.0, 0.0)
                samples.append(s)
                counts["red"] += 1
            else:
                bbox, kps, sc = max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
                fw = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
                yaw_abs = abs(estimate_yaw_signed(kps))

                x1 = max(0, int(bbox[0]))
                y1 = max(0, int(bbox[1]))
                x2 = min(frame.shape[1], int(bbox[2]))
                y2 = min(frame.shape[0], int(bbox[3]))
                crop = frame[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else frame
                bright = float(np.mean(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
                sharp = compute_sharpness(crop)

                if fw >= 140 and yaw_abs <= 0.35 and 40 <= bright <= 220 and sharp >= 40:
                    status = "green"
                    actor_st = "locked"
                else:
                    status = "yellow"
                    actor_st = "borderline"

                s = ScanSample(int(f_idx), status, fw, yaw_abs, bright, sharp, float(sc), actor_status=actor_st)
                samples.append(s)
                valid_frames.append(s)
                counts[status] += 1

            if progress_cb is not None:
                progress_cb(idx_i, len(indices))

        # Pick 6 distinct representative keyframes for the Smart Contact Sheet
        picks_meta: list[tuple[str, ScanSample, str]] = []
        used: set[int] = set()

        def _pick(label: str, candidates: list[ScanSample], key_fn, reverse: bool, reason_fn):
            pool = [c for c in candidates if c.frame not in used] or candidates
            if not pool:
                return
            best = max(pool, key=key_fn) if reverse else min(pool, key=key_fn)
            used.add(best.frame)
            picks_meta.append((label, best, reason_fn(best)))

        if valid_frames:
            _pick("Closest", valid_frames, lambda s: s.face_px, True, lambda s: f"{int(s.face_px)}px face")
            _pick("Widest", valid_frames, lambda s: s.face_px, False, lambda s: f"{int(s.face_px)}px face")
            _pick("Darkest", valid_frames, lambda s: s.brightness, False, lambda s: f"luma {int(s.brightness)}")
            _pick("Brightest", valid_frames, lambda s: s.brightness, True, lambda s: f"luma {int(s.brightness)}")
            _pick("Profile", valid_frames, lambda s: s.yaw_abs, True, lambda s: f"yaw {s.yaw_abs:.2f}")
            _pick("Sharpest", valid_frames, lambda s: s.sharpness, True, lambda s: f"sharp {int(s.sharpness)}")
        elif samples:
            for s in samples[:6]:
                picks_meta.append(("Sample", s, "no face"))

        keyframes: list[KeyframePick] = []
        for label, s, reason in picks_meta:
            cap.set(cv2.CAP_PROP_POS_FRAMES, s.frame)
            ok, bgr = cap.read()
            if ok:
                keyframes.append(KeyframePick(label=label, frame=s.frame, bgr=bgr, reason=reason))

        return ScanReport(total_frames=total, fps=fps, samples=samples, keyframes=keyframes, counts=counts)
    finally:
        cap.release()
