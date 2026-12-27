"""Ultra-fast zero-AI Realism Pass & Perceptual Quality Budget.

Upgraded per Neon's technical review:
  1. Pre-baked 16-frame tileable noise bank (zero per-frame RNG allocation,
     no "boiling" white-noise static on compressed H.264/HEVC footage).
  2. Cached MAD grain estimate on a 64x64 center patch every 5th frame with EMA.
  3. Low-frequency relight via 32x32 downscale -> 5x5 blur -> bilinear upscale
     (replaces slow 256x256 GaussianBlur & prevents double-shadow "ghost nose").
  4. Corneal Eye Catchlight transfer: screen-blends real specular white eye
     glints from the original target eyes back onto the swapped eyes.
  5. Sharpness / motion-blur matching on blurred/fast frames.
"""

from __future__ import annotations

import cv2
import numpy as np


class _GrainCache:
    """Pre-baked 16-frame tileable noise bank + cached MAD grain estimator."""

    def __init__(self, size: int = 256, frames: int = 16):
        rng = np.random.default_rng(1337)
        bank = rng.normal(0.0, 1.0, size=(frames, size, size, 1)).astype(np.float32)
        # Slightly correlate spatially so grain resembles real H.264/sensor noise
        for i in range(frames):
            bank[i, :, :, 0] = cv2.GaussianBlur(bank[i, :, :, 0], (3, 3), 0.6)
            std = max(1e-4, float(bank[i].std()))
            bank[i] /= std
        self.bank = bank
        self.size = size
        self.frames = frames
        self._ema_sigma: float = 0.0
        self._call_count: int = 0

    def sample(self, h: int, w: int, frame_idx: int) -> np.ndarray:
        tile = self.bank[frame_idx & (self.frames - 1)]
        sy = (frame_idx * 13) % self.size
        sx = (frame_idx * 29) % self.size
        rolled = np.roll(tile, shift=(sy, sx), axis=(0, 1))
        if h == self.size and w == self.size:
            return rolled
        return cv2.resize(rolled[:, :, 0], (w, h), interpolation=cv2.INTER_LINEAR)[..., np.newaxis]

    def estimate_sigma(self, orig_bgr: np.ndarray) -> float:
        self._call_count += 1
        if self._call_count == 1 or (self._call_count % 5) == 0:
            raw = estimate_frame_grain(orig_bgr)
            if self._call_count == 1:
                self._ema_sigma = raw
            else:
                self._ema_sigma = 0.25 * raw + 0.75 * self._ema_sigma
        return self._ema_sigma


_GRAIN_CACHE = _GrainCache(size=256, frames=16)


def estimate_yaw_signed(kps: np.ndarray) -> float:
    """Estimate signed horizontal head yaw in roughly [-1.0 (left), +1.0 (right)]."""
    eye_l, eye_r, nose = kps[0], kps[1], kps[2]
    d_l = float(np.linalg.norm(nose - eye_l))
    d_r = float(np.linalg.norm(nose - eye_r))
    denom = max(1e-3, d_l + d_r)
    return float(np.clip((d_l - d_r) / denom, -1.0, 1.0))


def compute_sharpness(bgr: np.ndarray) -> float:
    """Fast Laplacian variance sharpness metric on a small grayscale crop."""
    if bgr.size == 0:
        return 0.0
    small = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA) if bgr.shape[0] > 96 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def estimate_frame_grain(bgr: np.ndarray) -> float:
    """Estimate sensor/film grain std in [0.0, 10.0] using a fast 64x64 center patch."""
    h, w = bgr.shape[:2]
    cy, cx = h // 2, w // 2
    r = min(32, h // 2, w // 2)
    patch = bgr[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    if patch.size == 0:
        return 0.0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    residual = gray - smooth
    mad = float(np.median(np.abs(residual)))
    return float(np.clip(mad * 1.4826, 0.0, 10.0))


def perceptual_should_skip_restorer(face_px: float, sharpness: float, blur_skip_thresh: float = 35.0) -> bool:
    """Return True if the face is too small or too motion-blurred to benefit from restoration."""
    if face_px < 90.0:
        return True
    if sharpness < blur_skip_thresh and face_px < 240.0:
        return True
    return False


def _eye_catchlight_box_mask(h: int, w: int) -> np.ndarray:
    """Soft eye-region mask inside an ArcFace/FFHQ-aligned crop for specular catchlights."""
    mask = np.zeros((h, w), dtype=np.float32)
    # Approximate aligned eye positions (symmetric, generous feather)
    cv2.ellipse(mask, (int(w * 0.34), int(h * 0.40)), (int(w * 0.13), int(h * 0.08)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(mask, (int(w * 0.66), int(h * 0.40)), (int(w * 0.13), int(h * 0.08)), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(mask, (9, 9), 0)


_EYE_MASK_CACHE: dict[tuple[int, int], np.ndarray] = {}


def apply_realism_pass(
    swapped_bgr: np.ndarray,
    orig_bgr: np.ndarray,
    mask_2d: np.ndarray,
    *,
    relight_strength: float = 0.25,
    grain_strength: float = 0.35,
    match_sharpness: bool = True,
    eye_catchlight: bool = True,
    closed_eye_score: float = 0.0,
    frame_idx: int = 0,
    orig_sharp: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply fast low-frequency relight, eye catchlights, tiled grain, and blur matching."""
    del rng  # kept for backwards compatibility with callers
    out = swapped_bgr.astype(np.float32)
    h, w = out.shape[:2]
    m = mask_2d[..., np.newaxis] if mask_2d.ndim == 2 else mask_2d

    # 1. Sharpness / Motion-Blur Matching (reuse caller's orig_sharp when provided)
    if match_sharpness:
        o_sharp = compute_sharpness(orig_bgr) if orig_sharp is None else float(orig_sharp)
        swap_sharp = compute_sharpness(swapped_bgr)
        if swap_sharp > o_sharp * 1.8 and o_sharp < 200.0:
            ratio = float(np.clip(swap_sharp / max(o_sharp, 15.0), 1.8, 5.5))
            sigma = float(np.clip((ratio - 1.4) * 0.38, 0.35, 1.8))
            k = max(3, int(round(sigma * 3.0)) | 1)
            out = cv2.GaussianBlur(out, (k, k), sigmaX=sigma, sigmaY=sigma)

    # 2. Fast Low-Frequency Ratio Relight (32x32 downscale -> 5x5 blur -> upscale)
    #    Avoids double-shadow "ghost nose" artifacts from high-frequency shadow transfer.
    if relight_strength > 0.01:
        t_low = cv2.resize(orig_bgr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        s_low = cv2.resize(swapped_bgr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        t_luma = cv2.GaussianBlur(t_low.mean(axis=2), (5, 5), 0)
        s_luma = cv2.GaussianBlur(s_low.mean(axis=2), (5, 5), 0)
        ratio = np.clip((t_luma + 12.0) / (s_luma + 12.0), 0.72, 1.32)
        ratio_full = cv2.resize(ratio, (w, h), interpolation=cv2.INTER_LINEAR)[..., np.newaxis]
        w_rel = float(np.clip(relight_strength, 0.0, 1.0))
        gain = 1.0 + w_rel * (ratio_full - 1.0) * m
        out = out * gain

    # 3. Corneal Eye Catchlight Screen-Blend (suppressed when target eyes are closed!)
    catch_scale = max(0.0, 1.0 - float(closed_eye_score) * 1.4)
    if eye_catchlight and catch_scale > 0.05:
        key = (h, w)
        eye_mask = _EYE_MASK_CACHE.get(key)
        if eye_mask is None:
            eye_mask = _eye_catchlight_box_mask(h, w)
            _EYE_MASK_CACHE[key] = eye_mask
        t_luma_full = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        catch = np.clip((t_luma_full - 224.0) / 31.0, 0.0, 1.0) * eye_mask * (0.85 * catch_scale)
        if catch.max() > 0.05:
            c3 = catch[..., np.newaxis]
            norm_out = np.clip(out / 255.0, 0.0, 1.0)
            screened = 1.0 - (1.0 - norm_out) * (1.0 - c3)
            out = screened * 255.0

    # 4. Zero-RNG Pre-Baked Tileable Camera Grain
    if grain_strength > 0.01:
        sigma = _GRAIN_CACHE.estimate_sigma(orig_bgr) * float(np.clip(grain_strength, 0.0, 1.5))
        if sigma > 0.30:
            noise = _GRAIN_CACHE.sample(h, w, frame_idx)
            out = out + noise * sigma * m

    return np.clip(out, 0.0, 255.0).astype(np.uint8)
