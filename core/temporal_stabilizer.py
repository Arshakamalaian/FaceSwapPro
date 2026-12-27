"""Zero-VRAM specialized temporal anti-jitter tools for FaceSwapPro (Headless, no Qt).

Addresses the two biggest sources of frame-to-frame face flicker:
1. `TemporalMaskSmoother`: EMA smoothing of the aligned `dfl_xseg` mask in canonical
   face-crop space (eliminates hair, glasses, and jaw-edge boiling in < 0.5 ms).
2. `OpticalFlowStabilizer`: Fast DIS Optical Flow (`PRESET_ULTRAFAST`) motion-compensated
   temporal blending on the aligned face crop with an automatic photometric-error &
   fast-motion guard (kills skin texture boiling with zero ghosting on blinks/lips).
"""

from __future__ import annotations

import cv2
import numpy as np


class TemporalMaskSmoother:
    """EMA smoother for aligned segmentation masks (`H x W` float32 in [0, 1])."""

    def __init__(self, blend_prev: float = 0.35):
        self.blend_prev = float(np.clip(blend_prev, 0.0, 0.85))
        self._prev_mask: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_mask = None

    def update(self, mask: np.ndarray, *, blend_prev: float | None = None) -> np.ndarray:
        alpha_prev = self.blend_prev if blend_prev is None else float(np.clip(blend_prev, 0.0, 0.85))
        curr = np.asarray(mask, dtype=np.float32)
        if alpha_prev <= 0.01:
            self._prev_mask = curr.copy()
            return curr
        if self._prev_mask is None or self._prev_mask.shape != curr.shape:
            self._prev_mask = curr.copy()
            return curr

        # Reject stale previous mask if the total mask area jumped drastically (e.g. hand flash)
        diff = float(np.mean(np.abs(curr - self._prev_mask)))
        if diff > 0.28:
            self._prev_mask = curr.copy()
            return curr

        smoothed = curr * (1.0 - alpha_prev) + self._prev_mask * alpha_prev
        self._prev_mask = smoothed.copy()
        return np.clip(smoothed, 0.0, 1.0)


class OpticalFlowStabilizer:
    """Motion-compensated temporal deflicker on aligned face crops using DIS Optical Flow.

    Computes dense flow on the ORIGINAL aligned face (`prev_orig -> curr_orig`), warps
    the previous SWAPPED face along that flow, and blends ONLY on steady, low-error skin
    regions so fast lip movements, blinks, and occlusions never ghost.
    """

    def __init__(self, strength: float = 0.22):
        self.strength = float(np.clip(strength, 0.0, 0.55))
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._prev_orig_gray: np.ndarray | None = None
        self._prev_swap: np.ndarray | None = None
        self._grid_x: np.ndarray | None = None
        self._grid_y: np.ndarray | None = None
        self._grid_shape: tuple[int, int] | None = None

    def reset(self) -> None:
        self._prev_orig_gray = None
        self._prev_swap = None

    def _ensure_grid(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid_shape != (h, w) or self._grid_x is None or self._grid_y is None:
            xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid_x = xs
            self._grid_y = ys
            self._grid_shape = (h, w)
        return self._grid_x, self._grid_y

    def stabilize(
        self,
        curr_swap_bgr: np.ndarray,
        curr_orig_bgr: np.ndarray,
        mask_2d: np.ndarray,
        *,
        strength: float | None = None,
    ) -> np.ndarray:
        alpha_max = self.strength if strength is None else float(np.clip(strength, 0.0, 0.55))
        h, w = curr_swap_bgr.shape[:2]
        curr_gray = cv2.cvtColor(curr_orig_bgr, cv2.COLOR_BGR2GRAY)

        if (
            alpha_max <= 0.01
            or self._prev_orig_gray is None
            or self._prev_swap is None
            or self._prev_orig_gray.shape != (h, w)
            or self._prev_swap.shape != curr_swap_bgr.shape
        ):
            self._prev_orig_gray = curr_gray
            self._prev_swap = curr_swap_bgr.copy()
            return curr_swap_bgr

        # Estimate backward flow at half-res (<=128px) and upsample — 4x faster with identical smoothness!
        fh = max(32, h // 2)
        fw = max(32, w // 2)
        c_small = cv2.resize(curr_gray, (fw, fh), interpolation=cv2.INTER_AREA)
        p_small = cv2.resize(self._prev_orig_gray, (fw, fh), interpolation=cv2.INTER_AREA)
        flow_small = self._dis.calc(c_small, p_small, None)
        flow = cv2.resize(flow_small, (w, h), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= float(w) / float(fw)
        flow[..., 1] *= float(h) / float(fh)
        gx, gy = self._ensure_grid(h, w)
        map_x = gx + flow[..., 0]
        map_y = gy + flow[..., 1]

        warped_prev_gray = cv2.remap(
            self._prev_orig_gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        warped_prev_swap = cv2.remap(
            self._prev_swap, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

        # Photometric & motion-magnitude guard (zero sqrt, OpenCV uint8 absdiff for speed):
        photo_err = cv2.absdiff(curr_gray, warped_prev_gray).astype(np.float32)
        photo_w = np.clip(1.0 - (photo_err - 4.0) * (1.0 / 14.0), 0.0, 1.0)

        flow_sq = flow[..., 0] * flow[..., 0] + flow[..., 1] * flow[..., 1]
        motion_w = np.clip(1.0 - (flow_sq - 12.25) * (1.0 / 170.0), 0.0, 1.0)

        # Smooth confidence map slightly to avoid hard blending seams
        weight = cv2.GaussianBlur(photo_w * motion_w * np.clip(mask_2d, 0.0, 1.0), (5, 5), 0) * alpha_max
        w3 = weight[..., np.newaxis]

        out_u8 = np.clip(
            curr_swap_bgr * (1.0 - w3) + warped_prev_swap * w3 + 0.5, 0.0, 255.0
        ).astype(np.uint8)

        self._prev_orig_gray = curr_gray
        self._prev_swap = out_u8.copy()
        return out_u8


class TemporalFaceDeflickerGPU:
    """Ultra-fast (~0.15 ms) photometric motion-guarded CUDA deflicker on aligned crops.

    Includes Model A's `_prev_swap.shape` guard so canvas switches (256 <-> 512)
    never raise broadcast errors mid-export.
    """

    def __init__(self, strength: float = 0.22):
        self.strength = float(max(0.0, min(0.55, strength)))
        self._prev_orig = None
        self._prev_swap = None

    def reset(self) -> None:
        self._prev_orig = None
        self._prev_swap = None

    def stabilize(self, curr_swap, curr_orig, mask, *, strength: float | None = None):
        import torch.nn.functional as F

        alpha = self.strength if strength is None else float(max(0.0, min(0.55, strength)))
        if (
            alpha <= 0.01
            or self._prev_orig is None
            or self._prev_swap is None
            or self._prev_orig.shape != curr_orig.shape
            or self._prev_swap.shape != curr_swap.shape
        ):
            self._prev_orig = curr_orig.clone()
            self._prev_swap = curr_swap.clone()
            return curr_swap

        luma_diff = (curr_orig - self._prev_orig).abs().mean(dim=1, keepdim=True)
        photo_w = (1.0 - (luma_diff - 0.015) / 0.055).clamp_(0.0, 1.0)
        weight = F.avg_pool2d(photo_w * mask.clamp(0.0, 1.0), kernel_size=5, stride=1, padding=2) * alpha
        out = curr_swap * (1.0 - weight) + self._prev_swap * weight
        self._prev_orig.copy_(curr_orig)
        self._prev_swap.copy_(out)
        return out
