"""Clean, easy-to-read face-swapping pipeline (Headless, no Qt).

Pipeline for each video frame:
  1. Scene-cut check & FaceTracker decide: full-frame detect, ROI crop detect, or tracked reuse
  2. One-Euro filter smooths the 5-point landmarks (eliminates jitter)
  3. FaceAtlas picks nearest-angle embedding via SLERP (falls back seamlessly to 1 photo)
  4. Warp face to 128x128 and run inswapper_128.fp16 (TRT FP16)
  5. Perceptual Budget + Adaptive Restorer (skip <110px or blurry, GPEN-256 TRT FP16, GFPGAN-512 close-ups)
  6. Optional DFL XSeg mask (TRT FP16 — keeps hair, glasses, hands clean)
  7. Optional fast LUT Reinhard LAB color match with EMA smoothing
  8. Optional zero-AI Realism Pass (high-pass relight, camera grain, motion-blur match)
  9. Angle-aware soft blend + FAST ROI-only paste back (zero black borders)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _HAS_CUDA_TORCH = bool(torch.cuda.is_available())
except Exception:
    torch = None  # type: ignore
    F = None  # type: ignore
    _HAS_CUDA_TORCH = False

from config import EMBEDDINGS_CACHE_DIR, MODELS_DIR, TRT_CACHE_DIR, SwapSettings
from core.embedding_cache import EmbeddingCache
from core.face_atlas import AtlasEntry, FaceAtlas
from core.model_manager import ModelManager
from core.realism import (
    _GRAIN_CACHE,
    apply_realism_pass,
    compute_sharpness,
    estimate_yaw_signed,
    perceptual_should_skip_restorer,
)
from core.smoothing import EMAStatsSmoother, OneEuroFilter, RobustLandmarkTracker
from core.temporal_stabilizer import OpticalFlowStabilizer, TemporalFaceDeflickerGPU, TemporalMaskSmoother
from core.tracker import FaceTracker
if _HAS_CUDA_TORCH:
    from core.gpu_ops import (
        close_mask_holes_gpu,
        color_match_lab_gpu,
        compute_sharpness_gpu,
        detect_closed_eyes_score_gpu,
        downscale_nv12_gpu,
        face_box,
        nv12_to_det640_rgb,
        nv12_to_rgb_roi,
        paste_rgb_into_nv12_bt709_tv,
        realism_pass_gpu,
        refine_mask_gpu,
        warp_gpu,
    )
    from core.gpu_session import StaticGpuSession, StaticMultiOutGpuSession


# Standard ArcFace 112x112 5-point reference landmarks
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Output names for det_10g.onnx (strides 8, 16, 32)
_RF_SCORES = ("448", "471", "494")
_RF_BBOXES = ("451", "474", "497")
_RF_KPSS = ("454", "477", "500")
_RF_STRIDES = (8, 16, 32)


def _estimate_affine_matrix(kps: np.ndarray, size: int) -> np.ndarray:
    """Similarity transform mapping 5 face landmarks onto an aligned square crop."""
    scale = size / 112.0
    if size in (128, 256, 512):
        dst = ARCFACE_DST_112.copy() * (size / 128.0)
        dst[:, 0] += 8.0 * (size / 128.0)
    else:
        dst = ARCFACE_DST_112 * scale
    mat, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst, method=cv2.LMEDS)
    if mat is None:
        raise RuntimeError("Failed to compute face alignment matrix.")
    return mat.astype(np.float32)


def _nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.4) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


def _create_border_mask(
    size: int,
    top: float = 0.08,
    bottom: float = 0.08,
    left: float = 0.08,
    right: float = 0.08,
    blur_ratio: float = 0.14,
) -> np.ndarray:
    """VisoMaster-style 4-side adjustable border mask with strict zero outer ring."""
    mask = np.zeros((size, size), dtype=np.float32)
    t = max(4, int(round(size * np.clip(top, 0.0, 0.42))))
    b = max(4, int(round(size * np.clip(bottom, 0.0, 0.42))))
    l = max(4, int(round(size * np.clip(left, 0.0, 0.42))))
    r = max(4, int(round(size * np.clip(right, 0.0, 0.42))))
    if (size - b) > t and (size - r) > l:
        mask[t:size - b, l:size - r] = 1.0
    k = max(3, int(round(size * np.clip(blur_ratio, 0.02, 0.40))) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    ring = max(4, int(round(size * 0.03)))
    mask[:ring, :] = mask[-ring:, :] = mask[:, :ring] = mask[:, -ring:] = 0.0
    return np.clip(mask, 0.0, 1.0)


def _create_soft_square_mask(size: int, blur_ratio: float = 0.14, margin_ratio: float = 0.08) -> np.ndarray:
    return _create_border_mask(size, margin_ratio, margin_ratio, margin_ratio, margin_ratio, blur_ratio)


def _create_mouth_restore_mask(size: int, kps_aligned: np.ndarray) -> np.ndarray:
    """Feathered inner-mouth ellipse preserving real teeth and mouth cavity."""
    ml, mr = kps_aligned[3], kps_aligned[4]
    cx = float(0.5 * (ml[0] + mr[0]))
    cy = float(0.5 * (ml[1] + mr[1]))
    mouth_w = float(np.linalg.norm(mr - ml))
    rx = max(4, int(round(mouth_w * 0.46)))
    ry = max(3, int(round(mouth_w * 0.24)))
    mask = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (rx, ry), 0, 0, 360, 1.0, -1)
    k = max(3, int(round(size * 0.035)) | 1)
    return np.clip(cv2.GaussianBlur(mask, (k, k), 0), 0.0, 1.0)


def _refine_mask_edges(mask: np.ndarray, erode_px: int = 0, blur_px: int = 0) -> np.ndarray:
    """VisoMaster-style mask erosion/dilation (-20..+20 px) and Gaussian blur (0..40 px)."""
    out = mask
    e = int(max(-20, min(20, erode_px)))
    if e != 0:
        r = abs(e)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
        if e > 0:
            out = cv2.erode(out, k, iterations=1)
        else:
            out = cv2.dilate(out, k, iterations=1)
    b = int(max(0, min(40, blur_px)))
    if b >= 1:
        k_b = b if (b % 2 == 1) else (b + 1)
        out = cv2.GaussianBlur(out, (k_b, k_b), 0)
    # Keep a strict zero border ring so WARP_INVERSE/BORDER_REPLICATE never streaks
    ring = max(3, int(round(min(out.shape[:2]) * 0.015)))
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    out[:ring, :] = 0.0
    out[-ring:, :] = 0.0
    out[:, :ring] = 0.0
    out[:, -ring:] = 0.0
    return out


def _resolve_actor_lock(settings: SwapSettings) -> tuple[np.ndarray | None, float]:
    """Return normalized lock embedding + threshold if Actor Lock is active."""
    emb = settings.target_lock_embedding
    if not emb:
        return None, 0.0
    enabled = bool(getattr(settings, "actor_lock_enabled", True))
    if not enabled:
        return None, 0.0
    thresh = float(getattr(settings, "actor_similarity_threshold", 0.45))
    # Honor explicit legacy override if user tuned similarity_threshold > 0
    if settings.similarity_threshold > 0.0:
        thresh = float(settings.similarity_threshold)
    thresh = max(0.20, min(0.85, thresh))
    vec = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None, 0.0
    return vec / norm, thresh


def _close_mask_holes_cpu(mask: np.ndarray, k: int = 11) -> np.ndarray:
    """Fill dark interior holes inside XSeg masks (e.g. nose bridge shadow cutout)."""
    kk = int(k) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return np.maximum(mask, closed * 0.98).astype(np.float32)


def _detect_closed_eyes_score_cpu(orig_bgr: np.ndarray) -> float:
    """Return [0.0 (open), 1.0 (closed)] to suppress GPEN open-eye hallucination on blinks."""
    h, w = orig_bgr.shape[:2]
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    y1, y2 = int(h * 0.35), int(h * 0.45)
    left_eye = gray[y1:y2, int(w * 0.26) : int(w * 0.42)]
    right_eye = gray[y1:y2, int(w * 0.58) : int(w * 0.74)]
    if left_eye.size == 0 or right_eye.size == 0:
        return 0.0
    pl = float(np.percentile(left_eye, 90) - np.percentile(left_eye, 10))
    pr = float(np.percentile(right_eye, 90) - np.percentile(right_eye, 10))
    contrast = 0.5 * (pl + pr)
    return float(max(0.0, min(1.0, (0.28 - contrast) / 0.14)))


def _compute_yaw_factor(kps: np.ndarray) -> float:
    asym = abs(estimate_yaw_signed(kps))
    if asym <= 0.25:
        return 1.0
    return float(np.clip(1.0 - (asym - 0.25) * 0.55, 0.72, 1.0))


class FaceSwapperEngine:
    """Stateful video/image face-swapping engine."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        trt_cache_dir: Path = TRT_CACHE_DIR,
        embeddings_cache_dir: Path = EMBEDDINGS_CACHE_DIR,
        *,
        use_trt: bool = True,
        vram_budget_mb: int = 4500,
        execution_provider: str = "auto",
    ):
        self.models = ModelManager(
            models_dir=models_dir,
            trt_cache_dir=trt_cache_dir,
            use_trt=use_trt,
            vram_budget_mb=vram_budget_mb,
            execution_provider=execution_provider,
        )
        self.emb_cache = EmbeddingCache(embeddings_cache_dir)
        self.tracker = FaceTracker()
        self.kps_filter = OneEuroFilter()
        self.robust_tracker = RobustLandmarkTracker(self.kps_filter, max_gap_frames=4, vel_decay=0.70, max_jump_ratio=0.38)
        self.lab_smoother = EMAStatsSmoother()
        self.mask_smoother = TemporalMaskSmoother()
        self.flow_stabilizer = OpticalFlowStabilizer()
        self.deflicker_gpu = TemporalFaceDeflickerGPU()

        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._soft_mask_cache: dict[tuple, np.ndarray] = {}
        self._soft_mask_gpu_cache: dict[tuple, Any] = {}
        self._frame_counter: int = 0

        # Dedicated single-thread executor owning `dfl_xseg` exclusively so
        # (inswapper -> upscale -> gpen256) || dfl_xseg overlap 100% safely.
        self._xseg_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ort_xseg") if _HAS_CUDA_TORCH else None
        self._static_inswap: Any = None
        self._static_gpen: Any = None
        self._static_xseg: Any = None
        self._static_det: Any = None
        self._det_canvas_gpu: Any = None
        self._last_latent_src_np: np.ndarray | None = None
        self._last_latent_gpu: Any = None
        self._gpu_mask_prev: Any = None
        self._grain_sigma_ema: float = 0.0
        self._grain_call_count: int = 0

    def _run_ort_gpu(
        self,
        sess,
        inputs_gpu: dict[str, "torch.Tensor"],
        output_name: str,
        out_shape: tuple[int, ...],
        out_np_dtype: np.dtype,
        out_torch_dtype: "torch.dtype",
    ) -> "torch.Tensor":
        """Zero-copy ORT IOBinding directly onto PyTorch CUDA tensors."""
        io = sess.io_binding()
        for name, t in inputs_gpu.items():
            tc = t.contiguous()
            np_dt = np.float16 if tc.dtype == torch.float16 else np.float32
            io.bind_input(
                name=name,
                device_type="cuda",
                device_id=0,
                element_type=np_dt,
                shape=tuple(tc.shape),
                buffer_ptr=tc.data_ptr(),
            )
        out = torch.empty(out_shape, dtype=out_torch_dtype, device="cuda")
        io.bind_output(
            name=output_name,
            device_type="cuda",
            device_id=0,
            element_type=out_np_dtype,
            shape=out_shape,
            buffer_ptr=out.data_ptr(),
        )
        sess.run_with_iobinding(io)
        return out

    def reset_temporal_state(self) -> None:
        self.tracker.reset()
        self.robust_tracker.reset()
        self.lab_smoother.reset()
        self.mask_smoother.reset()
        self.flow_stabilizer.reset()
        self.deflicker_gpu.reset()
        self.lab_smoother._gpu_state = None
        self._gpu_mask_prev = None

    def close(self) -> None:
        """Release static GPU sessions and background XSeg executor cleanly."""
        self._static_inswap = None
        self._static_gpen = None
        self._static_xseg = None
        self._static_det = None
        self._det_canvas_gpu = None
        self._gpu_mask_prev = None
        if self._xseg_pool is not None:
            try:
                self._xseg_pool.shutdown(wait=True)
            except Exception:
                pass
            self._xseg_pool = None

    def _get_anchors(self, feat_h: int, feat_w: int, stride: int) -> np.ndarray:
        key = (feat_h, feat_w, stride)
        if key not in self._anchor_cache:
            ac = np.stack(np.mgrid[:feat_h, :feat_w][::-1], axis=-1).astype(np.float32)
            ac = (ac * stride).reshape((-1, 2))
            ac = np.stack([ac, ac], axis=1).reshape((-1, 2))
            self._anchor_cache[key] = ac
        return self._anchor_cache[key]

    def _get_border_mask(
        self, size: int, top: float, bottom: float, left: float, right: float, blur_ratio: float
    ) -> np.ndarray:
        key = (size, round(top, 3), round(bottom, 3), round(left, 3), round(right, 3), round(blur_ratio, 3))
        if key not in self._soft_mask_cache:
            if len(self._soft_mask_cache) > 16:
                self._soft_mask_cache.clear()
            self._soft_mask_cache[key] = _create_border_mask(size, top, bottom, left, right, blur_ratio)
        return self._soft_mask_cache[key]

    def extract_raw_arcface(self, img_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """Compute unit-normalized 512-d ArcFace embedding for Multi-Face Target Lock."""
        mat_112, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST_112, method=cv2.LMEDS)
        crop_112 = cv2.warpAffine(img_bgr, mat_112, (112, 112), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        blob = (crop_112.astype(np.float32) - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...].copy()
        sess = self.models.get_session("arcface", allow_trt=True, input_tag="s112")
        emb = sess.run(["683"], {"input.1": blob})[0].reshape(-1).astype(np.float32)
        emb /= max(1e-6, float(np.linalg.norm(emb)))
        return emb

    def extract_face_embedding(self, frame_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        """Compute unit-normalized 512-d ArcFace embedding for a detected face."""
        return self.extract_raw_arcface(frame_bgr, kps)

    def detect_frame_faces(
        self, frame_bgr: np.ndarray, score_thresh: float = 0.45
    ) -> list[dict[str, Any]]:
        """Stateless per-frame detection for interactive Program Monitor boxes.

        Does NOT modify `self.tracker`, `self.kps_filter`, `self.robust_tracker`,
        or `self.lab_smoother`.
        """
        dets = self.detect_faces(frame_bgr, score_thresh=score_thresh)
        h, w = frame_bgr.shape[:2]
        results: list[dict[str, Any]] = []
        for idx, (bbox, kps, score) in enumerate(dets, start=1):
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            face_px = max(x2 - x1, y2 - y1)
            cx1, cy1 = max(0, int(x1)), max(0, int(y1))
            cx2, cy2 = min(w, int(x2)), min(h, int(y2))
            thumb = frame_bgr[cy1:cy2, cx1:cx2].copy() if (cx2 > cx1 and cy2 > cy1) else None
            results.append({
                "index": idx,
                "bbox": bbox.astype(np.float32),
                "kps": kps.astype(np.float32),
                "score": float(score),
                "face_px": round(face_px, 1),
                "thumb_bgr": thumb,
            })
        return results

    def lock_target_face(self, img_bgr: np.ndarray, score_thresh: float = 0.45) -> list[float]:
        """Extract normalized 512-d ArcFace vector of the primary face in `img_bgr`."""
        faces = self.detect_faces(img_bgr, score_thresh=score_thresh)
        if not faces:
            raise ValueError("No face detected in the current frame to lock.")
        _bbox, kps, _sc = max(faces, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
        return self.extract_raw_arcface(img_bgr, kps).tolist()

    def _pick_with_target_lock(
        self,
        img_bgr: np.ndarray,
        dets: list[tuple[np.ndarray, np.ndarray, float]],
        lock_vec: np.ndarray,
        min_sim: float,
    ) -> tuple[tuple[np.ndarray, np.ndarray, float] | None, float]:
        best = None
        best_sim = -1.0
        for d in dets:
            emb = self.extract_raw_arcface(img_bgr, d[1])
            sim = float(np.dot(emb, lock_vec))
            if sim >= min_sim and sim > best_sim:
                best_sim = sim
                best = d
        return best, (best_sim if best is not None else -1.0)

    # ---- Detection ---------------------------------------------------------------

    def detect_faces(self, img_bgr: np.ndarray, score_thresh: float = 0.5) -> list[tuple[np.ndarray, np.ndarray, float]]:
        input_size = 640
        h, w = img_bgr.shape[:2]
        im_ratio = float(h) / max(1.0, float(w))
        if im_ratio > 1.0:
            new_h = input_size
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = input_size
            new_h = max(1, int(new_w * im_ratio))
        det_scale = float(new_h) / max(1.0, float(h))

        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (input_size, input_size), (127.5, 127.5, 127.5), swapRB=True
        )

        sess = self.models.get_session("retinaface", allow_trt=True, input_tag="s640")
        outputs = sess.run(list(_RF_SCORES + _RF_BBOXES + _RF_KPSS), {"input.1": blob})

        scores_all, bboxes_all, kpss_all = [], [], []
        for idx, stride in enumerate(_RF_STRIDES):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + 3] * stride
            kps_preds = outputs[idx + 6] * stride
            pos = np.where(scores >= score_thresh)[0]
            if pos.size == 0:
                continue

            feat = input_size // stride
            anchors = self._get_anchors(feat, feat, stride)[pos]
            b = bbox_preds[pos]
            k = kps_preds[pos]

            x1 = anchors[:, 0] - b[:, 0]
            y1 = anchors[:, 1] - b[:, 1]
            x2 = anchors[:, 0] + b[:, 2]
            y2 = anchors[:, 1] + b[:, 3]
            boxes = np.stack([x1, y1, x2, y2], axis=-1) / det_scale

            kps = np.zeros((len(pos), 5, 2), dtype=np.float32)
            for p_idx in range(5):
                kps[:, p_idx, 0] = (anchors[:, 0] + k[:, p_idx * 2]) / det_scale
                kps[:, p_idx, 1] = (anchors[:, 1] + k[:, p_idx * 2 + 1]) / det_scale

            scores_all.append(scores[pos])
            bboxes_all.append(boxes)
            kpss_all.append(kps)

        if not scores_all:
            return []

        scores_cat = np.concatenate(scores_all)
        bboxes_cat = np.concatenate(bboxes_all)
        kpss_cat = np.concatenate(kpss_all)
        keep = _nms(bboxes_cat, scores_cat, thresh=0.4)
        return [(bboxes_cat[i], kpss_cat[i], float(scores_cat[i])) for i in keep]

    # ---- Source face embedding & Multi-angle Face Atlas --------------------------

    def get_source_embedding(self, image_path: str | Path) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Return (512-d projected_embedding, 112x112 BGR thumb, yaw, from_cache)."""
        cached = self.emb_cache.get(image_path)
        if cached is not None:
            return cached[0], cached[1], cached[2], True

        img_bgr = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read source face image: {image_path}")

        faces = self.detect_faces(img_bgr, score_thresh=0.4)
        if not faces:
            raise ValueError(f"No face detected in source image: {Path(image_path).name}")

        _bbox, kps, _score = max(faces, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
        yaw = estimate_yaw_signed(kps)
        mat_112, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST_112, method=cv2.LMEDS)
        crop_112 = cv2.warpAffine(img_bgr, mat_112, (112, 112), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))

        blob = (crop_112.astype(np.float32) - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...].copy()

        sess = self.models.get_session("arcface", allow_trt=True, input_tag="s112")
        emb = sess.run(["683"], {"input.1": blob})[0].reshape(1, 512).astype(np.float32)
        emb /= max(1e-6, float(np.linalg.norm(emb)))

        emap = self.models.get_emap()
        latent = np.dot(emb, emap)
        latent /= max(1e-6, float(np.linalg.norm(latent)))
        latent = latent.astype(np.float32).reshape(1, 512)

        self.emb_cache.put(image_path, latent, crop_112, yaw=yaw)
        return latent, crop_112, yaw, False

    def build_face_atlas(self, image_paths: list[str | Path]) -> tuple[FaceAtlas, int]:
        """Build a yaw-indexed FaceAtlas from 1..N source photos.

        Returns (atlas, cache_hit_count).
        """
        entries: list[AtlasEntry] = []
        hits = 0
        for p in image_paths:
            if not p or not Path(p).is_file():
                continue
            lat, thumb, yaw, from_cache = self.get_source_embedding(p)
            if from_cache:
                hits += 1
            entries.append(AtlasEntry(path=str(p), yaw=yaw, latent=lat, thumb_bgr=thumb))
        if not entries:
            raise ValueError("No valid source face images could be loaded.")
        return FaceAtlas(entries), hits

    def _run_inswapper_batch(
        self, faces_128_bgr: list[np.ndarray], latents_512: list[np.ndarray], batch_size: int = 4
    ) -> list[np.ndarray]:
        b = len(faces_128_bgr)
        if b == 1:
            return [self._run_inswapper(faces_128_bgr[0], latents_512[0])]
        # Inswapper ONNX has fixed batch=1 on `source` [1, 512]; only batch when all share the same latent.
        # Compare in float32 BEFORE casting to float16 so fp16 rounding never falsely disables batching.
        ref_f32 = latents_512[0].astype(np.float32).reshape(1, 512)
        same_latent = all(
            np.allclose(l.astype(np.float32).reshape(1, 512), ref_f32, atol=1e-3)
            for l in latents_512[1:]
        )
        if not same_latent:
            return [self._run_inswapper(f, l) for f, l in zip(faces_128_bgr, latents_512)]
        ref_lat = ref_f32.astype(np.float16)

        sess = self.models.get_session("inswapper", allow_trt=True, input_tag="s128", batch_size=batch_size)
        imgs = np.stack(
            [np.transpose(f[:, :, ::-1].astype(np.float32) * (1.0 / 255.0), (2, 0, 1)) for f in faces_128_bgr],
            axis=0,
        ).astype(np.float16)
        srcs = np.ascontiguousarray(ref_lat)
        if _HAS_CUDA_TORCH and sess.get_providers()[0] in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            t_in = torch.from_numpy(imgs).to("cuda", dtype=torch.float16)
            t_src = torch.from_numpy(srcs).to("cuda", dtype=torch.float16)
            t_out = self._run_ort_gpu(
                sess, {"target": t_in, "source": t_src}, "output", (b, 3, 128, 128), np.float16, torch.float16
            )
            arr = (t_out.permute(0, 2, 3, 1).float() * 255.0).clamp(0.0, 255.0).byte().cpu().numpy()
        else:
            raw = sess.run(["output"], {"target": imgs, "source": srcs})[0]
            arr = np.clip(np.transpose(raw.astype(np.float32), (0, 2, 3, 1)) * 255.0, 0.0, 255.0).astype(np.uint8)
        return [arr[i, :, :, ::-1].copy() for i in range(b)]

    def _run_restorer_batch(
        self, restorer_key: str, faces_bgr: list[np.ndarray], batch_size: int = 4
    ) -> list[np.ndarray]:
        # GPEN-BFR-256.onnx has a fixed static batch=1 input [1,3,256,256], so reuse the fast CUDA-Graph B=1 session.
        return [self._run_restorer(restorer_key, f) for f in faces_bgr]

    def _run_xseg_mask_batch(
        self, orig_faces_bgr: list[np.ndarray], blur_k: int = 11, batch_size: int = 4
    ) -> list[np.ndarray]:
        b = len(orig_faces_bgr)
        if b == 1:
            return [self._run_xseg_mask(orig_faces_bgr[0], blur_k=blur_k)]
        blobs = np.stack(
            [
                cv2.resize(f, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1.0 / 255.0)
                for f in orig_faces_bgr
            ],
            axis=0,
        ).copy()
        sess = self.models.get_session("dfl_xseg", allow_trt=True, input_tag="trt_fp16_3", batch_size=batch_size)
        if _HAS_CUDA_TORCH and sess.get_providers()[0] in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            t_in = torch.from_numpy(blobs).to("cuda", dtype=torch.float32)
            t_out = self._run_ort_gpu(sess, {"xseg_input:0": t_in}, "xseg_output:0", (b, 256, 256, 1), np.float32, torch.float32)
            raw_masks = t_out[:, :, :, 0].clamp(0.0, 1.0).cpu().numpy()
        else:
            raw_masks = np.clip(sess.run(["xseg_output:0"], {"xseg_input:0": blobs})[0][:, :, :, 0], 0.0, 1.0).astype(np.float32)
        out_masks: list[np.ndarray] = []
        for i, orig in enumerate(orig_faces_bgr):
            m = raw_masks[i]
            if blur_k and blur_k >= 3:
                k = int(blur_k) | 1
                m = cv2.GaussianBlur(m, (k, k), 0)
            oh, ow = orig.shape[:2]
            if m.shape[0] != oh or m.shape[1] != ow:
                m = cv2.resize(m, (ow, oh), interpolation=cv2.INTER_LINEAR)
            out_masks.append(np.clip(m, 0.0, 1.0))
        return out_masks

    def swap_batch(
        self,
        frames_bgr: list[np.ndarray],
        source_latent_or_atlas: np.ndarray | FaceAtlas,
        settings: SwapSettings,
        *,
        dt: float = 1.0 / 30.0,
        in_place: bool = True,
        batch_size: int = 4,
    ) -> list[tuple[np.ndarray, dict[str, Any]]]:
        """Swap a micro-batch of consecutive frames preserving exact temporal tracking order.

        Detection/tracking runs sequentially so `RobustLandmarkTracker` and `FaceTracker`
        remain 100% deterministic; heavy GPU networks (`inswapper`, `gpen256`, `dfl_xseg`)
        execute in a single batched TRT FP16 call.
        """
        n = len(frames_bgr)
        if n == 0:
            return []
        if n == 1 or batch_size <= 1:
            return [self.swap_frame(f, source_latent_or_atlas, settings, dt=dt, in_place=in_place) for f in frames_bgr]

        self.models.use_trt = settings.use_trt
        self.models.execution_provider = settings.execution_provider
        self.models.vram_budget_mb = settings.vram_budget_mb
        self.tracker.detect_interval = settings.detect_interval
        self.tracker.scene_cut_threshold = settings.scene_cut_threshold
        self.kps_filter.min_cutoff = settings.smooth_min_cutoff
        self.kps_filter.beta = settings.smooth_beta

        results: list[tuple[np.ndarray, dict[str, Any]] | None] = [None] * n
        active_items: list[dict[str, Any]] = []

        # Stage A: sequential detect / track / align
        for i, frame_bgr in enumerate(frames_bgr):
            t0 = time.perf_counter()
            h, w = frame_bgr.shape[:2]
            is_cut = self.tracker.check_scene_cut(frame_bgr)
            if is_cut:
                self.tracker.reset()
                self.robust_tracker.reset()
                self.lab_smoother.reset()
                self.mask_smoother.reset()
                self.flow_stabilizer.reset()

            detect_mode = "full"
            chosen = None
            actor_sim = -1.0
            lock_vec, lock_thresh = _resolve_actor_lock(settings)
            if self.tracker.should_full_detect():
                dets = self.detect_faces(frame_bgr, score_thresh=settings.detect_score)
                if lock_vec is not None and dets:
                    chosen, actor_sim = self._pick_with_target_lock(frame_bgr, dets, lock_vec, lock_thresh)
                else:
                    chosen = self.tracker.pick_best_face(dets)
                if chosen is not None:
                    self.tracker.update(chosen[0], chosen[1], full_detect=True)
            elif settings.roi_tracking:
                roi = self.tracker.get_roi(h, w, pad_ratio=0.7)
                if roi is not None:
                    rx1, ry1, rx2, ry2 = roi
                    crop = frame_bgr[ry1:ry2, rx1:rx2]
                    dets = self.detect_faces(crop, score_thresh=max(0.3, settings.detect_score - 0.1))
                    if dets:
                        shifted = [
                            (d[0] + np.array([rx1, ry1, rx1, ry1], dtype=np.float32),
                             d[1] + np.array([rx1, ry1], dtype=np.float32),
                             d[2])
                            for d in dets
                        ]
                        chosen = self.tracker.pick_best_face(shifted)
                        if chosen is not None:
                            self.tracker.update(chosen[0], chosen[1], full_detect=False)
                            detect_mode = "roi"
                if chosen is None:
                    self.tracker.force_full_detect()

            raw_bbox = chosen[0] if chosen is not None else None
            raw_kps = chosen[1] if chosen is not None else None
            tracked = self.robust_tracker.update(
                raw_bbox, raw_kps, dt=dt, smooth=settings.smooth_landmarks, scene_cut=is_cut
            )
            det_ms = (time.perf_counter() - t0) * 1000.0
            if tracked is None:
                results[i] = (
                    frame_bgr,
                    {
                        "found": False,
                        "detect_mode": "lost",
                        "restorer": "none",
                        "face_px": 0.0,
                        "yaw_factor": 1.0,
                        "actor_status": "none",
                        "actor_sim": round(actor_sim, 3),
                        "timings_ms": {"detect": det_ms},
                    },
                )
                continue
            bbox, kps, is_gap_filled = tracked
            if is_gap_filled:
                self.tracker.last_bbox = bbox.copy()
                self.tracker.last_kps = kps.copy()
                detect_mode = "gap_fill"

            face_px = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
            target_yaw = estimate_yaw_signed(kps)
            latent_512 = source_latent_or_atlas.query(target_yaw) if isinstance(source_latent_or_atlas, FaceAtlas) else source_latent_or_atlas

            restorer_key = self.models.choose_restorer(
                settings.restorer_mode, face_px, mid_px=settings.adaptive_mid_px, high_px=settings.adaptive_high_px
            )
            canvas_size = 512 if restorer_key in ("gfpgan512", "gpen512") else 256
            mat_work = _estimate_affine_matrix(kps, canvas_size)
            orig_work = cv2.warpAffine(frame_bgr, mat_work, (canvas_size, canvas_size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            if canvas_size == 256:
                orig_128 = cv2.resize(orig_work, (128, 128), interpolation=cv2.INTER_AREA)
            else:
                mat_128 = _estimate_affine_matrix(kps, 128)
                orig_128 = cv2.warpAffine(frame_bgr, mat_128, (128, 128), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            orig_sharp = compute_sharpness(orig_work)
            if settings.perceptual_budget and settings.restorer_mode == "adaptive" and restorer_key is not None:
                if perceptual_should_skip_restorer(face_px, orig_sharp):
                    restorer_key = None

            active_items.append({
                "idx": i,
                "frame": frame_bgr,
                "h": h,
                "w": w,
                "kps": kps,
                "face_px": face_px,
                "target_yaw": target_yaw,
                "latent": latent_512,
                "orig_128": orig_128,
                "restorer_key": restorer_key,
                "canvas_size": canvas_size,
                "mat_work": mat_work,
                "orig_work": orig_work,
                "orig_sharp": orig_sharp,
                "detect_mode": detect_mode,
                "det_ms": det_ms,
                "actor_sim": actor_sim,
                "lock_active": lock_vec is not None,
                "lock_thresh": lock_thresh,
                "is_gap_filled": is_gap_filled,
            })

        if not active_items:
            return [r for r in results if r is not None]

        # Stage B: batched inswapper_128
        swapped_128_list = self._run_inswapper_batch(
            [it["orig_128"] for it in active_items],
            [it["latent"] for it in active_items],
            batch_size=batch_size,
        )
        for it, s128 in zip(active_items, swapped_128_list):
            it["swapped_work"] = cv2.resize(s128, (it["canvas_size"], it["canvas_size"]), interpolation=cv2.INTER_CUBIC)

        # Stage C: batched gpen256 restorer (only items with gpen256 & alpha_r > 0.02)
        gpen_idxs = []
        for k, it in enumerate(active_items):
            rk = it["restorer_key"]
            if rk is not None and settings.restorer_blend > 0.0:
                if settings.restorer_mode == "adaptive":
                    ramp = float(np.clip((it["face_px"] - 90.0) / 60.0, 0.0, 1.0))
                    alpha_r = float(np.clip(settings.restorer_blend, 0.0, 1.0)) * ramp
                else:
                    alpha_r = float(np.clip(settings.restorer_blend, 0.0, 1.0))
                it["alpha_r"] = alpha_r
                if alpha_r > 0.02:
                    if rk == "gpen256":
                        gpen_idxs.append(k)
                    else:
                        restored = self._run_restorer(rk, it["swapped_work"])
                        it["swapped_work"] = cv2.addWeighted(restored, alpha_r, it["swapped_work"], 1.0 - alpha_r, 0.0)
        if gpen_idxs:
            gpen_outs = self._run_restorer_batch(
                "gpen256",
                [active_items[k]["swapped_work"] for k in gpen_idxs],
                batch_size=batch_size,
            )
            for k, restored in zip(gpen_idxs, gpen_outs):
                it = active_items[k]
                a = it["alpha_r"]
                it["swapped_work"] = cv2.addWeighted(restored, a, it["swapped_work"], 1.0 - a, 0.0)

        # Stage C2: batched dfl_xseg (avoid double-blurring when mask_blur_px > 0)
        use_xseg = bool(settings.use_xseg_mask and getattr(settings, "xseg_enabled", True))
        blur_px_cfg = int(getattr(settings, "mask_blur_px", 0))
        xseg_blur_k = 0 if blur_px_cfg > 0 else int(settings.xseg_blur)
        xseg_outs: dict[int, np.ndarray] = {}
        if use_xseg:
            xseg_idxs = list(range(len(active_items)))
            masks = self._run_xseg_mask_batch(
                [active_items[k]["orig_work"] for k in xseg_idxs],
                blur_k=xseg_blur_k,
                batch_size=batch_size,
            )
            for k, m in zip(xseg_idxs, masks):
                xseg_outs[k] = m

        # Stage D: sequential mask combine, LAB EMA color match, realism, paste-back
        b_report = self.models.backend_report()
        for k, it in enumerate(active_items):
            canvas_size = it["canvas_size"]
            swapped_work = it["swapped_work"]
            orig_work = it["orig_work"]
            frame_bgr = it["frame"]
            kps = it["kps"]
            target_yaw = it["target_yaw"]
            face_px = it["face_px"]
            h, w = it["h"], it["w"]

            mask = self._get_border_mask(
                canvas_size, settings.mask_top, settings.mask_bottom, settings.mask_left, settings.mask_right, settings.mask_blur
            )
            if use_xseg and k in xseg_outs:
                xm = xseg_outs[k]
                if settings.temporal_stabilize and settings.mask_temporal_ema > 0.0:
                    xm = self.mask_smoother.update(xm, blend_prev=settings.mask_temporal_ema)
                mask = mask * xm
            if settings.diff_threshold > 0.0:
                diff = np.mean(np.abs(swapped_work.astype(np.float32) - orig_work.astype(np.float32)), axis=2) / 255.0
                diff_mask = np.clip(diff / max(0.01, float(settings.diff_threshold)), 0.0, 1.0)
                mask = mask * cv2.GaussianBlur(diff_mask, (7, 7), 0)
            mouth_strength = float(np.clip(settings.restore_mouth, 0.0, 1.0))
            if getattr(settings, "mouth_mask_preserve", False) and mouth_strength < 0.01:
                mouth_strength = 0.85
            if mouth_strength > 0.0:
                kps_aligned = (it["mat_work"][:, :2] @ kps.T).T + it["mat_work"][:, 2]
                mouth_m = _create_mouth_restore_mask(canvas_size, kps_aligned)
                mask = mask * (1.0 - mouth_m * mouth_strength)
            erode_px = int(getattr(settings, "mask_erode", 0))
            blur_px = int(getattr(settings, "mask_blur_px", 0))
            if erode_px != 0 or blur_px > 0:
                mask = _refine_mask_edges(mask, erode_px=erode_px, blur_px=blur_px)

            if settings.color_match_lab:
                swapped_work = self._color_match_lab(swapped_work, orig_work, mask, settings.color_match_ema)

            if settings.temporal_stabilize and settings.temporal_flow_blend > 0.0:
                swapped_work = self.flow_stabilizer.stabilize(
                    swapped_work, orig_work, mask, strength=settings.temporal_flow_blend
                )

            self._frame_counter += 1
            if settings.realism_pass:
                swapped_work = apply_realism_pass(
                    swapped_work,
                    orig_work,
                    mask,
                    relight_strength=settings.relight_strength,
                    grain_strength=settings.grain_strength,
                    match_sharpness=settings.match_sharpness,
                    eye_catchlight=True,
                    frame_idx=self._frame_counter,
                    orig_sharp=it.get("orig_sharp"),
                )

            yaw_factor = _compute_yaw_factor(kps) if settings.angle_aware_blend else 1.0
            strength = float(np.clip(settings.swap_strength * yaw_factor, 0.0, 1.0))
            mask_2d = (mask * strength).astype(np.float32)
            if abs(target_yaw) > 0.35:
                xs = np.linspace(0.0, 1.0, canvas_size, dtype=np.float32)
                taper = np.clip(xs / 0.28, 0.0, 1.0) if target_yaw > 0 else np.clip((1.0 - xs) / 0.28, 0.0, 1.0)
                mask_2d *= taper[np.newaxis, :]

            inv_mat = cv2.invertAffineTransform(it["mat_work"])
            corners = np.array(
                [[0.0, 0.0], [canvas_size, 0.0], [canvas_size, canvas_size], [0.0, canvas_size]],
                dtype=np.float32,
            )
            pts = (inv_mat[:, :2] @ corners.T).T + inv_mat[:, 2]
            x1 = max(0, int(np.floor(pts[:, 0].min())) - 2)
            y1 = max(0, int(np.floor(pts[:, 1].min())) - 2)
            x2 = min(w, int(np.ceil(pts[:, 0].max())) + 2)
            y2 = min(h, int(np.ceil(pts[:, 1].max())) + 2)
            out = frame_bgr if in_place else frame_bgr.copy()
            if x2 > x1 and y2 > y1:
                rw, rh = x2 - x1, y2 - y1
                inv_roi = inv_mat.copy()
                inv_roi[0, 2] -= x1
                inv_roi[1, 2] -= y1
                warped_face = cv2.warpAffine(swapped_work, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                warped_mask = np.clip(
                    cv2.warpAffine(mask_2d, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
                    0.0,
                    1.0,
                )[..., np.newaxis]
                roi = out[y1:y2, x1:x2].astype(np.float32)
                out[y1:y2, x1:x2] = np.clip(roi * (1.0 - warped_mask) + warped_face.astype(np.float32) * warped_mask + 0.5, 0.0, 255.0).astype(np.uint8)

            sim_val = float(it.get("actor_sim", -1.0))
            if it.get("is_gap_filled") or abs(target_yaw) > 0.45:
                actor_status = "borderline"
            elif it.get("lock_active") and sim_val >= 0.0 and sim_val < float(it.get("lock_thresh", 0.45)) + 0.08:
                actor_status = "borderline"
            else:
                actor_status = "locked"

            results[it["idx"]] = (
                out,
                {
                    "found": True,
                    "detect_mode": it["detect_mode"],
                    "restorer": it["restorer_key"] or "none",
                    "face_px": round(face_px, 1),
                    "yaw_factor": round(yaw_factor, 2),
                    "target_yaw": round(target_yaw, 2),
                    "actor_status": actor_status,
                    "actor_sim": round(sim_val, 3),
                    "backends": b_report,
                    "timings_ms": {"detect": it["det_ms"]},
                },
            )

        return [r for r in results if r is not None]

    # ---- Sub-steps ---------------------------------------------------------------

    def _run_inswapper(self, face_128_bgr: np.ndarray, latent_512: np.ndarray) -> np.ndarray:
        sess = self.models.get_session("inswapper", allow_trt=True, input_tag="s128")
        if _HAS_CUDA_TORCH and sess.get_providers()[0] in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            rgb = face_128_bgr[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
            t_in = torch.from_numpy(np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].copy()).to("cuda", dtype=torch.float16)
            t_src = torch.from_numpy(latent_512.astype(np.float16).reshape(1, 512).copy()).to("cuda", dtype=torch.float16)
            t_out = self._run_ort_gpu(sess, {"target": t_in, "source": t_src}, "output", (1, 3, 128, 128), np.float16, torch.float16)
            out = (t_out[0].permute(1, 2, 0).float() * 255.0).clamp(0.0, 255.0).byte().cpu().numpy()
            return out[:, :, ::-1]

        rgb = face_128_bgr[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float16)
        src = latent_512.astype(np.float16).reshape(1, 512)
        out = sess.run(["output"], {"target": blob, "source": src})[0][0]
        out = np.transpose(out.astype(np.float32), (1, 2, 0))
        out = np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)
        return out[:, :, ::-1]

    def _run_restorer(self, restorer_key: str, face_bgr: np.ndarray) -> np.ndarray:
        size = 256 if restorer_key == "gpen256" else 512
        inp = cv2.resize(face_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
        rgb = (inp[:, :, ::-1].astype(np.float32) * (1.0 / 255.0) - 0.5) * 2.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].copy()

        use_trt_for_restorer = (restorer_key == "gpen256")
        tag = "trt_fp16_256" if restorer_key == "gpen256" else f"s{size}"
        sess = self.models.get_session(restorer_key, allow_trt=use_trt_for_restorer, input_tag=tag)
        if _HAS_CUDA_TORCH and sess.get_providers()[0] in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            t_in = torch.from_numpy(blob).to("cuda", dtype=torch.float32)
            t_out = self._run_ort_gpu(sess, {"input": t_in}, "output", (1, 3, size, size), np.float32, torch.float32)
            out = ((t_out[0].permute(1, 2, 0) + 1.0) * 127.5).clamp(0.0, 255.0).byte().cpu().numpy()
            return out[:, :, ::-1]

        out = sess.run(["output"], {"input": blob})[0][0]
        out = np.transpose(out, (1, 2, 0))
        out = np.clip((out + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
        return out[:, :, ::-1]

    def _run_xseg_mask(self, orig_face_bgr: np.ndarray, blur_k: int = 11) -> np.ndarray:
        h, w = orig_face_bgr.shape[:2]
        inp = cv2.resize(orig_face_bgr, (256, 256), interpolation=cv2.INTER_LINEAR)
        blob = (inp.astype(np.float32) * (1.0 / 255.0))[np.newaxis, ...].copy()

        sess = self.models.get_session("dfl_xseg", allow_trt=True, input_tag="trt_fp16_3")
        if _HAS_CUDA_TORCH and sess.get_providers()[0] in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            t_in = torch.from_numpy(blob).to("cuda", dtype=torch.float32)
            t_out = self._run_ort_gpu(sess, {"xseg_input:0": t_in}, "xseg_output:0", (1, 256, 256, 1), np.float32, torch.float32)
            mask = t_out[0, :, :, 0].clamp(0.0, 1.0).cpu().numpy()
        else:
            mask = sess.run(["xseg_output:0"], {"xseg_input:0": blob})[0][0, :, :, 0]
            mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
        if blur_k and blur_k >= 3:
            k = int(blur_k) | 1
            mask = cv2.GaussianBlur(mask, (k, k), 0)
        if mask.shape[0] != h or mask.shape[1] != w:
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(mask, 0.0, 1.0)

    def _color_match_lab(self, src_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray, ema_alpha: float) -> np.ndarray:
        """Masked, gamut-clamped Reinhard LAB color transfer with EMA smoothing.

        Erodes the mask before computing 64x64 statistics so background pixels
        never shift skin tone, and clamps a/b gains to [0.6, 1.4] to prevent
        8-bit cyan/magenta clipping.
        """
        self.lab_smoother.alpha = float(np.clip(ema_alpha, 0.02, 1.0))
        small_src = cv2.resize(src_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        small_ref = cv2.resize(ref_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        small_msk = cv2.resize(mask, (64, 64), interpolation=cv2.INTER_AREA)
        bin_msk = (small_msk > 0.45).astype(np.uint8)
        bin_msk = cv2.erode(bin_msk, np.ones((3, 3), np.uint8), iterations=1)
        valid = bin_msk > 0
        if np.count_nonzero(valid) < 24:
            return src_bgr

        s_lab_small = cv2.cvtColor(small_src, cv2.COLOR_BGR2LAB).astype(np.float32)
        r_lab_small = cv2.cvtColor(small_ref, cv2.COLOR_BGR2LAB).astype(np.float32)
        src_mean = s_lab_small[valid].mean(axis=0)
        src_std = np.maximum(s_lab_small[valid].std(axis=0), 1e-3)
        ref_mean = r_lab_small[valid].mean(axis=0)
        ref_std = np.maximum(r_lab_small[valid].std(axis=0), 1e-3)

        smooth_mean, smooth_std = self.lab_smoother.update(ref_mean, ref_std)
        # Conservative L gain & clamped a/b gain to prevent 8-bit gamut clipping
        scale = smooth_std / src_std
        scale[0] = float(np.clip(scale[0], 0.72, 1.28))
        scale[1] = float(np.clip(scale[1], 0.60, 1.40))
        scale[2] = float(np.clip(scale[2], 0.60, 1.40))
        # Blend L shift slightly conservatively (75%) for natural shadow preservation
        target_mean = src_mean * 0.25 + smooth_mean * 0.75
        target_mean[1:] = smooth_mean[1:]
        bias = target_mean - src_mean * scale

        src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB)
        ramp = np.arange(256, dtype=np.float32)[:, np.newaxis]
        lut = np.clip(ramp * scale + bias, 0.0, 255.0).astype(np.uint8).reshape(1, 256, 3)
        out_lab = cv2.LUT(src_lab, lut)
        return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)

    # ---- Main per-frame entry point ----------------------------------------------

    def swap_frame(
        self,
        frame_bgr: np.ndarray,
        source_latent_or_atlas: np.ndarray | FaceAtlas,
        settings: SwapSettings,
        *,
        dt: float = 1.0 / 30.0,
        force_full_detect: bool = False,
        capture_stages: bool = False,
        in_place: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Swap the tracked/primary face in `frame_bgr`.

        Returns (output_bgr, metadata_dict) including `timings_ms` and optional `stages`.
        """
        h, w = frame_bgr.shape[:2]
        self.models.use_trt = settings.use_trt
        self.models.execution_provider = settings.execution_provider
        self.models.vram_budget_mb = settings.vram_budget_mb
        self.tracker.detect_interval = settings.detect_interval
        self.tracker.scene_cut_threshold = settings.scene_cut_threshold
        self.kps_filter.min_cutoff = settings.smooth_min_cutoff
        self.kps_filter.beta = settings.smooth_beta

        timings = {
            "detect": 0.0,
            "swap": 0.0,
            "restore": 0.0,
            "xseg": 0.0,
            "color": 0.0,
            "realism": 0.0,
            "paste": 0.0,
        }
        stages: dict[str, np.ndarray] = {}

        # 1. Detect / Track (with 2-pass head-centered crop for wide shots + RobustLandmarkTracker!)
        t0 = time.perf_counter()
        is_cut = False if force_full_detect else self.tracker.check_scene_cut(frame_bgr)
        if is_cut:
            self.tracker.reset()
            self.robust_tracker.reset()
            self.lab_smoother.reset()
            self.mask_smoother.reset()
            self.flow_stabilizer.reset()

        detect_mode = "full"
        chosen = None
        actor_sim = -1.0
        lock_vec, lock_thresh = _resolve_actor_lock(settings)
        if force_full_detect or self.tracker.should_full_detect():
            dets = self.detect_faces(frame_bgr, score_thresh=settings.detect_score)
            if lock_vec is not None and dets:
                chosen, actor_sim = self._pick_with_target_lock(frame_bgr, dets, lock_vec, lock_thresh)
            else:
                chosen = self.tracker.pick_best_face(dets)
            # FreeMoCap-style 2-pass head-centered crop refinement for small/wide-shot faces (<120px)
            if chosen is not None:
                cb = chosen[0]
                cw, ch = float(cb[2] - cb[0]), float(cb[3] - cb[1])
                if max(cw, ch) < 120.0:
                    side = max(cw, ch) * 2.2
                    cx, cy = 0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])
                    rx1 = max(0, int(round(cx - side * 0.5)))
                    ry1 = max(0, int(round(cy - side * 0.5)))
                    rx2 = min(w, int(round(cx + side * 0.5)))
                    ry2 = min(h, int(round(cy + side * 0.5)))
                    if (rx2 - rx1) >= 32 and (ry2 - ry1) >= 32:
                        crop = frame_bgr[ry1:ry2, rx1:rx2]
                        rdets = self.detect_faces(crop, score_thresh=max(0.3, settings.detect_score - 0.1))
                        if rdets:
                            shifted = [
                                (d[0] + np.array([rx1, ry1, rx1, ry1], dtype=np.float32),
                                 d[1] + np.array([rx1, ry1], dtype=np.float32),
                                 d[2])
                                for d in rdets
                            ]
                            refined = max(shifted, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]) * d[2])
                            chosen = refined
                            detect_mode = "full+crop"
                self.tracker.update(chosen[0], chosen[1], full_detect=True)
        elif settings.roi_tracking:
            roi = self.tracker.get_roi(h, w, pad_ratio=0.7)
            if roi is not None:
                rx1, ry1, rx2, ry2 = roi
                crop = frame_bgr[ry1:ry2, rx1:rx2]
                dets = self.detect_faces(crop, score_thresh=max(0.3, settings.detect_score - 0.1))
                if dets:
                    shifted = [
                        (d[0] + np.array([rx1, ry1, rx1, ry1], dtype=np.float32),
                         d[1] + np.array([rx1, ry1], dtype=np.float32),
                         d[2])
                        for d in dets
                    ]
                    chosen = self.tracker.pick_best_face(shifted)
                    if chosen is not None:
                        self.tracker.update(chosen[0], chosen[1], full_detect=False)
                        detect_mode = "roi"
            if chosen is None:
                self.tracker.force_full_detect()

        # Apply PointGate + Velocity-Decay Gap Fill (prevents 1-frame unswapped flashes & wrong-face jumps)
        if force_full_detect:
            if chosen is None:
                return frame_bgr, {
                    "found": False,
                    "detect_mode": detect_mode,
                    "restorer": "none",
                    "face_px": 0.0,
                    "yaw_factor": 1.0,
                    "actor_status": "none",
                    "actor_sim": round(actor_sim, 3),
                    "timings_ms": timings,
                    "stages": stages,
                }
            bbox, raw_kps, _score = chosen
            kps = self.kps_filter(raw_kps, dt=dt) if settings.smooth_landmarks else raw_kps
            is_gap_filled = False
        else:
            raw_bbox = chosen[0] if chosen is not None else None
            raw_kps = chosen[1] if chosen is not None else None
            tracked = self.robust_tracker.update(
                raw_bbox, raw_kps, dt=dt, smooth=settings.smooth_landmarks, scene_cut=is_cut
            )
            if tracked is None:
                timings["detect"] = (time.perf_counter() - t0) * 1000.0
                return frame_bgr, {
                    "found": False,
                    "detect_mode": "lost",
                    "restorer": "none",
                    "face_px": 0.0,
                    "yaw_factor": 1.0,
                    "actor_status": "none",
                    "actor_sim": round(actor_sim, 3),
                    "timings_ms": timings,
                    "stages": stages,
                }
            bbox, kps, is_gap_filled = tracked
            if is_gap_filled:
                self.tracker.last_bbox = bbox.copy()
                self.tracker.last_kps = kps.copy()
                detect_mode = "gap_fill"

        timings["detect"] = (time.perf_counter() - t0) * 1000.0
        face_px = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        target_yaw = estimate_yaw_signed(kps)

        # Query Face Atlas by yaw angle (or direct numpy vector)
        if isinstance(source_latent_or_atlas, FaceAtlas):
            latent_512 = source_latent_or_atlas.query(target_yaw)
        else:
            latent_512 = source_latent_or_atlas

        # 2. Perceptual Quality Budget + Adaptive Restorer selection + Single-Pass Align (256px)
        restorer_key = self.models.choose_restorer(
            settings.restorer_mode,
            face_px,
            mid_px=settings.adaptive_mid_px,
            high_px=settings.adaptive_high_px,
        )
        canvas_size = 512 if restorer_key in ("gfpgan512", "gpen512") else 256
        mat_work = _estimate_affine_matrix(kps, canvas_size)
        orig_work = cv2.warpAffine(frame_bgr, mat_work, (canvas_size, canvas_size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        if canvas_size == 256:
            orig_128 = cv2.resize(orig_work, (128, 128), interpolation=cv2.INTER_AREA)
        else:
            mat_128 = _estimate_affine_matrix(kps, 128)
            orig_128 = cv2.warpAffine(frame_bgr, mat_128, (128, 128), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))

        t0 = time.perf_counter()
        swapped_128 = self._run_inswapper(orig_128, latent_512)
        timings["swap"] = (time.perf_counter() - t0) * 1000.0

        swapped_work = cv2.resize(swapped_128, (canvas_size, canvas_size), interpolation=cv2.INTER_CUBIC)
        orig_sharp = compute_sharpness(orig_work)

        if settings.perceptual_budget and settings.restorer_mode == "adaptive" and restorer_key is not None:
            if perceptual_should_skip_restorer(face_px, orig_sharp):
                restorer_key = None

        if capture_stages:
            stages["detect"] = orig_work.copy()
            stages["swap"] = swapped_work.copy()

        # 4. Restore with smooth size-based ramp + closed-eye GPEN hallucination guard
        closed_eye_score = _detect_closed_eyes_score_cpu(orig_work)
        if restorer_key is not None and settings.restorer_blend > 0.0:
            t0 = time.perf_counter()
            if settings.restorer_mode == "adaptive":
                ramp = float(np.clip((face_px - 90.0) / 60.0, 0.0, 1.0))
                alpha_r = float(np.clip(settings.restorer_blend, 0.0, 1.0)) * ramp
            else:
                alpha_r = float(np.clip(settings.restorer_blend, 0.0, 1.0))
            if closed_eye_score > 0.15:
                # Suppress GPEN's open-eye prior on blinking/closed eyelids!
                alpha_r *= max(0.18, 1.0 - closed_eye_score * 0.82)
            if alpha_r > 0.02:
                restored = self._run_restorer(restorer_key, swapped_work)
                swapped_work = cv2.addWeighted(restored, alpha_r, swapped_work, 1.0 - alpha_r, 0.0)
            timings["restore"] = (time.perf_counter() - t0) * 1000.0
        if capture_stages:
            stages["restore"] = swapped_work.copy()

        # 5. VisoMaster 4-Side Border Mask (+ XSeg + Differencing + Inner-Mouth/Teeth preservation + Erode/Blur)
        # Apply mask_blur_px ONCE inside _refine_mask_edges (avoid double-blurring with XSeg).
        use_xseg = bool(settings.use_xseg_mask and getattr(settings, "xseg_enabled", True))
        blur_px = int(getattr(settings, "mask_blur_px", 0))
        xseg_blur_k = 0 if blur_px > 0 else int(settings.xseg_blur)
        mask = self._get_border_mask(
            canvas_size,
            settings.mask_top,
            settings.mask_bottom,
            settings.mask_left,
            settings.mask_right,
            settings.mask_blur,
        )
        if use_xseg:
            t0 = time.perf_counter()
            xseg = self._run_xseg_mask(orig_work, blur_k=xseg_blur_k)
            xseg = _close_mask_holes_cpu(xseg, k=11)  # patch nose-bridge dark cutout
            if settings.temporal_stabilize and not force_full_detect and settings.mask_temporal_ema > 0.0:
                xseg = self.mask_smoother.update(xseg, blend_prev=settings.mask_temporal_ema)
            mask = mask * xseg
            timings["xseg"] = (time.perf_counter() - t0) * 1000.0
        if settings.diff_threshold > 0.0:
            # Keep original pixels where difference exceeds threshold (glasses/bangs/hands)
            diff = np.mean(np.abs(swapped_work.astype(np.float32) - orig_work.astype(np.float32)), axis=2) / 255.0
            diff_mask = np.clip(diff / max(0.01, float(settings.diff_threshold)), 0.0, 1.0)
            diff_mask = cv2.GaussianBlur(diff_mask, (7, 7), 0)
            mask = mask * diff_mask
        mouth_strength = float(np.clip(settings.restore_mouth, 0.0, 1.0))
        if getattr(settings, "mouth_mask_preserve", False) and mouth_strength < 0.01:
            mouth_strength = 0.85
        if mouth_strength > 0.0:
            kps_aligned = (mat_work[:, :2] @ kps.T).T + mat_work[:, 2]
            mouth_m = _create_mouth_restore_mask(canvas_size, kps_aligned)
            mask = mask * (1.0 - mouth_m * mouth_strength)
        erode_px = int(getattr(settings, "mask_erode", 0))
        blur_px = int(getattr(settings, "mask_blur_px", 0))
        if erode_px != 0 or blur_px > 0:
            mask = _refine_mask_edges(mask, erode_px=erode_px, blur_px=blur_px)
        if capture_stages:
            stages["xseg"] = cv2.cvtColor((mask * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # 6. EMA LAB Color Match
        if settings.color_match_lab:
            t0 = time.perf_counter()
            swapped_work = self._color_match_lab(swapped_work, orig_work, mask, settings.color_match_ema)
            timings["color"] = (time.perf_counter() - t0) * 1000.0
        if capture_stages:
            stages["color"] = swapped_work.copy()

        # 6.5. Zero-VRAM Optical Flow Temporal Deflicker (DIS ULTRAFAST + motion/occlusion guard)
        if settings.temporal_stabilize and not force_full_detect and settings.temporal_flow_blend > 0.0:
            t0 = time.perf_counter()
            swapped_work = self.flow_stabilizer.stabilize(
                swapped_work, orig_work, mask, strength=settings.temporal_flow_blend
            )
            timings["stabilize"] = (time.perf_counter() - t0) * 1000.0

        # 7. Zero-AI Realism Pass (fast low-freq relight + eye catchlights + tiled grain + blur match)
        self._frame_counter += 1
        if settings.realism_pass:
            t0 = time.perf_counter()
            swapped_work = apply_realism_pass(
                swapped_work,
                orig_work,
                mask,
                relight_strength=settings.relight_strength,
                grain_strength=settings.grain_strength,
                match_sharpness=settings.match_sharpness,
                eye_catchlight=True,
                closed_eye_score=closed_eye_score,
                frame_idx=self._frame_counter,
                orig_sharp=orig_sharp,
            )
            timings["realism"] = (time.perf_counter() - t0) * 1000.0
        if capture_stages:
            stages["realism"] = swapped_work.copy()

        # 8. Asymmetric far-side yaw feather + angle-aware blend + FAST ROI-ONLY paste back
        t0 = time.perf_counter()
        yaw_factor = _compute_yaw_factor(kps) if settings.angle_aware_blend else 1.0
        strength = float(np.clip(settings.swap_strength * yaw_factor, 0.0, 1.0))
        mask_2d = (mask * strength).astype(np.float32)
        if abs(target_yaw) > 0.35:
            # Feather the far cheek slightly wider on strong profiles
            xs = np.linspace(0.0, 1.0, canvas_size, dtype=np.float32)
            taper = np.clip(xs / 0.28, 0.0, 1.0) if target_yaw > 0 else np.clip((1.0 - xs) / 0.28, 0.0, 1.0)
            mask_2d *= taper[np.newaxis, :]

        inv_mat = cv2.invertAffineTransform(mat_work)
        corners = np.array(
            [[0.0, 0.0], [canvas_size, 0.0], [canvas_size, canvas_size], [0.0, canvas_size]],
            dtype=np.float32,
        )
        pts = (inv_mat[:, :2] @ corners.T).T + inv_mat[:, 2]
        x1 = max(0, int(np.floor(pts[:, 0].min())) - 2)
        y1 = max(0, int(np.floor(pts[:, 1].min())) - 2)
        x2 = min(w, int(np.ceil(pts[:, 0].max())) + 2)
        y2 = min(h, int(np.ceil(pts[:, 1].max())) + 2)

        if x2 <= x1 or y2 <= y1:
            return frame_bgr, {
                "found": False,
                "detect_mode": detect_mode,
                "restorer": restorer_key or "none",
                "face_px": round(face_px, 1),
                "yaw_factor": round(yaw_factor, 2),
                "timings_ms": timings,
                "stages": stages,
            }

        rw, rh = x2 - x1, y2 - y1
        inv_roi = inv_mat.copy()
        inv_roi[0, 2] -= x1
        inv_roi[1, 2] -= y1

        warped_face = cv2.warpAffine(swapped_work, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_mask = np.clip(
            cv2.warpAffine(mask_2d, inv_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT),
            0.0,
            1.0,
        )

        out = frame_bgr if in_place else frame_bgr.copy()
        blended = cv2.blendLinear(warped_face, out[y1:y2, x1:x2], warped_mask, 1.0 - warped_mask)
        if capture_stages and getattr(settings, "mask_debug_overlay", False):
            # VisoMaster-style semi-transparent mask tint overlay for edge tuning (preview only)
            tint = np.zeros_like(blended)
            tint[..., 1] = 220  # green tint for active swap mask
            tint[..., 0] = 60
            alpha = warped_mask * 0.42
            blended = cv2.blendLinear(tint, blended, alpha, 1.0 - alpha)
        out[y1:y2, x1:x2] = blended
        timings["paste"] = (time.perf_counter() - t0) * 1000.0
        if capture_stages:
            stages["final"] = out

        if is_gap_filled or abs(target_yaw) > 0.45:
            actor_status = "borderline"
        elif lock_vec is not None and actor_sim >= 0.0 and actor_sim < (lock_thresh + 0.08):
            actor_status = "borderline"
        else:
            actor_status = "locked"

        return out, {
            "found": True,
            "detect_mode": detect_mode,
            "restorer": restorer_key or "none",
            "face_px": round(face_px, 1),
            "yaw_factor": round(yaw_factor, 2),
            "target_yaw": round(target_yaw, 2),
            "actor_status": actor_status,
            "actor_sim": round(actor_sim, 3),
            "backends": self.models.backend_report(),
            "timings_ms": timings,
            "stages": stages,
        }

    # ---- Phase 2: NV12-Native GPU-Resident Pipeline (Zero 4K RGB round-trip) ----

    def _ensure_static_sessions(self) -> None:
        if self._static_inswap is None:
            s = self.models.get_session("inswapper", allow_trt=True, input_tag="s128")
            self._static_inswap = StaticGpuSession(
                s,
                {"target": ((1, 3, 128, 128), torch.float16), "source": ((1, 512), torch.float16)},
                "output",
                (1, 3, 128, 128),
                torch.float16,
            )
        if self._static_gpen is None:
            s = self.models.get_session("gpen256", allow_trt=True, input_tag="trt_fp16_256")
            self._static_gpen = StaticGpuSession(
                s,
                {"input": ((1, 3, 256, 256), torch.float32)},
                "output",
                (1, 3, 256, 256),
                torch.float32,
            )
        if self._static_det is None:
            s = self.models.get_session("retinaface", allow_trt=True, input_tag="s640")
            self._static_det = StaticMultiOutGpuSession(
                s, "input.1", (1, 3, 640, 640), torch.float32, _RF_SCORES + _RF_BBOXES + _RF_KPSS
            )
        if self._det_canvas_gpu is None:
            self._det_canvas_gpu = torch.empty((1, 3, 640, 640), dtype=torch.float32, device="cuda")

    def _run_xseg_static_gpu(self, orig_work_bgr_nhwc: "torch.Tensor") -> "torch.Tensor":
        """Must run exclusively on `self._xseg_pool` thread (owns `dfl_xseg` session)."""
        if self._static_xseg is None:
            s = self.models.get_session("dfl_xseg", allow_trt=True, input_tag="trt_fp16_3")
            self._static_xseg = StaticGpuSession(
                s,
                {"xseg_input:0": ((1, 256, 256, 3), torch.float32)},
                "xseg_output:0",
                (1, 256, 256, 1),
                torch.float32,
            )
        out = self._static_xseg.run(**{"xseg_input:0": orig_work_bgr_nhwc})
        return out.permute(0, 3, 1, 2).clamp(0.0, 1.0).clone()

    def _decode_rf_outputs(
        self, outputs: list[np.ndarray], det_scale: float, score_thresh: float, ox: float = 0.0, oy: float = 0.0
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        scores_all, bboxes_all, kpss_all = [], [], []
        for idx, stride in enumerate(_RF_STRIDES):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + 3] * stride
            kps_preds = outputs[idx + 6] * stride
            pos = np.where(scores >= score_thresh)[0]
            if pos.size == 0:
                continue
            feat = 640 // stride
            anchors = self._get_anchors(feat, feat, stride)[pos]
            b = bbox_preds[pos]
            k = kps_preds[pos]
            boxes = np.stack(
                [anchors[:, 0] - b[:, 0], anchors[:, 1] - b[:, 1], anchors[:, 0] + b[:, 2], anchors[:, 1] + b[:, 3]],
                axis=-1,
            ) / det_scale
            if ox or oy:
                boxes[:, [0, 2]] += ox
                boxes[:, [1, 3]] += oy
            kps = np.zeros((len(pos), 5, 2), dtype=np.float32)
            for p_idx in range(5):
                kps[:, p_idx, 0] = (anchors[:, 0] + k[:, p_idx * 2]) / det_scale + ox
                kps[:, p_idx, 1] = (anchors[:, 1] + k[:, p_idx * 2 + 1]) / det_scale + oy
            scores_all.append(scores[pos])
            bboxes_all.append(boxes)
            kpss_all.append(kps)
        if not scores_all:
            return []
        sc = np.concatenate(scores_all)
        bb = np.concatenate(bboxes_all)
        kp = np.concatenate(kpss_all)
        keep = _nms(bb, sc, thresh=0.4)
        return [(bb[i], kp[i], float(sc[i])) for i in keep]

    def _detect_from_roi_gpu(
        self, nv12_gpu: "torch.Tensor", h: int, w: int, roi: tuple[int, int, int, int], score_thresh: float, matrix: str
    ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        rx1, ry1, rx2, ry2 = (roi[0] // 2) * 2, (roi[1] // 2) * 2, (roi[2] // 2) * 2, (roi[3] // 2) * 2
        if (rx2 - rx1) < 32 or (ry2 - ry1) < 32:
            return []
        rgb_roi = nv12_to_rgb_roi(nv12_gpu, h, w, (rx1, ry1, rx2, ry2), matrix=matrix)
        rh, rw = int(rgb_roi.shape[-2]), int(rgb_roi.shape[-1])
        im_ratio = float(rh) / max(1.0, float(rw))
        if im_ratio > 1.0:
            nh, nw = 640, max(2, int(640 / im_ratio))
        else:
            nw, nh = 640, max(2, int(640 * im_ratio))
        det_scale = float(nh) / max(1.0, float(rh))
        resized = F.interpolate(rgb_roi, size=(nh, nw), mode="bilinear", align_corners=False)
        self._det_canvas_gpu.zero_()
        self._det_canvas_gpu[0, :, :nh, :nw] = (resized[0] - 127.5) * (1.0 / 128.0)
        outs = self._static_det.run(self._det_canvas_gpu)
        return self._decode_rf_outputs(outs, det_scale, score_thresh, ox=float(rx1), oy=float(ry1))

    def _get_border_mask_gpu(
        self, size: int, top: float, bottom: float, left: float, right: float, blur_ratio: float
    ) -> "torch.Tensor":
        key = (size, round(top, 3), round(bottom, 3), round(left, 3), round(right, 3), round(blur_ratio, 3))
        t = self._soft_mask_gpu_cache.get(key)
        if t is None:
            if len(self._soft_mask_gpu_cache) > 16:
                self._soft_mask_gpu_cache.clear()
            m_np = self._get_border_mask(size, top, bottom, left, right, blur_ratio)
            t = torch.from_numpy(m_np.copy()).to("cuda", dtype=torch.float32)[None, None]
            self._soft_mask_gpu_cache[key] = t
        return t

    @torch.inference_mode()
    def swap_frame_nv12_gpu(
        self,
        nv12_gpu: "torch.Tensor",
        h: int,
        w: int,
        source_latent_or_atlas: np.ndarray | FaceAtlas,
        settings: SwapSettings,
        *,
        matrix: str = "bt709",
        dt: float = 1.0 / 25.0,
        out_hw: tuple[int, int] | None = None,
    ) -> tuple["torch.Tensor", dict[str, Any]]:
        """Full NV12-native GPU-resident swap pipeline (zero 4K RGB conversions!).

        Overlaps `(inswapper -> upscale -> gpen256)` on the caller thread with
        `dfl_xseg` on a dedicated single-thread executor (`self._xseg_pool`).
        """
        self.models.use_trt = settings.use_trt
        self.models.execution_provider = settings.execution_provider
        self.models.vram_budget_mb = settings.vram_budget_mb
        self.tracker.detect_interval = settings.detect_interval
        self.tracker.scene_cut_threshold = settings.scene_cut_threshold
        self.kps_filter.min_cutoff = settings.smooth_min_cutoff
        self.kps_filter.beta = settings.smooth_beta
        self._ensure_static_sessions()

        timings = {"detect": 0.0, "swap": 0.0, "restore": 0.0, "xseg": 0.0, "color": 0.0, "stabilize": 0.0, "realism": 0.0, "paste": 0.0}

        # 1. Fast GPU luma scene-cut check (tiny strided slice of Y plane — zero RGB!)
        t0 = time.perf_counter()
        step = max(1, min(h, w) // 360)
        y_thumb = F.adaptive_avg_pool2d(nv12_gpu[:h:step, :w:step].float()[None, None], (36, 64))[0, 0].cpu().numpy()
        is_cut = False
        if self.tracker._prev_thumb is not None:
            if float(np.mean(np.abs(y_thumb - self.tracker._prev_thumb))) >= self.tracker.scene_cut_threshold:
                is_cut = True
        self.tracker._prev_thumb = y_thumb
        if is_cut:
            self.reset_temporal_state()

        # 2. Detect / ROI track straight from NV12
        detect_mode = "full"
        chosen = None
        actor_sim = -1.0
        lock_vec, lock_thresh = _resolve_actor_lock(settings)
        if self.tracker.should_full_detect():
            canvas, det_scale = nv12_to_det640_rgb(nv12_gpu, h, w, matrix=matrix, out_canvas=self._det_canvas_gpu)
            outs = self._static_det.run(canvas)
            dets = self._decode_rf_outputs(outs, det_scale, settings.detect_score)
            if lock_vec is not None and dets:
                # Only convert ROI to CPU BGR when Actor Lock needs ArcFace embedding
                best_d, best_sim = None, -1.0
                for d in dets:
                    bx = (max(0, int(d[0][0]) // 2 * 2), max(0, int(d[0][1]) // 2 * 2),
                          min(w, (int(d[0][2]) + 1) // 2 * 2), min(h, (int(d[0][3]) + 1) // 2 * 2))
                    if bx[2] - bx[0] >= 16 and bx[3] - bx[1] >= 16:
                        crop_rgb = nv12_to_rgb_roi(nv12_gpu, h, w, bx, matrix=matrix)
                        crop_bgr = crop_rgb[0].permute(1, 2, 0).flip(-1).byte().cpu().numpy()
                        kps_local = d[1] - np.array([bx[0], bx[1]], dtype=np.float32)
                        emb = self.extract_raw_arcface(crop_bgr, kps_local)
                        sim = float(np.dot(emb, lock_vec))
                        if sim >= lock_thresh and sim > best_sim:
                            best_sim = sim
                            best_d = d
                chosen, actor_sim = best_d, (best_sim if best_d is not None else -1.0)
            else:
                chosen = self.tracker.pick_best_face(dets)
            if chosen is not None:
                self.tracker.update(chosen[0], chosen[1], full_detect=True)
        elif settings.roi_tracking:
            roi = self.tracker.get_roi(h, w, pad_ratio=0.7)
            if roi is not None:
                dets = self._detect_from_roi_gpu(nv12_gpu, h, w, roi, max(0.3, settings.detect_score - 0.1), matrix)
                if dets:
                    chosen = self.tracker.pick_best_face(dets)
                    if chosen is not None:
                        self.tracker.update(chosen[0], chosen[1], full_detect=False)
                        detect_mode = "roi"
            if chosen is None:
                self.tracker.force_full_detect()

        raw_bbox = chosen[0] if chosen is not None else None
        raw_kps = chosen[1] if chosen is not None else None
        tracked = self.robust_tracker.update(raw_bbox, raw_kps, dt=dt, smooth=settings.smooth_landmarks, scene_cut=is_cut)
        timings["detect"] = (time.perf_counter() - t0) * 1000.0
        if tracked is None:
            if out_hw is not None and out_hw != (h, w):
                nv12_gpu = downscale_nv12_gpu(nv12_gpu, h, w, out_hw[0], out_hw[1])
            return nv12_gpu, {
                "found": False, "detect_mode": "lost", "restorer": "none",
                "face_px": 0.0, "actor_status": "none", "actor_sim": round(actor_sim, 3),
                "timings_ms": timings,
            }

        bbox, kps, is_gap_filled = tracked
        if is_gap_filled:
            self.tracker.last_bbox = bbox.copy()
            self.tracker.last_kps = kps.copy()
            detect_mode = "gap_fill"

        face_px = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
        target_yaw = estimate_yaw_signed(kps)
        latent_512 = source_latent_or_atlas.query(target_yaw) if isinstance(source_latent_or_atlas, FaceAtlas) else source_latent_or_atlas
        if self._last_latent_src_np is None or not np.array_equal(latent_512, self._last_latent_src_np):
            self._last_latent_src_np = latent_512.copy()
            self._last_latent_gpu = torch.from_numpy(latent_512.astype(np.float16).reshape(1, 512).copy()).to("cuda")

        # 3. NV12-only-ROI crop + GPU single-pass align (256x256 canonical TRT canvas)
        canvas_size = 256
        mat_work = _estimate_affine_matrix(kps, canvas_size)
        box = face_box(mat_work, canvas_size, h, w)
        if (box[2] - box[0]) < 8 or (box[3] - box[1]) < 8:
            if out_hw is not None and out_hw != (h, w):
                nv12_gpu = downscale_nv12_gpu(nv12_gpu, h, w, out_hw[0], out_hw[1])
            return nv12_gpu, {"found": False, "detect_mode": detect_mode, "restorer": "none", "face_px": round(face_px, 1), "timings_ms": timings}

        roi_rgb = nv12_to_rgb_roi(nv12_gpu, h, w, box, matrix=matrix)  # (1, 3, bh, bw) [0..255]
        # Shift input coordinates: x_full = x_roi + [box_x, box_y] -> t_roi = M[:, :2] @ box[:2] + t
        mat_roi = mat_work.copy()
        mat_roi[0, 2] = mat_work[0, 0] * box[0] + mat_work[0, 1] * box[1] + mat_work[0, 2]
        mat_roi[1, 2] = mat_work[1, 0] * box[0] + mat_work[1, 1] * box[1] + mat_work[1, 2]
        # Warp to 256x256 RGB [0..1] on GPU
        orig_work_01 = warp_gpu(roi_rgb, mat_roi, (canvas_size, canvas_size), padding="zeros") * (1.0 / 255.0)
        orig_128_fp16 = F.interpolate(orig_work_01, size=(128, 128), mode="bilinear", align_corners=False).half()

        # Launch `dfl_xseg` IMMEDIATELY on dedicated thread — hides 100% of XSeg behind inswapper + gpen256!
        use_xseg = bool(settings.use_xseg_mask and getattr(settings, "xseg_enabled", True))
        fut_xseg = None
        if use_xseg and self._xseg_pool is not None:
            orig_bgr_nhwc = orig_work_01.flip(1).permute(0, 2, 3, 1).contiguous()
            fut_xseg = self._xseg_pool.submit(self._run_xseg_static_gpu, orig_bgr_nhwc)

        # 4. Inswapper (fixed-address StaticGpuSession)
        t0 = time.perf_counter()
        swapped_128 = self._static_inswap.run(target=orig_128_fp16, source=self._last_latent_gpu)
        swapped_work_01 = F.interpolate(swapped_128.float(), size=(canvas_size, canvas_size), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
        timings["swap"] = (time.perf_counter() - t0) * 1000.0

        # 5. Perceptual budget + Closed-eye GPEN guard + GPEN-256 restore
        orig_sharp = compute_sharpness_gpu(orig_work_01)
        restorer_key = self.models.choose_restorer(settings.restorer_mode, face_px, mid_px=settings.adaptive_mid_px, high_px=9999)
        if restorer_key in ("gfpgan512", "gpen512"):
            restorer_key = "gpen256"  # keep GPU-resident fast path strictly on TRT FP16 GPEN-256
        if settings.perceptual_budget and settings.restorer_mode == "adaptive" and restorer_key is not None:
            if perceptual_should_skip_restorer(face_px, orig_sharp):
                restorer_key = None

        closed_eye_score = detect_closed_eyes_score_gpu(orig_work_01)
        t0 = time.perf_counter()
        if restorer_key == "gpen256" and settings.restorer_blend > 0.0:
            ramp = float(np.clip((face_px - 90.0) / 60.0, 0.0, 1.0)) if settings.restorer_mode == "adaptive" else 1.0
            alpha_r = float(np.clip(settings.restorer_blend, 0.0, 1.0)) * ramp
            if closed_eye_score > 0.15:
                alpha_r *= max(0.18, 1.0 - closed_eye_score * 0.82)
            if alpha_r > 0.02:
                gpen_in = (swapped_work_01 * 2.0 - 1.0)
                restored = (self._static_gpen.run(input=gpen_in) + 1.0) * 0.5
                swapped_work_01 = torch.lerp(swapped_work_01, restored.clamp_(0.0, 1.0), alpha_r)
        timings["restore"] = (time.perf_counter() - t0) * 1000.0

        # 6. Collect overlapped XSeg result + GPU hole fill + mask EMA + erode/blur
        t0 = time.perf_counter()
        mask = self._get_border_mask_gpu(
            canvas_size, settings.mask_top, settings.mask_bottom, settings.mask_left, settings.mask_right, settings.mask_blur
        )
        if fut_xseg is not None:
            xseg = fut_xseg.result()
            xseg = close_mask_holes_gpu(xseg, k=11)
            if settings.temporal_stabilize and settings.mask_temporal_ema > 0.0:
                if self._gpu_mask_prev is not None and self._gpu_mask_prev.shape == xseg.shape:
                    b_prev = float(np.clip(settings.mask_temporal_ema, 0.0, 0.85))
                    diff = (xseg - self._gpu_mask_prev).abs()
                    eff = torch.where(diff > 0.28, torch.zeros_like(diff), torch.full_like(diff, b_prev))
                    xseg = xseg * (1.0 - eff) + self._gpu_mask_prev * eff
                self._gpu_mask_prev = xseg.clone()
            mask = mask * xseg
        if settings.diff_threshold > 0.0:
            diff = (swapped_work_01 - orig_work_01).abs().mean(dim=1, keepdim=True)
            dm = (diff / max(0.01, float(settings.diff_threshold))).clamp_(0.0, 1.0)
            mask = mask * refine_mask_gpu(dm, erode_px=0, blur_px=7)
        mouth_strength = float(np.clip(settings.restore_mouth, 0.0, 1.0))
        if getattr(settings, "mouth_mask_preserve", False) and mouth_strength < 0.01:
            mouth_strength = 0.85
        if mouth_strength > 0.0:
            kps_aligned = (mat_work[:, :2] @ kps.T).T + mat_work[:, 2]
            mm = torch.from_numpy(_create_mouth_restore_mask(canvas_size, kps_aligned)).to("cuda")[None, None]
            mask = mask * (1.0 - mm * mouth_strength)
        erode_px = int(getattr(settings, "mask_erode", 0))
        blur_px = int(getattr(settings, "mask_blur_px", 0))
        if erode_px != 0 or blur_px > 0:
            mask = refine_mask_gpu(mask, erode_px=erode_px, blur_px=blur_px)
        timings["xseg"] = (time.perf_counter() - t0) * 1000.0

        # 7. GPU LAB color match
        t0 = time.perf_counter()
        if settings.color_match_lab:
            swapped_work_01 = color_match_lab_gpu(swapped_work_01, orig_work_01, mask, self.lab_smoother, settings.color_match_ema)
        timings["color"] = (time.perf_counter() - t0) * 1000.0

        # 8. GPU photometric motion-guarded deflicker (~0.15 ms!)
        t0 = time.perf_counter()
        if settings.temporal_stabilize and settings.temporal_flow_blend > 0.0:
            swapped_work_01 = self.deflicker_gpu.stabilize(
                swapped_work_01, orig_work_01, mask, strength=settings.temporal_flow_blend
            )
        timings["stabilize"] = (time.perf_counter() - t0) * 1000.0

        # 9. GPU Realism Pass
        self._frame_counter += 1
        t0 = time.perf_counter()
        if settings.realism_pass:
            self._grain_call_count += 1
            if self._grain_call_count == 1 or (self._grain_call_count % 15) == 0:
                patch = orig_work_01[0, 1, 96:160, 96:160]
                blur_p = F.avg_pool2d(patch[None, None], 3, stride=1, padding=1)[0, 0]
                self._grain_sigma_ema = float((patch - blur_p).abs().median().item() * 255.0 * 1.4826)
            swapped_work_01 = realism_pass_gpu(
                swapped_work_01, orig_work_01, mask,
                relight_strength=settings.relight_strength,
                grain_strength=settings.grain_strength,
                match_sharpness=settings.match_sharpness,
                eye_catchlight=True,
                closed_eye_score=closed_eye_score,
                orig_sharp=orig_sharp,
                frame_idx=self._frame_counter,
                grain_bank_np=_GRAIN_CACHE.bank,
                grain_sigma=min(10.0, self._grain_sigma_ema),
            )
        timings["realism"] = (time.perf_counter() - t0) * 1000.0

        # 10. GPU ROI inverse warp & in-place NV12 paste (BT.709 TV clamped!)
        t0 = time.perf_counter()
        yaw_factor = _compute_yaw_factor(kps) if settings.angle_aware_blend else 1.0
        strength = float(np.clip(settings.swap_strength * yaw_factor, 0.0, 1.0))
        mask_2d = mask * strength
        if abs(target_yaw) > 0.35:
            xs = torch.linspace(0.0, 1.0, canvas_size, device="cuda", dtype=torch.float32)
            taper = (xs / 0.28).clamp(0.0, 1.0) if target_yaw > 0 else ((1.0 - xs) / 0.28).clamp(0.0, 1.0)
            mask_2d = mask_2d * taper.view(1, 1, 1, -1)

        inv_roi = cv2.invertAffineTransform(mat_roi)
        bh, bw = box[3] - box[1], box[2] - box[0]
        warped_rgb = warp_gpu(swapped_work_01 * 255.0, inv_roi, (bh, bw), padding="border")
        warped_mask = warp_gpu(mask_2d, inv_roi, (bh, bw), padding="zeros").clamp_(0.0, 1.0)
        paste_rgb_into_nv12_bt709_tv(nv12_gpu, h, warped_rgb, warped_mask, box, matrix=matrix)
        if out_hw is not None and out_hw != (h, w):
            nv12_gpu = downscale_nv12_gpu(nv12_gpu, h, w, out_hw[0], out_hw[1])
        timings["paste"] = (time.perf_counter() - t0) * 1000.0

        if is_gap_filled or abs(target_yaw) > 0.45:
            actor_status = "borderline"
        elif lock_vec is not None and actor_sim >= 0.0 and actor_sim < (lock_thresh + 0.08):
            actor_status = "borderline"
        else:
            actor_status = "locked"

        return nv12_gpu, {
            "found": True,
            "detect_mode": detect_mode,
            "restorer": restorer_key or "none",
            "face_px": round(face_px, 1),
            "yaw_factor": round(yaw_factor, 2),
            "target_yaw": round(target_yaw, 2),
            "actor_status": actor_status,
            "actor_sim": round(actor_sim, 3),
            "backends": self.models.backend_report(),
            "timings_ms": timings,
        }
