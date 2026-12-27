"""NV12-native CUDA image ops for FaceSwapPro Phase 2 (Qt-free).

Combines the best verified pieces from all 3 specialist reviews:
  - Model B: NV12-only-ROI conversion (pixels outside face mask NEVER convert!)
  - Model C: strict BT.709 TV clamps (Y: 16..235, UV: 16..240), GPU rotate & downscale
  - Model A: strided NV12 -> 640x640 detector gather (zero 4K RGB allocation)
  - Visual fixes: fast morphological hole-close on XSeg mask + GPU blink/eye-closure guard
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_KR, _KB = 0.2126, 0.0722
_KG = 1.0 - _KR - _KB

_GAUSS_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_RING_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}
_GRAIN_GPU_CACHE: dict[str, torch.Tensor] = {}
_EYE_MASK_GPU_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}
_LAB_MAT_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _matrix_coeffs(matrix: str = "bt709") -> tuple[float, float, float]:
    m = (matrix or "bt709").lower()
    if "601" in m or "170" in m or "470" in m:
        kr, kb = 0.299, 0.114
    elif "2020" in m:
        kr, kb = 0.2627, 0.0593
    else:
        kr, kb = _KR, _KB
    return kr, 1.0 - kr - kb, kb


@torch.inference_mode()
def rotate_nv12_gpu(nv12: torch.Tensor, h: int, w: int, rot_deg: int) -> tuple[torch.Tensor, int, int]:
    """Rotate contiguous NV12 `(h*3//2, w)` uint8 clockwise by 0/90/180/270 deg on GPU."""
    deg = int(rot_deg) % 360
    k = {90: 3, 180: 2, 270: 1}.get(deg, 0)
    if k == 0:
        return nv12, h, w
    y = nv12[:h, :w]
    uv = nv12[h : h + h // 2, :w].view(h // 2, w // 2, 2)
    y_rot = torch.rot90(y, k=k, dims=(0, 1)).contiguous()
    uv_rot = torch.rot90(uv, k=k, dims=(0, 1)).contiguous()
    nh, nw = int(y_rot.shape[0]), int(y_rot.shape[1])
    return torch.cat((y_rot, uv_rot.view(nh // 2, nw)), dim=0).contiguous(), nh, nw


@torch.inference_mode()
def downscale_nv12_gpu(nv12: torch.Tensor, h: int, w: int, out_h: int, out_w: int) -> torch.Tensor:
    """Downscale NV12 `(h*3//2, w)` uint8 directly in NV12 space (area filter, BT.709 TV clamped)."""
    oh = (int(out_h) // 2) * 2
    ow = (int(out_w) // 2) * 2
    if oh == h and ow == w:
        return nv12
    y = nv12[:h, :w].float()[None, None]
    y_s = F.interpolate(y, size=(oh, ow), mode="area")[0, 0].round_().clamp_(16.0, 235.0).to(torch.uint8)
    uv = nv12[h : h + h // 2, :w].view(h // 2, w // 2, 2).permute(2, 0, 1)[None].float()
    uv_s = F.interpolate(uv, size=(oh // 2, ow // 2), mode="area")[0].permute(1, 2, 0)
    uv_s = uv_s.round_().clamp_(16.0, 240.0).to(torch.uint8).contiguous().view(oh // 2, ow)
    return torch.cat((y_s, uv_s), dim=0).contiguous()


@torch.inference_mode()
def nv12_to_rgb_roi(
    nv12: torch.Tensor,
    h: int,
    w: int,
    box: tuple[int, int, int, int],
    *,
    matrix: str = "bt709",
) -> torch.Tensor:
    """Convert even-aligned NV12 ROI `(h*3//2, w)` uint8 -> RGB `(1, 3, bh, bw)` float32 in [0, 255]."""
    del w
    x1, y1, x2, y2 = box
    kr, kg, kb = _matrix_coeffs(matrix)
    y = (nv12[y1:y2, x1:x2].float() - 16.0) * (255.0 / 219.0)
    uv = nv12[h + y1 // 2 : h + y2 // 2, x1:x2].reshape((y2 - y1) // 2, (x2 - x1) // 2, 2)
    uv = (uv.permute(2, 0, 1)[None].float() - 128.0) * (255.0 / 224.0)
    u, v = F.interpolate(uv, size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False)[0]
    r = y + 2.0 * (1.0 - kr) * v
    b = y + 2.0 * (1.0 - kb) * u
    g = (y - kr * r - kb * b) / kg
    return torch.stack((r, g, b))[None].clamp_(0.0, 255.0)


@torch.inference_mode()
def nv12_to_det640_rgb(
    nv12: torch.Tensor,
    h: int,
    w: int,
    *,
    input_size: int = 640,
    matrix: str = "bt709",
    out_canvas: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Build normalized `(1, 3, 640, 640)` RGB RetinaFace canvas straight from NV12 (no 4K RGB!)."""
    im_ratio = float(h) / max(1.0, float(w))
    if im_ratio > 1.0:
        new_h = input_size
        new_w = max(2, (int(new_h / im_ratio) // 2) * 2)
    else:
        new_w = input_size
        new_h = max(2, (int(new_w * im_ratio) // 2) * 2)
    det_scale = float(new_h) / max(1.0, float(h))

    # Resize Y and UV directly in NV12 space first (tiny fraction of 4K RGB cost)
    y_full = nv12[:h, :w].float()[None, None]
    y_s = F.interpolate(y_full, size=(new_h, new_w), mode="area")[0, 0]
    uv_full = nv12[h : h + h // 2, :w].view(h // 2, w // 2, 2).permute(2, 0, 1)[None].float()
    uv_s = F.interpolate(uv_full, size=(new_h, new_w), mode="bilinear", align_corners=False)[0]

    kr, kg, kb = _matrix_coeffs(matrix)
    y = (y_s - 16.0) * (255.0 / 219.0)
    u = (uv_s[0] - 128.0) * (255.0 / 224.0)
    v = (uv_s[1] - 128.0) * (255.0 / 224.0)
    r = (y + 2.0 * (1.0 - kr) * v).clamp_(0.0, 255.0)
    b = (y + 2.0 * (1.0 - kb) * u).clamp_(0.0, 255.0)
    g = ((y - kr * r - kb * b) / kg).clamp_(0.0, 255.0)

    canvas = out_canvas if out_canvas is not None else torch.empty(
        (1, 3, input_size, input_size), dtype=torch.float32, device=nv12.device
    )
    canvas.zero_()
    canvas[0, 0, :new_h, :new_w] = (r - 127.5) * (1.0 / 128.0)
    canvas[0, 1, :new_h, :new_w] = (g - 127.5) * (1.0 / 128.0)
    canvas[0, 2, :new_h, :new_w] = (b - 127.5) * (1.0 / 128.0)
    return canvas, det_scale


@torch.inference_mode()
def paste_rgb_into_nv12_bt709_tv(
    nv12: torch.Tensor,
    h: int,
    rgb: torch.Tensor,
    mask: torch.Tensor,
    box: tuple[int, int, int, int],
    *,
    matrix: str = "bt709",
) -> None:
    """Blend RGB `(1, 3, bh, bw)` [0..255] into NV12 in-place with strict BT.709 TV clamps."""
    x1, y1, x2, y2 = box
    kr, kg, kb = _matrix_coeffs(matrix)
    r, g, b = rgb[0]
    luma = kr * r + kg * g + kb * b
    y_new = luma * (219.0 / 255.0) + 16.0
    u_new = (b - luma) / (2.0 * (1.0 - kb)) * (224.0 / 255.0) + 128.0
    v_new = (r - luma) / (2.0 * (1.0 - kr)) * (224.0 / 255.0) + 128.0

    y_roi = nv12[y1:y2, x1:x2]
    y_roi.copy_(torch.lerp(y_roi.float(), y_new, mask[0, 0]).round_().clamp_(16.0, 235.0))

    uv_new = F.avg_pool2d(torch.stack((u_new, v_new))[None], 2)[0].permute(1, 2, 0)
    m_half = F.avg_pool2d(mask, 2)[0, 0][..., None]
    # Even-aligned slice guarantees reshape() returns a writable view into `nv12`
    uv_roi = nv12[h + y1 // 2 : h + y2 // 2, x1:x2].reshape(uv_new.shape)
    uv_roi.copy_(torch.lerp(uv_roi.float(), uv_new, m_half).round_().clamp_(16.0, 240.0))


def face_box(mat: np.ndarray, size: int, h: int, w: int) -> tuple[int, int, int, int]:
    """Even-aligned frame ROI covered by an aligned `size x size` crop."""
    inv = cv2.invertAffineTransform(mat)
    pts = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32) @ inv[:, :2].T + inv[:, 2]
    x1, y1 = np.maximum(np.floor(pts.min(0)).astype(int) - 2, 0) // 2 * 2
    x2, y2 = (np.minimum(np.ceil(pts.max(0)).astype(int) + 2, (w, h)) + 1) // 2 * 2
    return int(x1), int(y1), int(min(x2, w)), int(min(y2, h))


def warp_gpu(
    src: torch.Tensor,
    mat: np.ndarray,
    out_hw: tuple[int, int],
    *,
    padding: str = "zeros",
) -> torch.Tensor:
    """`cv2.warpAffine(src, mat, (W, H), INTER_LINEAR)` equivalent on CUDA tensors."""
    sh, sw = src.shape[-2:]
    oh, ow = out_hw
    inv = np.vstack([cv2.invertAffineTransform(mat.astype(np.float64)), [0.0, 0.0, 1.0]])
    dst_from_norm = np.array([[ow / 2.0, 0.0, (ow - 1) / 2.0], [0.0, oh / 2.0, (oh - 1) / 2.0], [0.0, 0.0, 1.0]])
    norm_from_src = np.array([[2.0 / sw, 0.0, 1.0 / sw - 1.0], [0.0, 2.0 / sh, 1.0 / sh - 1.0], [0.0, 0.0, 1.0]])
    theta = torch.as_tensor((norm_from_src @ inv @ dst_from_norm)[:2], dtype=torch.float32, device=src.device)
    grid = F.affine_grid(theta[None], (src.shape[0], src.shape[1], oh, ow), align_corners=False)
    return F.grid_sample(src, grid, mode="bilinear", padding_mode=padding, align_corners=False)


def _get_gaussian_1d(k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (k, str(device))
    cached = _GAUSS_CACHE.get(key)
    if cached is not None:
        return cached
    sigma = 0.3 * ((k - 1) * 0.5 - 1.0) + 0.8
    xs = torch.arange(k, dtype=torch.float32, device=device) - (k - 1) * 0.5
    g = torch.exp(-(xs * xs) / (2.0 * sigma * sigma))
    g = g / g.sum()
    kh = g.view(1, 1, 1, k)
    kv = g.view(1, 1, k, 1)
    _GAUSS_CACHE[key] = (kh, kv)
    return kh, kv


@torch.inference_mode()
def gaussian_blur_mask_gpu(mask: torch.Tensor, blur_px: int) -> torch.Tensor:
    b = int(max(0, min(40, blur_px)))
    if b < 1:
        return mask
    k = b if (b % 2 == 1) else (b + 1)
    kh, kv = _get_gaussian_1d(k, mask.device)
    pad = k // 2
    out = F.conv2d(F.pad(mask, (pad, pad, 0, 0), mode="replicate"), kh)
    out = F.conv2d(F.pad(out, (0, 0, pad, pad), mode="replicate"), kv)
    return out


@torch.inference_mode()
def close_mask_holes_gpu(mask: torch.Tensor, k: int = 11) -> torch.Tensor:
    """Fast morphological close (dilate -> erode) filling interior XSeg holes (e.g. nose bridge)."""
    kk = int(k) | 1
    pad = kk // 2
    dil = F.max_pool2d(mask, kernel_size=kk, stride=1, padding=pad)
    closed = -F.max_pool2d(-dil, kernel_size=kk, stride=1, padding=pad)
    return torch.maximum(mask, closed * 0.98)


@torch.inference_mode()
def refine_mask_gpu(mask: torch.Tensor, erode_px: int = 0, blur_px: int = 0) -> torch.Tensor:
    """GPU equivalent of `_refine_mask_edges` (erode/dilate + separable Gaussian + zero border)."""
    out = mask
    e = int(max(-20, min(20, erode_px)))
    if e != 0:
        kk = abs(e) * 2 + 1
        pad = abs(e)
        if e > 0:
            out = -F.max_pool2d(-out, kernel_size=kk, stride=1, padding=pad)
        else:
            out = F.max_pool2d(out, kernel_size=kk, stride=1, padding=pad)
    out = gaussian_blur_mask_gpu(out, blur_px)
    h, w = int(out.shape[-2]), int(out.shape[-1])
    key = (h, w, str(out.device))
    ring_mask = _RING_CACHE.get(key)
    if ring_mask is None:
        ring = max(3, int(round(min(h, w) * 0.015)))
        rm = torch.ones((1, 1, h, w), dtype=torch.float32, device=out.device)
        rm[:, :, :ring, :] = 0.0
        rm[:, :, -ring:, :] = 0.0
        rm[:, :, :, :ring] = 0.0
        rm[:, :, :, -ring:] = 0.0
        _RING_CACHE[key] = rm
        ring_mask = rm
    return (out * ring_mask).clamp_(0.0, 1.0)


@torch.inference_mode()
def detect_closed_eyes_score_gpu(orig_rgb_01: torch.Tensor) -> float:
    """Estimate eye closure in [0.0 (open), 1.0 (tightly closed)] on aligned crop `(1, 3, H, W)`.

    Prevents `GPEN-BFR-256` from hallucinating wide-open pupils over blinking/closed eyelids.
    """
    _, _, h, w = orig_rgb_01.shape
    luma = 0.299 * orig_rgb_01[0, 0] + 0.587 * orig_rgb_01[0, 1] + 0.114 * orig_rgb_01[0, 2]
    # Standard ArcFace/FFHQ aligned eye centers (approx)
    y1, y2 = int(h * 0.35), int(h * 0.45)
    lx1, lx2 = int(w * 0.26), int(w * 0.42)
    rx1, rx2 = int(w * 0.58), int(w * 0.74)
    left_eye = luma[y1:y2, lx1:lx2]
    right_eye = luma[y1:y2, rx1:rx2]
    # Open eyes show bright sclera + dark iris -> high internal std & dark-pixel contrast
    p_l = float(torch.quantile(left_eye.reshape(-1), 0.90) - torch.quantile(left_eye.reshape(-1), 0.10))
    p_r = float(torch.quantile(right_eye.reshape(-1), 0.90) - torch.quantile(right_eye.reshape(-1), 0.10))
    contrast = 0.5 * (p_l + p_r)
    # Closed eyes typically have dynamic range < ~0.22 inside eye patch
    return float(max(0.0, min(1.0, (0.28 - contrast) / 0.14)))


@torch.inference_mode()
def compute_sharpness_gpu(rgb_01: torch.Tensor) -> float:
    """Fast Laplacian variance sharpness metric on a 64x64 pooled CUDA crop."""
    small = F.adaptive_avg_pool2d(rgb_01, (64, 64))
    gray = 0.299 * small[:, 0:1] + 0.587 * small[:, 1:2] + 0.114 * small[:, 2:3]
    lap = (
        -4.0 * gray[:, :, 1:-1, 1:-1]
        + gray[:, :, :-2, 1:-1]
        + gray[:, :, 2:, 1:-1]
        + gray[:, :, 1:-1, :-2]
        + gray[:, :, 1:-1, 2:]
    )
    return float(lap.var().item() * (255.0 * 255.0))


def _rgb_to_lab_gpu(rgb_01: torch.Tensor) -> torch.Tensor:
    key = str(rgb_01.device)
    mats = _LAB_MAT_CACHE.get(key)
    if mats is None:
        m = torch.tensor(
            [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]],
            dtype=torch.float32,
            device=rgb_01.device,
        )
        m_inv = torch.linalg.inv(m)
        _LAB_MAT_CACHE[key] = (m, m_inv)
        mats = (m, m_inv)
    m = mats[0]
    x = rgb_01[0].permute(1, 2, 0).clamp(0.0, 1.0)
    lin = torch.where(x > 0.04045, ((x + 0.055) / 1.055).clamp_min(1e-6) ** 2.4, x / 12.92)
    xyz = lin @ m.T
    xyz = xyz / torch.tensor([0.95047, 1.0, 1.08883], device=rgb_01.device)
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-8) ** (1.0 / 3.0), 7.787 * xyz + (16.0 / 116.0))
    l_ch = 116.0 * f[..., 1] - 16.0
    a_ch = 500.0 * (f[..., 0] - f[..., 1])
    b_ch = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack((l_ch, a_ch, b_ch), dim=-1)


def _lab_to_rgb_gpu(lab: torch.Tensor) -> torch.Tensor:
    m_inv = _LAB_MAT_CACHE[str(lab.device)][1]
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = lab[..., 1] / 500.0 + fy
    fz = fy - lab[..., 2] / 200.0
    f = torch.stack((fx, fy, fz), dim=-1)
    xyz = torch.where(f > 0.206893, f ** 3, (f - 16.0 / 116.0) / 7.787)
    xyz = xyz * torch.tensor([0.95047, 1.0, 1.08883], device=lab.device)
    lin = (xyz @ m_inv.T).clamp(0.0, 1.0)
    srgb = torch.where(lin > 0.0031308, 1.055 * (lin.clamp_min(1e-8) ** (1.0 / 2.4)) - 0.055, 12.92 * lin)
    return srgb.clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0)


@torch.inference_mode()
def color_match_lab_gpu(
    src_rgb_01: torch.Tensor,
    ref_rgb_01: torch.Tensor,
    mask_1ch: torch.Tensor,
    lab_smoother,
    ema_alpha: float,
) -> torch.Tensor:
    """Masked, gamut-clamped Reinhard LAB color transfer running 100% on CUDA (zero CPU sync)."""
    s_small = F.adaptive_avg_pool2d(src_rgb_01, (64, 64))
    r_small = F.adaptive_avg_pool2d(ref_rgb_01, (64, 64))
    m_small = F.adaptive_avg_pool2d(mask_1ch, (64, 64))
    bin_m = (m_small > 0.45).float()
    bin_m = -F.max_pool2d(-bin_m, kernel_size=3, stride=1, padding=1)
    weights = bin_m[0, 0]  # (64, 64) 0/1
    w_sum = weights.sum().clamp_min(1.0)
    # Use soft guarded weighted mean/std on GPU (no .item() / .cpu() sync!)
    w3 = weights.unsqueeze(-1)
    s_lab_s = _rgb_to_lab_gpu(s_small)
    r_lab_s = _rgb_to_lab_gpu(r_small)

    src_mean = (s_lab_s * w3).sum(dim=(0, 1)) / w_sum
    src_var = (((s_lab_s - src_mean) ** 2) * w3).sum(dim=(0, 1)) / w_sum
    src_std = src_var.sqrt().clamp_min(1e-3)

    ref_mean = (r_lab_s * w3).sum(dim=(0, 1)) / w_sum
    ref_var = (((r_lab_s - ref_mean) ** 2) * w3).sum(dim=(0, 1)) / w_sum
    ref_std = ref_var.sqrt().clamp_min(1e-3)

    # Keep EMA state directly on CUDA tensor on `lab_smoother`
    alpha = float(np.clip(ema_alpha, 0.02, 1.0))
    gpu_state = getattr(lab_smoother, "_gpu_state", None)
    if gpu_state is None:
        sm_mean, sm_std = ref_mean.clone(), ref_std.clone()
    else:
        sm_mean = alpha * ref_mean + (1.0 - alpha) * gpu_state[0]
        sm_std = alpha * ref_std + (1.0 - alpha) * gpu_state[1]
    lab_smoother._gpu_state = (sm_mean, sm_std)

    scale = sm_std / src_std
    scale = torch.stack((
        scale[0].clamp(0.75, 1.25),
        scale[1].clamp(0.62, 1.38),
        scale[2].clamp(0.62, 1.38),
    ))
    target_mean = torch.stack((
        src_mean[0] * 0.20 + sm_mean[0] * 0.80,
        sm_mean[1],
        sm_mean[2],
    ))
    src_lab = _rgb_to_lab_gpu(src_rgb_01)
    out_lab = (src_lab - src_mean) * scale + target_mean
    matched = _lab_to_rgb_gpu(out_lab)
    # Branchless guard: skip transfer if fewer than 24 valid mask pixels
    return torch.where(weights.sum() >= 24.0, matched, src_rgb_01)


@torch.inference_mode()
def realism_pass_gpu(
    swapped_rgb_01: torch.Tensor,
    orig_rgb_01: torch.Tensor,
    mask_1ch: torch.Tensor,
    *,
    relight_strength: float = 0.25,
    grain_strength: float = 0.35,
    match_sharpness: bool = True,
    eye_catchlight: bool = True,
    closed_eye_score: float = 0.0,
    orig_sharp: float | None = None,
    frame_idx: int = 0,
    grain_bank_np: np.ndarray | None = None,
    grain_sigma: float = 0.0,
) -> torch.Tensor:
    """Fast CUDA realism pass: blur match, 32x32 low-freq relight, blink-safe catchlight, tiled grain."""
    out = swapped_rgb_01
    _, _, h, w = out.shape

    if match_sharpness:
        o_sh = compute_sharpness_gpu(orig_rgb_01) if orig_sharp is None else float(orig_sharp)
        s_sh = compute_sharpness_gpu(out)
        if s_sh > o_sh * 1.8 and o_sh < 200.0:
            ratio = min(5.5, max(1.8, s_sh / max(o_sh, 15.0)))
            k = max(3, int(round(min(1.8, max(0.35, (ratio - 1.4) * 0.38)) * 3.0)) | 1)
            kh, kv = _get_gaussian_1d(k, out.device)
            pad = k // 2
            ch_list = []
            for c in range(3):
                ch = F.conv2d(F.pad(out[:, c : c + 1], (pad, pad, 0, 0), mode="replicate"), kh)
                ch = F.conv2d(F.pad(ch, (0, 0, pad, pad), mode="replicate"), kv)
                ch_list.append(ch)
            out = torch.cat(ch_list, dim=1)

    if relight_strength > 0.01:
        t_low = F.adaptive_avg_pool2d(orig_rgb_01, (32, 32)).mean(dim=1, keepdim=True)
        s_low = F.adaptive_avg_pool2d(swapped_rgb_01, (32, 32)).mean(dim=1, keepdim=True)
        t_luma = gaussian_blur_mask_gpu(t_low, 5)
        s_luma = gaussian_blur_mask_gpu(s_low, 5)
        ratio = ((t_luma + 12.0 / 255.0) / (s_luma + 12.0 / 255.0)).clamp(0.72, 1.32)
        ratio_full = F.interpolate(ratio, size=(h, w), mode="bilinear", align_corners=False)
        gain = 1.0 + float(np.clip(relight_strength, 0.0, 1.0)) * (ratio_full - 1.0) * mask_1ch
        out = out * gain

    # Suppress specular eye catchlight on closed/blinking eyes!
    catch_scale = max(0.0, 1.0 - closed_eye_score * 1.4)
    if eye_catchlight and catch_scale > 0.05:
        ekey = (h, w, str(out.device))
        em = _EYE_MASK_GPU_CACHE.get(ekey)
        if em is None:
            m_np = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(m_np, (int(w * 0.34), int(h * 0.40)), (int(w * 0.13), int(h * 0.08)), 0, 0, 360, 1.0, -1)
            cv2.ellipse(m_np, (int(w * 0.66), int(h * 0.40)), (int(w * 0.13), int(h * 0.08)), 0, 0, 360, 1.0, -1)
            m_np = cv2.GaussianBlur(m_np, (9, 9), 0)
            em = torch.from_numpy(m_np).to(out.device)[None, None]
            _EYE_MASK_GPU_CACHE[ekey] = em
        t_luma = 0.299 * orig_rgb_01[:, 0:1] + 0.587 * orig_rgb_01[:, 1:2] + 0.114 * orig_rgb_01[:, 2:3]
        catch = ((t_luma - (224.0 / 255.0)) / (31.0 / 255.0)).clamp(0.0, 1.0) * em * (0.85 * catch_scale)
        norm_out = out.clamp(0.0, 1.0)
        out = 1.0 - (1.0 - norm_out) * (1.0 - catch)

    if grain_strength > 0.01 and grain_bank_np is not None and grain_sigma > 0.30:
        gkey = str(out.device)
        bank = _GRAIN_GPU_CACHE.get(gkey)
        if bank is None:
            bank = torch.from_numpy(grain_bank_np.transpose(0, 3, 1, 2).copy()).to(out.device, dtype=torch.float32)
            _GRAIN_GPU_CACHE[gkey] = bank
        tile = bank[frame_idx & (bank.shape[0] - 1)][None]
        sy = (frame_idx * 13) % tile.shape[-2]
        sx = (frame_idx * 29) % tile.shape[-1]
        tile = torch.roll(tile, shifts=(sy, sx), dims=(-2, -1))
        if tile.shape[-2] != h or tile.shape[-1] != w:
            tile = F.interpolate(tile, size=(h, w), mode="bilinear", align_corners=False)
        out = out + tile * ((grain_sigma * float(np.clip(grain_strength, 0.0, 1.5))) / 255.0) * mask_1ch

    return out.clamp(0.0, 1.0)
