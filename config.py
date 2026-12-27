"""Configuration dataclasses and built-in presets for FaceSwapPro.

Everything the app remembers or passes between the UI and the worker process
lives here as simple, readable dataclasses — no untyped magic dicts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CACHE_DIR = BASE_DIR / "cache"
EMBEDDINGS_CACHE_DIR = CACHE_DIR / "embeddings"
TRT_CACHE_DIR = CACHE_DIR / "trt"
CHUNKS_CACHE_DIR = CACHE_DIR / "chunks"
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
CONFIG_PATH = BASE_DIR / "config.json"


@dataclass
class SwapSettings:
    """Controls the face-swapping algorithm and quality/speed trade-offs."""

    # Detection & Tracking
    detect_score: float = 0.50            # 0.1 - 0.9
    detect_interval: int = 5              # Run full-frame detect every N frames (1 = every frame)
    roi_tracking: bool = True             # Track face in a padded crop on intermediate frames
    scene_cut_threshold: float = 35.0     # Mean pixel diff triggering immediate re-detect

    # Temporal Smoothing (reduces flicker / jitter almost for free)
    smooth_landmarks: bool = True         # One-Euro filter on 5-point landmarks
    smooth_min_cutoff: float = 0.85       # Lower = smoother when still (was 1.2)
    smooth_beta: float = 0.05             # Higher = faster response to quick head turns
    color_match_lab: bool = True          # Reinhard LAB mean/std match to target skin lighting
    color_match_ema: float = 0.18         # Smoothing factor for LAB stats (0..1; lower = steadier)
    temporal_stabilize: bool = True       # Master toggle for zero-VRAM anti-jitter tools
    mask_temporal_ema: float = 0.35       # XSeg mask EMA blend with prev frame (0.0..0.85)
    temporal_flow_blend: float = 0.22     # DIS Optical Flow deflicker strength (0.0..0.55)

    # Restoration (Adaptive stays on fast TRT FP16 GPEN-256 — never traps on CUDA FP32 GFPGAN-512!)
    restorer_mode: str = "adaptive"       # "adaptive" | "gpen256" | "gfpgan512" | "gpen512" | "none"
    restorer_blend: float = 0.45          # 0.45 = natural pores & avoids GPEN jaw scar / open-eye prior
    adaptive_mid_px: int = 90             # Smooth ramp starts at 90px face width -> full blend at 150px
    adaptive_high_px: int = 9999          # Keep adaptive strictly on fast TRT FP16 GPEN-256
    perceptual_budget: bool = True        # Auto-skip heavy restorer on blurry / fast-moving small faces

    # Realism Pass (zero extra AI models, ~1 ms on GPU!)
    realism_pass: bool = True             # Enable matched grain + relight + motion-blur match
    relight_strength: float = 0.35        # Low-freq local lighting / specular glint transfer (0..1)
    grain_strength: float = 0.45          # Real camera grain re-injection (0..1.5)
    match_sharpness: bool = True          # Match swapped face softness to target motion blur

    # Masking & Blending (visually tuned on 4K talking/dancing footage: zero bangs smudge, zero jaw scar)
    mask_top: float = 0.26                # Top border margin (0.0 .. 0.40; hides source bangs bleed)
    mask_bottom: float = 0.13             # Bottom border margin (0.0 .. 0.40; blends natural chin/beard)
    mask_left: float = 0.08               # Left border margin (0.0 .. 0.40)
    mask_right: float = 0.08              # Right border margin (0.0 .. 0.40)
    mask_blur: float = 0.14               # Border Gaussian feather ratio (0.02 .. 0.35)
    mask_erode: int = 4                   # Mask erosion/dilation px (-20..+20; trims jaw/ear seam)
    mask_blur_px: int = 15                # Refined mask Gaussian blur px (0..40; seamless edge feather)
    diff_threshold: float = 0.0           # VisoMaster differencing (0.0=off, 0.01..0.35)
    restore_mouth: float = 0.0            # Blend original inner-mouth/teeth back (0.0..1.0)
    mouth_mask_preserve: bool = False     # Quick toggle preserving target inner mouth/teeth
    mask_debug_overlay: bool = False      # Preview-only semi-transparent mask tint overlay
    use_xseg_mask: bool = True            # DeepFaceLab XSeg keeps hair/glasses/hands clean
    xseg_enabled: bool = True             # Alias kept in sync with use_xseg_mask
    xseg_blur: int = 11                   # Gaussian blur kernel (odd) for soft edges
    angle_aware_blend: bool = True        # Gently softens swap on extreme side profiles
    swap_strength: float = 1.0            # Overall alpha (0..1)
    actor_lock_enabled: bool = True       # Lock swaps to target actor when embedding is set
    actor_similarity_threshold: float = 0.45  # Cosine similarity threshold (0.20..0.85)
    similarity_threshold: float = 0.0     # Legacy threshold (0 = swap largest/tracked face)
    target_lock_embedding: list[float] | None = None  # Optional 512-d normalized ArcFace target lock

    # Runtime / VRAM Management
    execution_provider: str = "auto"      # "auto" | "tensorrt" | "cuda" | "cpu"
    use_trt: bool = True                  # Prefer TensorRT FP16 engines (auto-falls back to CUDA EP)
    vram_budget_mb: int = 4500            # LRU manager unloads idle optional models above this


@dataclass
class ExportSettings:
    """Video encoding settings for the Premiere-style export queue."""

    encoder: str = "nvenc_h264"           # "nvenc_h264" | "nvenc_hevc" | "x264_cpu" | "opencv_mp4v"
    nvenc_preset: str = "p3"              # "p1" (fastest) | "p3" (fast) | "p5" (balanced) | "p7" (best)
    quality: int = 20                     # CQ / CRF (0=lossless, 18=high, 24=balanced, 30=small)
    output_scale: float = 1.0             # 1.0 = original, 0.75 = 75%, 0.5 = half (faster draft export!)
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    keep_audio: bool = True
    chunked_resume: bool = True           # Split long exports into resumable 300-frame chunks
    chunk_frames: int = 300
    batch_export: bool = False            # Experimental B=4 TRT micro-batching (B=1 CUDA Graph is faster on 6 GB RTX 3060)
    start_frame: int = 0
    end_frame: int = -1                   # -1 = last frame of video


@dataclass
class AppConfig:
    """Persisted app configuration saved to E:\\FaceSwapPro\\config.json."""

    last_source_face: str = ""
    last_source_faces: list[str] = field(default_factory=list)
    last_target_video: str = ""
    last_preset: str = "Natural & Fast (Recommended)"
    swap: SwapSettings = field(default_factory=SwapSettings)
    export: ExportSettings = field(default_factory=ExportSettings)


PRESETS: dict[str, dict] = {
    "Natural & Fast (Recommended)": {
        "detect_interval": 5,
        "roi_tracking": True,
        "smooth_landmarks": True,
        "color_match_lab": True,
        "color_match_ema": 0.18,
        "restorer_mode": "adaptive",
        "restorer_blend": 0.45,
        "perceptual_budget": True,
        "realism_pass": True,
        "relight_strength": 0.35,
        "grain_strength": 0.45,
        "match_sharpness": True,
        "mask_top": 0.26,
        "mask_bottom": 0.13,
        "mask_erode": 4,
        "mask_blur_px": 15,
        "use_xseg_mask": True,
        "angle_aware_blend": True,
        "swap_strength": 1.0,
    },
    "Ultra Fast Preview": {
        "detect_interval": 8,
        "roi_tracking": True,
        "smooth_landmarks": True,
        "color_match_lab": True,
        "color_match_ema": 0.3,
        "restorer_mode": "gpen256",
        "restorer_blend": 0.5,
        "perceptual_budget": True,
        "realism_pass": False,
        "use_xseg_mask": False,
        "angle_aware_blend": True,
        "swap_strength": 1.0,
    },
    "High Detail Close-up": {
        "detect_interval": 3,
        "roi_tracking": True,
        "smooth_landmarks": True,
        "color_match_lab": True,
        "color_match_ema": 0.2,
        "restorer_mode": "gfpgan512",
        "restorer_blend": 0.68,
        "perceptual_budget": False,
        "realism_pass": True,
        "relight_strength": 0.30,
        "grain_strength": 0.40,
        "match_sharpness": True,
        "use_xseg_mask": True,
        "angle_aware_blend": True,
        "swap_strength": 1.0,
    },
    "Lightweight (Low VRAM)": {
        "detect_interval": 6,
        "roi_tracking": True,
        "smooth_landmarks": True,
        "color_match_lab": True,
        "color_match_ema": 0.25,
        "restorer_mode": "none",
        "restorer_blend": 0.0,
        "perceptual_budget": True,
        "realism_pass": True,
        "relight_strength": 0.20,
        "grain_strength": 0.25,
        "match_sharpness": False,
        "use_xseg_mask": False,
        "angle_aware_blend": True,
        "swap_strength": 1.0,
    },
}


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    if not path.is_file():
        return AppConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        swap_raw = raw.get("swap", {})
        exp_raw = raw.get("export", {})
        swap = SwapSettings(**{k: v for k, v in swap_raw.items() if k in SwapSettings.__dataclass_fields__})
        exp = ExportSettings(**{k: v for k, v in exp_raw.items() if k in ExportSettings.__dataclass_fields__})
        last_face = raw.get("last_source_face", "")
        last_faces = raw.get("last_source_faces") or ([last_face] if last_face else [])
        return AppConfig(
            last_source_face=last_face,
            last_source_faces=list(last_faces),
            last_target_video=raw.get("last_target_video", ""),
            last_preset=raw.get("last_preset", "Natural & Fast (Recommended)"),
            swap=swap,
            export=exp,
        )
    except Exception:
        return AppConfig()


def save_config(cfg: AppConfig, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
