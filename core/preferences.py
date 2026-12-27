"""Portable JSON preferences store for FaceSwapPro (Qt-free).

All settings are persisted strictly inside E:\\FaceSwapPro\\config\\preferences.json
(never AppData or the Windows Registry).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from config import BASE_DIR


PREFS_DIR = BASE_DIR / "config"
PREFS_PATH = PREFS_DIR / "preferences.json"
DEFAULT_MEDIA_CACHE_DIR = str(BASE_DIR / "cache" / "media")


@dataclass
class Preferences:
    """User preferences modeled after Premiere Pro (portable JSON)."""

    # Media settings
    hw_decode_enabled: bool = True
    hw_decode_intel_qsv: bool = True      # Prefer Intel Quick Sync to free RTX 3060 VRAM/NVDEC
    hw_decode_nvidia_nvdec: bool = True   # Fallback if QSV unavailable/unsupported
    hw_encode_nvenc: bool = True
    timecode_mode: str = "smpte"          # "smpte" (HH:MM:SS:FF) | "frames"

    # Media Cache settings (NEVER includes cache/trt or models/)
    cache_dir: str = DEFAULT_MEDIA_CACHE_DIR
    cache_policy: str = "max_size_gb"     # "none" | "max_age_days" | "max_size_gb" (alias: "max_size")
    cache_max_age_days: int = 14
    cache_max_size_gb: float = 2.0

    # Timeline settings
    timeline_auto_scroll: str = "page"    # "page" | "smooth" | "off"
    timeline_mouse_wheel_horizontal: bool = True
    timeline_snap_playhead: bool = True
    timeline_return_to_start_on_end: bool = True
    timeline_play_after_preview_render: bool = True

    # AI & Masking defaults
    default_actor_lock_enabled: bool = True
    default_actor_similarity_threshold: float = 0.45
    default_xseg_enabled: bool = True
    default_mask_erode: int = 0
    default_mask_blur: int = 11
    default_mouth_mask_preserve: bool = False
    show_startup_diagnostics: bool = True

    def normalized_policy(self) -> str:
        p = str(self.cache_policy or "none").lower().strip()
        if p in ("max_size", "max_size_gb"):
            return "max_size_gb"
        if p in ("max_age", "max_age_days"):
            return "max_age_days"
        return "none"


def load_preferences(path: Path = PREFS_PATH) -> Preferences:
    """Load preferences from JSON; auto-create with safe defaults if missing."""
    target = Path(path)
    if not target.is_file():
        prefs = Preferences()
        try:
            save_preferences(prefs, target)
        except OSError:
            pass
        return prefs
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return Preferences()
        valid = {k: v for k, v in raw.items() if k in Preferences.__dataclass_fields__}
        prefs = Preferences(**valid)
        # Normalize alias & clamp numeric bounds safely
        if prefs.timecode_mode not in ("smpte", "frames"):
            prefs.timecode_mode = "smpte"
        if prefs.timeline_auto_scroll not in ("page", "smooth", "off"):
            prefs.timeline_auto_scroll = "page"
        prefs.cache_max_age_days = max(1, int(prefs.cache_max_age_days))
        prefs.cache_max_size_gb = max(0.1, float(prefs.cache_max_size_gb))
        prefs.default_actor_similarity_threshold = max(0.20, min(0.85, float(prefs.default_actor_similarity_threshold)))
        prefs.default_mask_erode = max(-20, min(20, int(prefs.default_mask_erode)))
        prefs.default_mask_blur = max(0, min(40, int(prefs.default_mask_blur)))
        if not prefs.cache_dir:
            prefs.cache_dir = DEFAULT_MEDIA_CACHE_DIR
        return prefs
    except Exception:
        return Preferences()


def save_preferences(prefs: Preferences, path: Path = PREFS_PATH) -> Path:
    """Persist preferences cleanly as portable UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(prefs)
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


def reset_preferences(path: Path = PREFS_PATH) -> Preferences:
    """Reset preferences to defaults and save immediately."""
    prefs = Preferences()
    save_preferences(prefs, path)
    return prefs
