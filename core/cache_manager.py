"""Portable media cache janitor for FaceSwapPro (Qt-free).

Strictly manages ONLY temp media cache files (export chunks, thumbnails,
preview cache) inside `prefs.cache_dir`. NEVER deletes TensorRT engine caches
(`cache/trt`, `trt_cache`) or `models/`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from config import BASE_DIR, MODELS_DIR, TRT_CACHE_DIR
from core.preferences import Preferences
from core.session_logger import log_info, log_warning


_FORBIDDEN_NAMES = {"trt_cache", "trt", "models", "core", "ui", "config", ".git"}


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def is_safe_media_cache_dir(cache_dir: str | Path) -> bool:
    """Return True only if `cache_dir` is safe to clean without risking TRT/models/source."""
    try:
        target = Path(cache_dir).resolve()
    except Exception:
        return False

    # Refuse drive roots or filesystem roots
    if target == target.parent:
        return False

    # Never allow cleaning BASE_DIR itself or any parent containing BASE_DIR
    base = BASE_DIR.resolve()
    if target == base or _is_subpath(base, target):
        return False

    # Never touch TensorRT cache or models directories (or their ancestors)
    for protected in (TRT_CACHE_DIR.resolve(), MODELS_DIR.resolve()):
        if target == protected or _is_subpath(target, protected) or _is_subpath(protected, target):
            return False

    # Guard against sibling/custom trt_cache or models folder name directly targeted
    if target.name.lower() in _FORBIDDEN_NAMES:
        return False

    return True


def format_bytes(num_bytes: int) -> str:
    n = max(0, int(num_bytes))
    if n < 1024:
        return f"{n} B"
    if n < 1024 ** 2:
        return f"{n / 1024:.1f} KB"
    if n < 1024 ** 3:
        return f"{n / (1024 ** 2):.1f} MB"
    return f"{n / (1024 ** 3):.2f} GB"


def _iter_cache_files(root: Path) -> list[tuple[Path, os.stat_result]]:
    items: list[tuple[Path, os.stat_result]] = []
    if not root.is_dir():
        return items
    resolved_root = root.resolve()
    for dirpath, _dirnames, filenames in os.walk(resolved_root):
        dp = Path(dirpath)
        # Extra defense-in-depth: skip any nested protected folder name
        if any(part.lower() in ("trt_cache", "models") for part in dp.relative_to(resolved_root).parts):
            continue
        for fn in filenames:
            fp = dp / fn
            try:
                if not _is_subpath(fp, resolved_root):
                    continue
                st = fp.stat()
                items.append((fp, st))
            except OSError:
                continue
    return items


def _remove_empty_dirs(root: Path) -> None:
    if not root.is_dir():
        return
    resolved_root = root.resolve()
    for dirpath, _dirnames, _filenames in os.walk(resolved_root, topdown=False):
        dp = Path(dirpath)
        if dp == resolved_root:
            continue
        try:
            if not any(dp.iterdir()):
                dp.rmdir()
        except OSError:
            pass


def get_cache_usage_bytes(cache_dir: str | Path) -> int:
    """Return total bytes currently used inside `cache_dir`."""
    p = Path(cache_dir)
    if not p.is_dir():
        return 0
    return sum(st.st_size for _fp, st in _iter_cache_files(p))


def clear_media_cache(cache_dir: str | Path) -> tuple[int, int]:
    """Delete all files strictly inside `cache_dir`. Returns (deleted_count, freed_bytes)."""
    root = Path(cache_dir)
    if not is_safe_media_cache_dir(root):
        log_warning(f"Refused to clear unsafe cache path: {root}")
        raise ValueError(f"Refusing to clear protected or invalid cache path: {root}")

    if not root.is_dir():
        return 0, 0

    deleted = 0
    freed = 0
    for fp, st in _iter_cache_files(root):
        try:
            fp.unlink()
            deleted += 1
            freed += st.st_size
        except OSError:
            continue
    _remove_empty_dirs(root)
    log_info(f"Cleared media cache {root}: {deleted} file(s), {format_bytes(freed)} freed")
    return deleted, freed


def enforce_cache_policy(prefs: Preferences) -> dict[str, Any]:
    """Enforce media cache retention policy safely inside `prefs.cache_dir`.

    Never touches `cache/trt` or `models/`.
    """
    root = Path(prefs.cache_dir)
    policy = prefs.normalized_policy()
    result = {"policy": policy, "deleted": 0, "freed_bytes": 0, "remaining_bytes": 0}

    if not is_safe_media_cache_dir(root):
        log_warning(f"Skipped cache policy on unsafe path: {root}")
        return result

    root.mkdir(parents=True, exist_ok=True)
    files = _iter_cache_files(root)
    total_bytes = sum(st.st_size for _fp, st in files)

    if policy == "none":
        result["remaining_bytes"] = total_bytes
        return result

    deleted = 0
    freed = 0

    if policy == "max_age_days":
        cutoff = time.time() - max(1, int(prefs.cache_max_age_days)) * 86400.0
        for fp, st in files:
            if st.st_mtime < cutoff:
                try:
                    fp.unlink()
                    deleted += 1
                    freed += st.st_size
                    total_bytes -= st.st_size
                except OSError:
                    continue
    elif policy == "max_size_gb":
        limit_bytes = int(max(0.0001, float(prefs.cache_max_size_gb)) * (1024 ** 3))
        if total_bytes > limit_bytes:
            # Evict oldest mtime first
            files.sort(key=lambda item: item[1].st_mtime)
            for fp, st in files:
                if total_bytes <= limit_bytes:
                    break
                try:
                    fp.unlink()
                    deleted += 1
                    freed += st.st_size
                    total_bytes -= st.st_size
                except OSError:
                    continue

    if deleted > 0:
        _remove_empty_dirs(root)
        log_info(
            f"Cache policy ({policy}) evicted {deleted} file(s), freed {format_bytes(freed)} "
            f"(remaining {format_bytes(max(0, total_bytes))})"
        )

    result["deleted"] = deleted
    result["freed_bytes"] = freed
    result["remaining_bytes"] = max(0, total_bytes)
    return result
