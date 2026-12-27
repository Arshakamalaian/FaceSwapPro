"""Per-session diagnostics logger (Qt-free).

Writes to E:\\FaceSwapPro\\logs\\session_latest.log, rotating the previous
run's log to session_prev.log once on startup so stale logs never pollute
the current session.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

from config import BASE_DIR


LOGS_DIR = BASE_DIR / "logs"
LATEST_LOG_PATH = LOGS_DIR / "session_latest.log"
PREV_LOG_PATH = LOGS_DIR / "session_prev.log"

_LOGGER: logging.Logger | None = None
_ROTATED = False


def get_session_logger(rotate: bool = False) -> logging.Logger:
    """Return the shared session logger. Pass rotate=True once at GUI startup."""
    global _LOGGER, _ROTATED
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if rotate and not _ROTATED:
        _ROTATED = True
        if LATEST_LOG_PATH.is_file():
            try:
                shutil.copy2(LATEST_LOG_PATH, PREV_LOG_PATH)
            except OSError:
                pass
        try:
            LATEST_LOG_PATH.write_text("", encoding="utf-8")
        except OSError:
            pass
        if _LOGGER is not None:
            for h in list(_LOGGER.handlers):
                h.close()
                _LOGGER.removeHandler(h)
            _LOGGER = None

    if _LOGGER is not None:
        return _LOGGER

    logger = logging.getLogger("FaceSwapPro")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        fh = logging.FileHandler(str(LATEST_LOG_PATH), mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(fh)
    _LOGGER = logger
    return logger


def log_info(msg: str) -> None:
    try:
        get_session_logger().info(msg)
    except Exception:
        pass


def log_warning(msg: str) -> None:
    try:
        get_session_logger().warning(msg)
    except Exception:
        pass


def log_error(msg: str) -> None:
    try:
        get_session_logger().error(msg)
    except Exception:
        pass


def get_log_path() -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if not LATEST_LOG_PATH.is_file():
        LATEST_LOG_PATH.write_text("", encoding="utf-8")
    return LATEST_LOG_PATH
