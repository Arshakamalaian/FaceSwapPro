"""Entry point for FaceSwapPro (Premiere-style, lightweight & modular)."""

from __future__ import annotations

import multiprocessing as mp
import sys

from PySide6.QtWidgets import QApplication

from core.cache_manager import enforce_cache_policy
from core.preferences import load_preferences
from core.session_logger import get_session_logger, log_info
from core.video_exporter import log_hardware_diagnostics, probe_nvenc_caps
from ui.main_window import MainWindow
from ui.theme import DARK_QSS


def main() -> int:
    mp.freeze_support()
    get_session_logger(rotate=True)
    prefs = load_preferences()
    enforce_cache_policy(prefs)
    if prefs.show_startup_diagnostics:
        log_hardware_diagnostics(prefs)
    else:
        caps = probe_nvenc_caps()
        log_info(f"FaceSwapPro started. NVENC caps: {caps}")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
