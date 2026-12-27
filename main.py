"""Entry point for FaceSwapPro (Premiere-style, lightweight & modular)."""

from __future__ import annotations

import multiprocessing as mp
import sys

from PySide6.QtWidgets import QApplication

from core.session_logger import get_session_logger, log_info
from core.video_exporter import probe_nvenc_caps
from ui.main_window import MainWindow
from ui.theme import DARK_QSS


def main() -> int:
    mp.freeze_support()
    get_session_logger(rotate=True)
    caps = probe_nvenc_caps()
    log_info(f"FaceSwapPro started. NVENC caps: {caps}")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
