"""Smart Contact Sheet Dialog — tune settings across 6 representative frames at once!

Shows Closest, Widest, Darkest, Brightest, Profile, and Sharpest keyframes side
by side so you never spend 5 minutes exporting only to discover one bad scene.
"""

from __future__ import annotations

import copy
import threading

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config import SwapSettings
from core.face_atlas import FaceAtlas
from core.face_swapper import FaceSwapperEngine
from core.scene_scan import KeyframePick


def _bgr_pix(bgr: np.ndarray, w: int = 320, h: int = 190) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ih, iw, ch = rgb.shape
    img = QImage(rgb.data, iw, ih, ch * iw, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(img).scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class ContactSheetDialog(QDialog):
    _rendered = Signal(list, str)  # (list[np.ndarray], status_text)

    def __init__(
        self,
        *,
        keyframes: list[KeyframePick],
        engine: FaceSwapperEngine,
        atlas: FaceAtlas,
        settings: SwapSettings,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Smart Contact Sheet — Tune For Entire Video")
        self.resize(1060, 680)

        self._keyframes = keyframes
        self._engine = engine
        self._atlas = atlas
        self._settings = copy.deepcopy(settings)
        self._rendered.connect(self._on_rendered)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        hdr = QLabel(
            "These 6 frames represent the extremes of your entire video. "
            "Tweak the controls below and click 'Re-render Grid' to verify every lighting & angle in ~1 second."
        )
        hdr.setWordWrap(True)
        hdr.setStyleSheet("color:#b0b8c8; font-size:11px;")
        root.addWidget(hdr)

        # 3x2 grid
        grid_wrap = QWidget()
        grid = QGridLayout(grid_wrap)
        grid.setSpacing(8)
        self._cells: list[tuple[QLabel, QLabel]] = []
        for idx, kf in enumerate(self._keyframes[:6]):
            card = QFrame()
            card.setStyleSheet("QFrame { background:#202229; border:1px solid #343844; border-radius:6px; }")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(6, 6, 6, 6)
            cl.setSpacing(4)
            img_lbl = QLabel()
            img_lbl.setAlignment(Qt.AlignCenter)
            img_lbl.setMinimumSize(310, 175)
            img_lbl.setStyleSheet("background:#101216; border:none;")
            img_lbl.setPixmap(_bgr_pix(kf.bgr))
            cap_lbl = QLabel(f"{kf.label}  •  F {kf.frame}  ({kf.reason})")
            cap_lbl.setStyleSheet("color:#9ec5fe; font-size:11px; font-weight:bold; border:none;")
            cl.addWidget(img_lbl, stretch=1)
            cl.addWidget(cap_lbl)
            grid.addWidget(card, idx // 3, idx % 3)
            self._cells.append((img_lbl, cap_lbl))
        root.addWidget(grid_wrap, stretch=1)

        # Quick live controls strip
        ctrl = QFrame()
        ctrl.setStyleSheet("QFrame { background:#23252c; border:1px solid #343844; border-radius:6px; }")
        cl = QHBoxLayout(ctrl)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(10)

        cl.addWidget(QLabel("Restorer Blend:"))
        self._rb = QDoubleSpinBox()
        self._rb.setRange(0.0, 1.0)
        self._rb.setSingleStep(0.05)
        self._rb.setValue(self._settings.restorer_blend)
        cl.addWidget(self._rb)

        cl.addWidget(QLabel("Relight:"))
        self._rl = QDoubleSpinBox()
        self._rl.setRange(0.0, 1.0)
        self._rl.setSingleStep(0.05)
        self._rl.setValue(self._settings.relight_strength)
        cl.addWidget(self._rl)

        cl.addWidget(QLabel("Grain:"))
        self._gr = QDoubleSpinBox()
        self._gr.setRange(0.0, 1.5)
        self._gr.setSingleStep(0.05)
        self._gr.setValue(self._settings.grain_strength)
        cl.addWidget(self._gr)

        cl.addWidget(QLabel("Strength:"))
        self._st = QDoubleSpinBox()
        self._st.setRange(0.1, 1.0)
        self._st.setSingleStep(0.05)
        self._st.setValue(self._settings.swap_strength)
        cl.addWidget(self._st)

        self._lab_chk = QCheckBox("LAB Color")
        self._lab_chk.setChecked(self._settings.color_match_lab)
        cl.addWidget(self._lab_chk)

        self._xseg_chk = QCheckBox("XSeg")
        self._xseg_chk.setChecked(self._settings.use_xseg_mask)
        cl.addWidget(self._xseg_chk)

        cl.addStretch()
        self._rerender_btn = QPushButton("Re-render Grid")
        self._rerender_btn.clicked.connect(self._render_all)
        cl.addWidget(self._rerender_btn)
        root.addWidget(ctrl)

        brow = QHBoxLayout()
        self._status = QLabel("Ready.")
        self._status.setStyleSheet("color:#9aa3b2; font-size:11px;")
        brow.addWidget(self._status, stretch=1)
        cancel = QPushButton("Close")
        cancel.clicked.connect(self.reject)
        apply_btn = QPushButton("Apply Settings to Editor")
        apply_btn.setObjectName("primaryBtn")
        apply_btn.clicked.connect(self.accept)
        brow.addWidget(cancel)
        brow.addWidget(apply_btn)
        root.addLayout(brow)

        self._render_all()

    def _collect(self) -> SwapSettings:
        self._settings.restorer_blend = float(self._rb.value())
        self._settings.relight_strength = float(self._rl.value())
        self._settings.grain_strength = float(self._gr.value())
        self._settings.swap_strength = float(self._st.value())
        self._settings.color_match_lab = self._lab_chk.isChecked()
        self._settings.use_xseg_mask = self._xseg_chk.isChecked()
        return self._settings

    def _render_all(self) -> None:
        self._rerender_btn.setEnabled(False)
        self._status.setText("Rendering 6 keyframes…")
        s = copy.deepcopy(self._collect())
        kfs = self._keyframes[:6]

        def _work():
            import time
            t0 = time.perf_counter()
            outs: list[np.ndarray] = []
            try:
                for kf in kfs:
                    self._engine.reset_temporal_state()
                    out, _meta = self._engine.swap_frame(kf.bgr, self._atlas, s, force_full_detect=True)
                    outs.append(out)
                dt = time.perf_counter() - t0
                self._rendered.emit(outs, f"Rendered {len(outs)} keyframes in {dt:.2f}s")
            except Exception as exc:
                self._rendered.emit([], f"Error: {exc}")

        threading.Thread(target=_work, daemon=True).start()

    def _on_rendered(self, images: list, msg: str) -> None:
        self._rerender_btn.setEnabled(True)
        self._status.setText(msg)
        for i, bgr in enumerate(images):
            if i < len(self._cells):
                self._cells[i][0].setPixmap(_bgr_pix(bgr))

    def updated_settings(self) -> SwapSettings:
        return self._collect()
