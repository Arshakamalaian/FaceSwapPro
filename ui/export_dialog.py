"""Premiere-style Export Settings dialog with speed profiles and In/Out range."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config import ExportSettings, SwapSettings
from core.video_exporter import probe_nvenc_caps


ENCODERS = [
    ("nvenc_h264", "NVIDIA NVENC H.264 — Fastest & Most Compatible"),
    ("nvenc_hevc", "NVIDIA NVENC HEVC (H.265) — Smaller Files"),
    ("x264_cpu", "CPU x264 (H.264) — Software Fallback"),
    ("opencv_mp4v", "OpenCV mp4v — Legacy"),
]

NVENC_PRESETS = [
    ("p1", "p1 — Fastest (Draft)"),
    ("p3", "p3 — Fast (Recommended)"),
    ("p5", "p5 — Balanced Quality"),
    ("p7", "p7 — Slowest / Max Quality"),
]

SCALES = [
    (1.0, "100% — Original Resolution"),
    (0.75, "75% — Faster Export"),
    (0.5, "50% — Draft / Smallest"),
]


def _fmt_time(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _q_label(q: int) -> str:
    if q <= 14:
        return f"{q} — Very High (Large)"
    if q <= 19:
        return f"{q} — High"
    if q <= 23:
        return f"{q} — Balanced (Recommended)"
    if q <= 28:
        return f"{q} — Fast / Smaller File"
    return f"{q} — Draft / Low"


class ExportDialog(QDialog):
    """Simple export dialog pre-filled from the Premiere-style timeline In/Out."""

    def __init__(
        self,
        *,
        video_path: str,
        width: int,
        height: int,
        fps: float,
        total_frames: int,
        in_frame: int,
        out_frame: int,
        defaults: ExportSettings,
        execution_provider: str = "auto",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Export Video — Premiere-Style")
        self.setModal(True)
        self.setMinimumWidth(560)

        self._src_w = int(width)
        self._src_h = int(height)
        self._fps = float(fps) if fps > 0 else 30.0
        self._total = max(1, int(total_frames))
        self._in_frame = max(0, min(self._total - 1, int(in_frame)))
        self._out_frame = max(self._in_frame, min(self._total - 1, int(out_frame)))
        self._ext = Path(video_path).suffix or ".mp4"
        if self._ext.lower() not in (".mp4", ".mkv", ".mov", ".avi"):
            self._ext = ".mp4"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        # Source info card
        card = QFrame()
        card.setStyleSheet("QFrame { background:#23252b; border:1px solid #353944; border-radius:6px; }")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 8, 12, 8)
        t = QLabel(Path(video_path).name)
        t.setStyleSheet("font-weight:bold; font-size:13px; border:none;")
        dur = self._total / self._fps
        m = QLabel(f"Source: {width}×{height}  •  {self._fps:.3f} FPS  •  {self._total} frames  •  {_fmt_time(dur)}")
        m.setStyleSheet("color:#a7b0be; font-size:11px; border:none;")
        cl.addWidget(t)
        cl.addWidget(m)
        lay.addWidget(card)

        # 1-click speed profiles
        prof_row = QHBoxLayout()
        prof_lbl = QLabel("Quick Profile:")
        prof_lbl.setStyleSheet("font-weight:bold; color:#8ab4f8;")
        prof_row.addWidget(prof_lbl)
        b_turbo = QPushButton("⚡ Turbo Draft")
        b_turbo.setToolTip("NVENC p1 • CQ 24 • 75% scale — fastest possible export")
        b_turbo.clicked.connect(lambda: self._apply_profile("nvenc_h264", "p1", 24, 0.75))
        b_bal = QPushButton("⚖ Fast & Clean")
        b_bal.setToolTip("NVENC p3 • CQ 20 • 100% scale — best speed/quality balance")
        b_bal.clicked.connect(lambda: self._apply_profile("nvenc_h264", "p3", 20, 1.0))
        b_hq = QPushButton("🎬 Final Quality")
        b_hq.setToolTip("NVENC p5 • CQ 18 • 100% scale — crisp final export")
        b_hq.clicked.connect(lambda: self._apply_profile("nvenc_h264", "p5", 18, 1.0))
        prof_row.addWidget(b_turbo)
        prof_row.addWidget(b_bal)
        prof_row.addWidget(b_hq)
        prof_row.addStretch()
        lay.addLayout(prof_row)

        # Form
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setSpacing(9)

        self._name = QLineEdit(f"{Path(video_path).stem}_pro_swapped")
        self._name.textChanged.connect(self._refresh_preview)
        form.addRow("File Name:", self._name)

        frow = QHBoxLayout()
        self._folder = QLineEdit(defaults.output_dir)
        self._folder.textChanged.connect(self._refresh_preview)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        frow.addWidget(self._folder, stretch=1)
        frow.addWidget(browse)
        form.addRow("Output Folder:", frow)

        self._enc = QComboBox()
        caps = probe_nvenc_caps()
        sel = 0
        for i, (k, label) in enumerate(ENCODERS):
            if k in caps and not caps[k]:
                label = f"{label}  (unavailable — will use CPU x264)"
            self._enc.addItem(label, k)
            if k == defaults.encoder:
                sel = i
        self._enc.setCurrentIndex(sel)
        self._enc.currentIndexChanged.connect(self._on_enc_change)
        form.addRow("Encoder:", self._enc)

        self._ep_combo = QComboBox()
        ep_opts = [
            ("auto", "Auto (TRT FP16 + CUDA Graph → CUDA → CPU)"),
            ("tensorrt_nograph", "TensorRT FP16 (No CUDA Graph)"),
            ("cuda", "CUDA Only (Safe fallback)"),
            ("cpu", "CPU Only"),
        ]
        epsel = 0
        for i, (k, label) in enumerate(ep_opts):
            self._ep_combo.addItem(label, k)
            if k == str(execution_provider or "auto").lower():
                epsel = i
        self._ep_combo.setCurrentIndex(epsel)
        form.addRow("AI Provider:", self._ep_combo)

        self._preset = QComboBox()
        psel = 1
        for i, (k, label) in enumerate(NVENC_PRESETS):
            self._preset.addItem(label, k)
            if k == defaults.nvenc_preset:
                psel = i
        self._preset.setCurrentIndex(psel)
        form.addRow("Encoder Speed:", self._preset)

        self._scale = QComboBox()
        ssel = 0
        for i, (val, label) in enumerate(SCALES):
            self._scale.addItem(label, val)
            if abs(val - float(defaults.output_scale)) < 0.01:
                ssel = i
        self._scale.setCurrentIndex(ssel)
        self._scale.currentIndexChanged.connect(self._refresh_preview)
        form.addRow("Resolution:", self._scale)

        qrow = QHBoxLayout()
        self._qual = QSlider(Qt.Horizontal)
        self._qual.setRange(0, 50)
        self._qual.setValue(int(defaults.quality))
        self._qual_lbl = QLabel()
        self._qual_lbl.setMinimumWidth(195)
        self._qual.valueChanged.connect(lambda v: self._qual_lbl.setText(_q_label(v)))
        qrow.addWidget(self._qual, stretch=1)
        qrow.addWidget(self._qual_lbl)
        form.addRow("Quality (CQ/CRF):", qrow)

        self._range = QComboBox()
        is_custom = (self._in_frame > 0 or self._out_frame < self._total - 1)
        span_custom = max(1, self._out_frame - self._in_frame + 1)
        if is_custom:
            self._range.addItem(
                f"Timeline In → Out ({self._in_frame} → {self._out_frame}, {span_custom} frames, {_fmt_time(span_custom / self._fps)})",
                (self._in_frame, self._out_frame),
            )
        self._range.addItem(
            f"Entire Video (0 → {self._total - 1}, {self._total} frames, {_fmt_time(self._total / self._fps)})",
            (0, -1),
        )
        form.addRow("Export Range:", self._range)

        self._audio = QCheckBox("Keep original audio (AAC 192 kbps)")
        self._audio.setChecked(bool(defaults.keep_audio))
        form.addRow("", self._audio)

        self._chunked = QCheckBox("Chunked resumable export (resume if canceled/interrupted)")
        self._chunked.setChecked(bool(defaults.chunked_resume))
        form.addRow("", self._chunked)

        self._batch = QCheckBox("Experimental Batch Export (B=4 TRT — uses ~2× VRAM)")
        self._batch.setChecked(bool(getattr(defaults, "batch_export", False)))
        form.addRow("", self._batch)

        lay.addLayout(form)

        self._preview = QLabel("")
        self._preview.setWordWrap(True)
        self._preview.setStyleSheet(
            "color:#9ec5fe; background:#192130; border:1px solid #2e4366; "
            "border-radius:4px; padding:7px 9px; font-size:11px;"
        )
        lay.addWidget(self._preview)

        brow = QHBoxLayout()
        brow.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Add to Export Queue")
        ok.setObjectName("primaryBtn")
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        brow.addWidget(cancel)
        brow.addWidget(ok)
        lay.addLayout(brow)

        self._qual_lbl.setText(_q_label(self._qual.value()))
        self._on_enc_change()
        self._refresh_preview()

    def _apply_profile(self, enc: str, preset: str, qual: int, scale: float) -> None:
        self._enc.setCurrentIndex(max(0, self._enc.findData(enc)))
        self._preset.setCurrentIndex(max(0, self._preset.findData(preset)))
        self._qual.setValue(qual)
        for i in range(self._scale.count()):
            if abs(float(self._scale.itemData(i)) - scale) < 0.01:
                self._scale.setCurrentIndex(i)
                break
        self._refresh_preview()

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose Output Folder", self._folder.text().strip() or os.getcwd())
        if d:
            self._folder.setText(d)

    def _on_enc_change(self) -> None:
        is_ff = self._enc.currentData() != "opencv_mp4v"
        self._qual.setEnabled(is_ff)
        self._qual_lbl.setEnabled(is_ff)
        self._preset.setEnabled(is_ff)

    def _full_path(self) -> str:
        folder = self._folder.text().strip()
        stem = self._name.text().strip() or "export"
        if not Path(stem).suffix:
            stem += self._ext
        return os.path.join(folder, stem) if folder else stem

    def _refresh_preview(self) -> None:
        sc = float(self._scale.currentData() or 1.0)
        ow = max(2, (int(round(self._src_w * sc)) // 2) * 2)
        oh = max(2, (int(round(self._src_h * sc)) // 2) * 2)
        self._preview.setText(f"Output:  {self._full_path()}   ({ow}×{oh})")

    def selected_execution_provider(self) -> str:
        return str(self._ep_combo.currentData() or "auto")

    def result_settings(self) -> tuple[str, ExportSettings]:
        sf, ef = self._range.currentData()
        folder = self._folder.text().strip()
        return self._full_path(), ExportSettings(
            encoder=self._enc.currentData(),
            nvenc_preset=self._preset.currentData(),
            quality=int(self._qual.value()),
            output_scale=float(self._scale.currentData() or 1.0),
            output_dir=folder,
            keep_audio=self._audio.isChecked(),
            chunked_resume=self._chunked.isChecked(),
            batch_export=self._batch.isChecked(),
            start_frame=int(sf),
            end_frame=int(ef),
        )
