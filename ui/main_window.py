"""Premiere-style Video Editor main window for FaceSwapPro.

Includes all zero-new-AI innovations:
  - Multi-photo Yaw-indexed Face Atlas (SLERP angle matching)
  - Confidence Timeline heatmap (green / yellow / red)
  - Smart Contact Sheet (tune 6 representative keyframes at once)
  - Mini Pipeline Strip (live per-stage ms + click-to-inspect stage output)
  - Realism Pass (high-pass relight, camera grain, motion-blur match)
  - Perceptual Quality Budget + Chunked Resumable NVENC Export Queue
"""

from __future__ import annotations

import copy
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QIcon, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import (
    AppConfig,
    DEFAULT_OUTPUT_DIR,
    PRESETS,
    SwapSettings,
    load_config,
    save_config,
)
from core.face_atlas import FaceAtlas
from core.face_swapper import FaceSwapperEngine
from core.model_manager import get_vram_usage_mb
from core.preferences import Preferences, load_preferences, save_preferences
from core.scene_scan import ScanReport, scan_video
from ui.contact_sheet_dialog import ContactSheetDialog
from ui.export_dialog import ExportDialog
from ui.pipeline_strip import PipelineStripWidget
from ui.preferences_dialog import PreferencesDialog
from ui.queue_widget import ExportQueueWidget
from ui.timeline_widget import EditorTimelineWidget


def _bgr_to_pixmap(bgr: np.ndarray, max_w: int = 900, max_h: int = 520) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class _ClickableMonitorLabel(QLabel):
    """Program Monitor label that maps mouse clicks to video pixel coordinates."""

    video_clicked = Signal(float, float)

    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self._vid_w = 0
        self._vid_h = 0

    def set_video_size(self, w: int, h: int) -> None:
        self._vid_w = max(0, int(w))
        self._vid_h = max(0, int(h))

    def mousePressEvent(self, event) -> None:
        pm = self.pixmap()
        if pm is not None and not pm.isNull() and self._vid_w > 0 and self._vid_h > 0:
            pw, ph = pm.width(), pm.height()
            ox = (self.width() - pw) * 0.5
            oy = (self.height() - ph) * 0.5
            lx = event.position().x() - ox
            ly = event.position().y() - oy
            if 0 <= lx <= pw and 0 <= ly <= ph:
                vx = lx * (self._vid_w / float(pw))
                vy = ly * (self._vid_h / float(ph))
                self.video_clicked.emit(vx, vy)
        super().mousePressEvent(event)


class MainWindow(QMainWindow):
    _preview_ready = Signal(object, dict, str)   # (final_bgr, meta, status)
    _face_ready = Signal(object, str)            # (thumb_bgr, status)
    _scan_progress = Signal(int, int)
    _scan_done = Signal(object, str)             # (ScanReport | None, msg)
    _detect_done = Signal(object, str)           # (list[dict], msg)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceSwapPro — Video Editor")
        self.resize(1420, 890)

        self.cfg: AppConfig = load_config()
        self.prefs: Preferences = load_preferences()
        self._engine: FaceSwapperEngine | None = None
        self._engine_lock = threading.Lock()
        self._source_atlas: FaceAtlas | None = None
        self._last_scan: ScanReport | None = None
        self._last_vram_ui_update = 0.0
        self._minimized_paused = False
        self._panel_frames: dict[str, QFrame] = {}
        self._active_panel: str = "monitor"

        self._cap: cv2.VideoCapture | None = None
        self._video_meta = {"width": 0, "height": 0, "fps": 30.0, "total": 0}
        self._current_orig_bgr: np.ndarray | None = None
        self._current_swap_bgr: np.ndarray | None = None
        self._current_stages: dict[str, np.ndarray] = {}
        self._active_stage: str = "final"
        self._playing = False

        # Instant face detection + clickable actor lock
        self._detected_faces: list[tuple[np.ndarray, np.ndarray, float]] = []
        self._detected_face_items: list[dict] = []
        self._selected_face_idx: int = -1  # -1 = All/Auto

        # Live timeline face swap preview (latest-frame-only slot — drops stale frames)
        self._live_swap_on: bool = False
        self._live_busy: bool = False
        self._live_pending: tuple[np.ndarray, bool] | None = None  # (frame_bgr, force_full_detect)
        self._live_lock = threading.Lock()
        self._live_debounce = QTimer(self)
        self._live_debounce.setSingleShot(True)
        self._live_debounce.setInterval(65)
        self._live_debounce.timeout.connect(self._queue_current_frame_live_swap)

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._preview_ready.connect(self._on_preview_ready)
        self._face_ready.connect(self._on_face_ready)
        self._scan_progress.connect(lambda d, t: self._preview_status.setText(f"Scanning video… {d}/{t}"))
        self._scan_done.connect(self._on_scan_done)
        self._detect_done.connect(self._on_detect_done)

        self._build_menu_bar()
        self._build_ui()
        self._setup_shortcuts()
        self._apply_preferences(self.prefs, apply_defaults=False)
        self._apply_swap_to_ui(self.cfg.swap)
        self._set_active_panel("monitor")

        valid_faces = [f for f in self.cfg.last_source_faces if os.path.isfile(f)]
        if not valid_faces and self.cfg.last_source_face and os.path.isfile(self.cfg.last_source_face):
            valid_faces = [self.cfg.last_source_face]
        if valid_faces:
            self._load_source_faces(valid_faces)
        if self.cfg.last_target_video and os.path.isfile(self.cfg.last_target_video):
            self._load_target_video(self.cfg.last_target_video)

    def _build_menu_bar(self) -> None:
        mb = self.menuBar()
        edit_menu = mb.addMenu("&Edit")
        prefs_act = QAction("&Preferences…", self)
        prefs_act.setShortcut(QKeySequence("Ctrl+,"))
        prefs_act.triggered.connect(self._open_preferences_dialog)
        edit_menu.addAction(prefs_act)

        help_menu = mb.addMenu("&Help")
        sc_act = QAction("Keyboard &Shortcuts…", self)
        sc_act.triggered.connect(self._show_shortcuts_popup)
        help_menu.addAction(sc_act)

    def _register_panel(self, name: str, frame: QFrame) -> None:
        frame.setProperty("activePanel", "false")
        self._panel_frames[name] = frame
        frame.installEventFilter(self)

    def _set_active_panel(self, name: str) -> None:
        if name == self._active_panel and self._panel_frames.get(name, QFrame()).property("activePanel") == "true":
            return
        self._active_panel = name
        for key, frame in self._panel_frames.items():
            want = "true" if key == name else "false"
            if frame.property("activePanel") != want:
                frame.setProperty("activePanel", want)
                frame.style().unpolish(frame)
                frame.style().polish(frame)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.MouseButtonPress:
            for key, frame in self._panel_frames.items():
                if obj is frame or (isinstance(obj, QWidget) and frame.isAncestorOf(obj)):
                    self._set_active_panel(key)
                    break
        return super().eventFilter(obj, event)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 4)
        root.setSpacing(4)

        # ---- Sleek 44px Top Header Bar ----
        topbar = QWidget()
        topbar.setFixedHeight(44)
        topbar.setStyleSheet("background:#15171c; border-bottom:1px solid #2d313b;")
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(12, 4, 12, 4)
        tb.setSpacing(10)

        brand = QLabel("FaceSwapPro")
        brand.setStyleSheet("font-size:15px; font-weight:bold; color:#ffffff; border:none;")
        tb.addWidget(brand)

        self._preset_combo = QComboBox()
        self._preset_combo.setMinimumWidth(205)
        self._preset_combo.setToolTip("1-click tuned presets (speed vs realism).")
        for name in PRESETS:
            self._preset_combo.addItem(name)
        if self.cfg.last_preset in PRESETS:
            self._preset_combo.setCurrentText(self.cfg.last_preset)
        self._preset_combo.currentTextChanged.connect(self._on_preset_selected)
        tb.addWidget(self._preset_combo)

        tb.addStretch()

        used, tot = get_vram_usage_mb()
        self._vram_lbl = QLabel(f"VRAM: {used}/{tot} MB" if tot else "VRAM: —")
        self._vram_lbl.setStyleSheet(
            "background:#20242d; color:#9ec5fe; border:1px solid #32394a; "
            "border-radius:10px; padding:3px 10px; font-family:Consolas; font-size:11px;"
        )
        tb.addWidget(self._vram_lbl)

        self._backend_lbl = QLabel("rf:— | swap:— | rest:— | xseg:—")
        self._backend_lbl.setStyleSheet(
            "background:#1b2620; color:#5fd35f; border:1px solid #2f4f3c; "
            "border-radius:10px; padding:3px 10px; font-family:Consolas; font-size:10px;"
        )
        tb.addWidget(self._backend_lbl)

        free_btn = QPushButton("Free VRAM")
        free_btn.setToolTip("Unload preview models from GPU memory.")
        free_btn.clicked.connect(self._free_preview_vram)
        tb.addWidget(free_btn)

        tb.addStretch()

        help_btn = QPushButton("?")
        help_btn.setFixedWidth(30)
        help_btn.setToolTip("Keyboard shortcuts")
        help_btn.clicked.connect(self._show_shortcuts_popup)
        tb.addWidget(help_btn)

        self._export_btn = QPushButton("Export Video…")
        self._export_btn.setObjectName("primaryBtn")
        self._export_btn.setMinimumHeight(30)
        self._export_btn.clicked.connect(self._open_export_dialog)
        tb.addWidget(self._export_btn)

        root.addWidget(topbar)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.setHandleWidth(4)
        hsplit = QSplitter(Qt.Horizontal)
        hsplit.setHandleWidth(4)

        # ---- LEFT: Media Bin ----
        left_wrap = QFrame()
        left_wrap.setObjectName("mediaBinPanel")
        left_wrap.setMinimumWidth(220)
        self._register_panel("media", left_wrap)
        left = QVBoxLayout(left_wrap)
        left.setContentsMargins(4, 4, 4, 4)
        left.setSpacing(8)

        face_box = QGroupBox("Media Bin • Face Atlas")
        fl = QVBoxLayout(face_box)
        self._face_thumb_lbl = QLabel("No face selected")
        self._face_thumb_lbl.setAlignment(Qt.AlignCenter)
        self._face_thumb_lbl.setFixedHeight(135)
        self._face_thumb_lbl.setStyleSheet("background:#15171b; border:1px solid #30343e; border-radius:4px;")
        self._face_info = QLabel("Pick 1 or multiple angles of the same person for best profile realism.")
        self._face_info.setWordWrap(True)
        self._face_info.setStyleSheet("color:#9aa3b2; font-size:11px;")
        pick_face = QPushButton("Choose Face Photo(s)…")
        pick_face.setToolTip("Select 1 photo, or Ctrl+click multiple angles (front/left/right) to build a Face Atlas.")
        pick_face.clicked.connect(self._pick_faces)
        fl.addWidget(self._face_thumb_lbl)
        fl.addWidget(self._face_info)
        fl.addWidget(pick_face)
        left.addWidget(face_box)

        vid_box = QGroupBox("Media Bin • Target Clip")
        vl = QVBoxLayout(vid_box)
        self._vid_name = QLabel("No video selected")
        self._vid_name.setWordWrap(True)
        self._vid_name.setStyleSheet("font-weight:bold;")
        self._vid_meta_lbl = QLabel("Resolution / FPS / Duration will appear here.")
        self._vid_meta_lbl.setWordWrap(True)
        self._vid_meta_lbl.setStyleSheet("color:#9aa3b2; font-size:11px;")
        pick_vid = QPushButton("Choose Video…")
        pick_vid.clicked.connect(self._pick_video)
        vl.addWidget(self._vid_name)
        vl.addWidget(self._vid_meta_lbl)
        vl.addWidget(pick_vid)
        left.addWidget(vid_box)
        left.addStretch()

        # ---- CENTER: Program Monitor + Mini Pipeline Strip + Timeline ----
        center_wrap = QWidget()
        center = QVBoxLayout(center_wrap)
        center.setContentsMargins(2, 2, 2, 2)
        center.setSpacing(6)

        mon_frame = QFrame()
        mon_frame.setObjectName("monitorPanel")
        self._register_panel("monitor", mon_frame)
        mon_lay = QVBoxLayout(mon_frame)
        mon_lay.setContentsMargins(6, 6, 6, 6)
        mon_lay.setSpacing(5)

        mon_hdr = QHBoxLayout()
        mon_title = QLabel("Program Monitor")
        mon_title.setStyleSheet("font-weight:bold; color:#8ab4f8;")
        self._live_swap_btn = QPushButton("Live Face Swap: OFF")
        self._live_swap_btn.setCheckable(True)
        self._live_swap_btn.setToolTip("Toggle continuous face swap across scrubbing and playback (shortcut: F).")
        self._live_swap_btn.toggled.connect(self._on_toggle_live_swap)
        self._detect_btn = QPushButton("Detect Faces")
        self._detect_btn.setToolTip("Detect all faces in the current frame; click a box to lock onto that person.")
        self._detect_btn.clicked.connect(self._detect_faces_current)
        self._test_swap_btn = QPushButton("Preview Frame")
        self._test_swap_btn.setToolTip("Swap the current frame once and show stage timings.")
        self._test_swap_btn.clicked.connect(self._preview_swap_current)
        self._scan_btn = QPushButton("Scan & Contact Sheet")
        self._scan_btn.setToolTip("Build the Confidence Heatmap and open the 6-frame Contact Sheet.")
        self._scan_btn.clicked.connect(self._start_scan_and_sheet)
        self._compare_chk = QCheckBox("Split Before/After")
        self._compare_chk.toggled.connect(self._refresh_preview_display)
        self._preview_status = QLabel("Ready.")
        self._preview_status.setStyleSheet("color:#9aa3b2; font-size:11px;")
        mon_hdr.addWidget(mon_title)
        mon_hdr.addSpacing(4)
        mon_hdr.addWidget(self._live_swap_btn)
        mon_hdr.addWidget(self._detect_btn)
        mon_hdr.addWidget(self._test_swap_btn)
        mon_hdr.addWidget(self._scan_btn)
        mon_hdr.addWidget(self._compare_chk)
        mon_hdr.addStretch()
        mon_hdr.addWidget(self._preview_status)
        mon_lay.addLayout(mon_hdr)

        self._preview_lbl = _ClickableMonitorLabel("Load a Source Face & Target Video to start editing")
        self._preview_lbl.setAlignment(Qt.AlignCenter)
        self._preview_lbl.setMinimumSize(460, 300)
        self._preview_lbl.setStyleSheet(
            "background:#0f1014; border:1px solid #30343e; border-radius:6px; color:#8b93a5;"
        )
        self._preview_lbl.video_clicked.connect(self._on_monitor_clicked)
        mon_lay.addWidget(self._preview_lbl, stretch=1)

        # Compact detected-faces chip row (hidden until Detect Faces runs)
        self._faces_row = QWidget()
        self._faces_row_lay = QHBoxLayout(self._faces_row)
        self._faces_row_lay.setContentsMargins(4, 0, 4, 0)
        self._faces_row_lay.setSpacing(6)
        self._faces_row.setVisible(False)
        mon_lay.addWidget(self._faces_row)

        self._pipe_strip = PipelineStripWidget()
        self._pipe_strip.stage_selected.connect(self._on_stage_selected)
        mon_lay.addWidget(self._pipe_strip)
        center.addWidget(mon_frame, stretch=1)

        self._timeline = EditorTimelineWidget()
        self._timeline.frame_changed.connect(self._on_timeline_seek)
        self._timeline.play_toggled.connect(self._toggle_play)
        self._register_panel("timeline", self._timeline)
        center.addWidget(self._timeline)

        # ---- RIGHT: Clean 3-Tab Premiere Inspector (Basic | Mask & Realism | Advanced) ----
        right_panel = QWidget()
        right_panel.setMinimumWidth(305)
        right_outer = QVBoxLayout(right_panel)
        right_outer.setContentsMargins(2, 4, 4, 4)
        right_outer.setSpacing(6)

        tabs = QTabWidget()

        # Tab 1: Basic
        tab_basic = QWidget()
        bl = QVBoxLayout(tab_basic)
        bl.setContentsMargins(6, 6, 6, 6)
        bl.setSpacing(8)

        smart_box = QGroupBox("Swap & Quality")
        sf = QFormLayout(smart_box)
        sf.setLabelAlignment(Qt.AlignRight)

        self._restorer_combo = QComboBox()
        for k, label in [
            ("adaptive", "Auto Adaptive (Recommended)"),
            ("gpen256", "GPEN 256 (Fast TRT)"),
            ("gfpgan512", "GFPGAN 512 (Detail)"),
            ("gpen512", "GPEN 512 (Sharp)"),
            ("none", "None (Fastest)"),
        ]:
            self._restorer_combo.addItem(label, k)
        sf.addRow("Restorer:", self._restorer_combo)

        self._restorer_blend = QDoubleSpinBox()
        self._restorer_blend.setRange(0.0, 1.0)
        self._restorer_blend.setSingleStep(0.05)
        sf.addRow("Restorer Blend:", self._restorer_blend)

        self._detect_interval = QSpinBox()
        self._detect_interval.setRange(1, 30)
        sf.addRow("Detect Every N:", self._detect_interval)

        self._roi_chk = QCheckBox("ROI face tracking")
        self._smooth_chk = QCheckBox("One-Euro landmark smoothing")
        self._lab_chk = QCheckBox("EMA LAB color matching")
        self._xseg_chk = QCheckBox("DFL XSeg occlusion mask (TRT)")
        self._angle_chk = QCheckBox("Angle-aware soft blend")
        for cb in (self._roi_chk, self._smooth_chk, self._lab_chk, self._xseg_chk, self._angle_chk):
            sf.addRow("", cb)
        bl.addWidget(smart_box)
        bl.addStretch()
        tabs.addTab(tab_basic, "Basic")

        # Tab 2: Mask & Realism (VisoMaster controls)
        tab_mask_scroll = QScrollArea()
        tab_mask_scroll.setWidgetResizable(True)
        tab_mask = QWidget()
        ml = QVBoxLayout(tab_mask)
        ml.setContentsMargins(6, 6, 6, 6)
        ml.setSpacing(8)

        mbox = QGroupBox("4-Side Border Mask")
        mf = QFormLayout(mbox)
        mf.setLabelAlignment(Qt.AlignRight)
        self._mask_top = QDoubleSpinBox(); self._mask_top.setRange(0.0, 0.40); self._mask_top.setSingleStep(0.02)
        self._mask_bot = QDoubleSpinBox(); self._mask_bot.setRange(0.0, 0.40); self._mask_bot.setSingleStep(0.02)
        self._mask_left = QDoubleSpinBox(); self._mask_left.setRange(0.0, 0.40); self._mask_left.setSingleStep(0.02)
        self._mask_right = QDoubleSpinBox(); self._mask_right.setRange(0.0, 0.40); self._mask_right.setSingleStep(0.02)
        self._mask_blur = QDoubleSpinBox(); self._mask_blur.setRange(0.02, 0.35); self._mask_blur.setSingleStep(0.02)
        self._diff_spin = QDoubleSpinBox(); self._diff_spin.setRange(0.0, 0.35); self._diff_spin.setSingleStep(0.02)
        self._diff_spin.setToolTip("VisoMaster Differencing: 0=off; preserves glasses, bangs, and hands.")
        self._mouth_spin = QDoubleSpinBox(); self._mouth_spin.setRange(0.0, 1.0); self._mouth_spin.setSingleStep(0.05)
        self._mouth_spin.setToolTip("Blends original inner-mouth & teeth back onto swapped face.")
        self._mouth_preserve_chk = QCheckBox("Preserve inner mouth / teeth")

        # VisoMaster-style Occlusion Mask sliders & preview toggles
        self._erode_slider = QSlider(Qt.Horizontal); self._erode_slider.setRange(-20, 20)
        self._erode_val = QLabel("0 px"); self._erode_val.setMinimumWidth(42)
        self._erode_slider.valueChanged.connect(lambda v: self._erode_val.setText(f"{v:+d} px"))
        erode_row = QHBoxLayout(); erode_row.addWidget(self._erode_slider, 1); erode_row.addWidget(self._erode_val)

        self._blur_px_slider = QSlider(Qt.Horizontal); self._blur_px_slider.setRange(0, 40)
        self._blur_px_val = QLabel("11 px"); self._blur_px_val.setMinimumWidth(42)
        self._blur_px_slider.valueChanged.connect(lambda v: self._blur_px_val.setText(f"{v} px"))
        blur_px_row = QHBoxLayout(); blur_px_row.addWidget(self._blur_px_slider, 1); blur_px_row.addWidget(self._blur_px_val)

        mask_toggles = QHBoxLayout()
        self._xseg_toggle_btn = QPushButton("XSeg Occlusion")
        self._xseg_toggle_btn.setCheckable(True)
        self._xseg_toggle_btn.setChecked(True)
        self._xseg_toggle_btn.toggled.connect(self._xseg_chk.setChecked)
        self._xseg_chk.toggled.connect(self._xseg_toggle_btn.setChecked)
        self._mask_overlay_btn = QPushButton("Mask Overlay Preview")
        self._mask_overlay_btn.setCheckable(True)
        self._mask_overlay_btn.setToolTip("Tint the active swap/occlusion mask semi-transparently in preview mode.")
        mask_toggles.addWidget(self._xseg_toggle_btn)
        mask_toggles.addWidget(self._mask_overlay_btn)

        mf.addRow("Top:", self._mask_top)
        mf.addRow("Bottom:", self._mask_bot)
        mf.addRow("Left:", self._mask_left)
        mf.addRow("Right:", self._mask_right)
        mf.addRow("Border Blur:", self._mask_blur)
        mf.addRow("Mask Erode:", erode_row)
        mf.addRow("Mask Blur:", blur_px_row)
        mf.addRow("Differencing:", self._diff_spin)
        mf.addRow("Restore Mouth:", self._mouth_spin)
        mf.addRow("", self._mouth_preserve_chk)
        mf.addRow("", mask_toggles)
        ml.addWidget(mbox)

        real_box = QGroupBox("Realism Pass (Zero AI)")
        rf = QFormLayout(real_box)
        rf.setLabelAlignment(Qt.AlignRight)
        self._real_chk = QCheckBox("Enable Realism Pass")
        self._real_chk.setToolTip("Low-freq relight + eye catchlights + tiled grain + motion-blur match.")
        rf.addRow("", self._real_chk)
        self._relight_spin = QDoubleSpinBox()
        self._relight_spin.setRange(0.0, 1.0)
        self._relight_spin.setSingleStep(0.05)
        rf.addRow("Relight:", self._relight_spin)
        self._grain_spin = QDoubleSpinBox()
        self._grain_spin.setRange(0.0, 1.5)
        self._grain_spin.setSingleStep(0.05)
        rf.addRow("Camera Grain:", self._grain_spin)
        self._sharp_chk = QCheckBox("Match motion blur / sharpness")
        rf.addRow("", self._sharp_chk)
        ml.addWidget(real_box)

        stab_box = QGroupBox("Anti-Jitter & Temporal Stability (0 MB VRAM)")
        stf = QFormLayout(stab_box)
        stf.setLabelAlignment(Qt.AlignRight)
        self._stab_chk = QCheckBox("Enable Temporal Anti-Jitter")
        self._stab_chk.setToolTip("XSeg mask EMA + DIS Optical Flow deflicker with occlusion guard.")
        stf.addRow("", self._stab_chk)
        self._mask_ema_spin = QDoubleSpinBox()
        self._mask_ema_spin.setRange(0.0, 0.85)
        self._mask_ema_spin.setSingleStep(0.05)
        self._mask_ema_spin.setToolTip("Smooths hair/glasses/jaw mask edges across frames.")
        stf.addRow("Mask EMA:", self._mask_ema_spin)
        self._flow_blend_spin = QDoubleSpinBox()
        self._flow_blend_spin.setRange(0.0, 0.55)
        self._flow_blend_spin.setSingleStep(0.05)
        self._flow_blend_spin.setToolTip("Motion-compensated DIS Optical Flow deflicker (auto-zeros on blinks/lips).")
        stf.addRow("Flow Deflicker:", self._flow_blend_spin)
        ml.addWidget(stab_box)
        ml.addStretch()
        tab_mask_scroll.setWidget(tab_mask)
        tabs.addTab(tab_mask_scroll, "Mask & Realism")

        # Tab 3: Advanced (Multi-Face Lock & Runtime)
        tab_adv = QWidget()
        al = QVBoxLayout(tab_adv)
        al.setContentsMargins(6, 6, 6, 6)
        al.setSpacing(8)

        lock_box = QGroupBox("Multi-Face Target Lock")
        lf = QFormLayout(lock_box)
        lf.setLabelAlignment(Qt.AlignRight)
        self._actor_lock_chk = QCheckBox("Enable Actor / Identity Lock")
        self._actor_lock_chk.setChecked(True)
        self._lock_status = QLabel("Off (swaps largest face)")
        self._lock_status.setStyleSheet("color:#9aa3b2; font-size:11px;")
        self._sim_spin = QDoubleSpinBox()
        self._sim_spin.setRange(0.20, 0.85)
        self._sim_spin.setSingleStep(0.05)
        self._sim_spin.setValue(0.45)
        self._sim_spin.setToolTip("Minimum cosine similarity (0.20 - 0.85; 0.45 recommended).")
        self._sim_slider = QSlider(Qt.Horizontal)
        self._sim_slider.setRange(20, 85)
        self._sim_slider.setValue(45)
        self._sim_slider.valueChanged.connect(lambda v: self._sim_spin.setValue(v / 100.0))
        self._sim_spin.valueChanged.connect(lambda v: self._sim_slider.setValue(int(round(v * 100))))
        sim_row = QHBoxLayout()
        sim_row.addWidget(self._sim_slider, 1)
        sim_row.addWidget(self._sim_spin)
        lock_row = QHBoxLayout()
        lock_btn = QPushButton("Lock Current Face")
        lock_btn.clicked.connect(self._lock_current_face)
        clear_lock_btn = QPushButton("Clear")
        clear_lock_btn.clicked.connect(self._clear_face_lock)
        lock_row.addWidget(lock_btn)
        lock_row.addWidget(clear_lock_btn)
        lf.addRow("", self._actor_lock_chk)
        lf.addRow("Status:", self._lock_status)
        lf.addRow("Lock Threshold:", sim_row)
        lf.addRow("", lock_row)
        al.addWidget(lock_box)

        rt_box = QGroupBox("Engine & VRAM")
        rtf = QVBoxLayout(rt_box)
        self._percept_chk = QCheckBox("Perceptual quality budget")
        self._trt_chk = QCheckBox("Use TensorRT FP16 (core + GPEN-256 + XSeg)")
        rtf.addWidget(self._percept_chk)
        rtf.addWidget(self._trt_chk)
        al.addWidget(rt_box)
        al.addStretch()
        tabs.addTab(tab_adv, "Advanced")

        right_outer.addWidget(tabs, stretch=1)

        hsplit.addWidget(left_wrap)
        hsplit.addWidget(center_wrap)
        hsplit.addWidget(right_panel)
        hsplit.setStretchFactor(0, 0)
        hsplit.setStretchFactor(1, 1)
        hsplit.setStretchFactor(2, 0)
        hsplit.setSizes([250, 845, 315])

        self._queue = ExportQueueWidget()
        vsplit.addWidget(hsplit)
        vsplit.addWidget(self._queue)
        vsplit.setStretchFactor(0, 1)
        vsplit.setStretchFactor(1, 0)
        vsplit.setSizes([690, 175])
        root.addWidget(vsplit)

    def _show_shortcuts_popup(self) -> None:
        QMessageBox.information(
            self,
            "Keyboard Shortcuts",
            "Space — Play / Pause monitor\n"
            "F — Toggle Live Face Swap\n"
            "M — Toggle marker at playhead\n"
            "I / O — Set Export In / Out point\n"
            "← / → — Step 1 frame\n"
            "Shift + ← / → — Step 10 frames\n"
            "Ctrl + , — Open Preferences",
        )

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key_Space), self, self._toggle_play)
        QShortcut(QKeySequence(Qt.Key_F), self, lambda: self._live_swap_btn.toggle())
        QShortcut(QKeySequence(Qt.Key_M), self, self._timeline.toggle_marker)
        QShortcut(QKeySequence(Qt.Key_I), self, self._timeline.mark_in)
        QShortcut(QKeySequence(Qt.Key_O), self, self._timeline.mark_out)
        QShortcut(QKeySequence(Qt.Key_Left), self, lambda: self._timeline.step(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, lambda: self._timeline.step(1))
        QShortcut(QKeySequence("Shift+Left"), self, lambda: self._timeline.step(-10))
        QShortcut(QKeySequence("Shift+Right"), self, lambda: self._timeline.step(10))

        # Wire debounced instant live preview when key sliders/checks change
        for w in (
            self._restorer_blend, self._relight_spin, self._grain_spin,
            self._mask_top, self._mask_bot, self._mask_left, self._mask_right,
            self._mask_blur, self._diff_spin, self._mouth_spin, self._sim_spin,
            self._mask_ema_spin, self._flow_blend_spin,
            self._erode_slider, self._blur_px_slider,
        ):
            w.valueChanged.connect(self._schedule_live_refresh)
        self._restorer_combo.currentIndexChanged.connect(self._schedule_live_refresh)
        for cb in (
            self._lab_chk, self._xseg_chk, self._angle_chk, self._real_chk,
            self._sharp_chk, self._stab_chk, self._mouth_preserve_chk,
            self._mask_overlay_btn, self._actor_lock_chk,
        ):
            cb.toggled.connect(self._schedule_live_refresh)

    def _open_preferences_dialog(self) -> None:
        dlg = PreferencesDialog(self.prefs, parent=self)
        if dlg.exec() == PreferencesDialog.Accepted:
            self.prefs = dlg.result_preferences()
            save_preferences(self.prefs)
            self._apply_preferences(self.prefs, apply_defaults=True)
            self._preview_status.setText("Preferences saved.")

    def _apply_preferences(self, prefs: Preferences, *, apply_defaults: bool = False) -> None:
        self._timeline.apply_preferences(prefs)
        if apply_defaults:
            self.cfg.swap.actor_lock_enabled = prefs.default_actor_lock_enabled
            self.cfg.swap.actor_similarity_threshold = prefs.default_actor_similarity_threshold
            self.cfg.swap.use_xseg_mask = prefs.default_xseg_enabled
            self.cfg.swap.xseg_enabled = prefs.default_xseg_enabled
            self.cfg.swap.mask_erode = prefs.default_mask_erode
            self.cfg.swap.mask_blur_px = prefs.default_mask_blur
            self.cfg.swap.mouth_mask_preserve = prefs.default_mouth_mask_preserve
            self._apply_swap_to_ui(self.cfg.swap)

    def _update_vram_label(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_vram_ui_update) < 0.125:
            return
        self._last_vram_ui_update = now
        used, tot = get_vram_usage_mb()
        if tot:
            self._vram_lbl.setText(f"VRAM: {used} / {tot} MB")

    def changeEvent(self, event) -> None:
        """Pause live UI pixmap conversions & throttled updates while minimized during export."""
        if event.type() == QEvent.WindowStateChange:
            minimized = bool(self.isMinimized())
            if minimized and not self._minimized_paused:
                self._minimized_paused = True
                if self._playing:
                    self._stop_play()
                self._live_debounce.stop()
                if self._queue.has_active_job():
                    self._queue.set_ui_paused(True)
            elif not minimized and self._minimized_paused:
                self._minimized_paused = False
                self._queue.set_ui_paused(False)
                self._refresh_preview_display()
                self._update_vram_label(force=True)
        super().changeEvent(event)

    def _schedule_live_refresh(self, *_args) -> None:
        if self._live_swap_on and self._current_orig_bgr is not None and self._source_atlas is not None:
            self._live_debounce.start()

    def _on_toggle_live_swap(self, checked: bool) -> None:
        self._live_swap_on = bool(checked)
        if self._live_swap_on:
            self._live_swap_btn.setText("Live Face Swap: ON")
            self._live_swap_btn.setStyleSheet(
                "QPushButton { background:#246a3b; color:#ffffff; border:1px solid #3ea860; font-weight:bold; }"
            )
            self._queue_current_frame_live_swap()
        else:
            self._live_swap_btn.setText("Live Face Swap: OFF")
            self._live_swap_btn.setStyleSheet("")
            self._current_swap_bgr = None
            self._current_stages = {}
            self._refresh_preview_display()

    def _queue_current_frame_live_swap(self, *, force_full_detect: bool = False) -> None:
        if not self._live_swap_on or self._current_orig_bgr is None or self._source_atlas is None:
            return
        # Always read Qt widgets on the main GUI thread (never inside a worker thread!).
        settings = copy.deepcopy(self._collect_swap_settings())
        with self._live_lock:
            self._live_pending = (self._current_orig_bgr.copy(), force_full_detect, settings)
            if self._live_busy:
                return
            self._live_busy = True

        def _worker() -> None:
            while True:
                with self._live_lock:
                    item = self._live_pending
                    self._live_pending = None
                    if item is None:
                        self._live_busy = False
                        return
                frame, full_det, snap_settings = item
                try:
                    eng = self._get_engine(snap_settings)
                    out, meta = eng.swap_frame(
                        frame, self._source_atlas, snap_settings, force_full_detect=full_det, capture_stages=True
                    )
                    total_ms = sum(meta.get("timings_ms", {}).values())
                    fps_txt = f"{1000.0 / total_ms:.1f} FPS" if total_ms > 0 else "—"
                    msg = (
                        f"LIVE {fps_txt} • face={meta['face_px']}px • {meta['restorer']}"
                        if meta["found"]
                        else f"LIVE {fps_txt} • no face"
                    )
                    self._preview_ready.emit(out, meta, msg)
                except Exception as exc:
                    self._preview_ready.emit(None, {}, f"Live error: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    # ---- Instant Face Detection & Click-to-Lock ----------------------------------

    def _detect_faces_current(self) -> None:
        if self._current_orig_bgr is None:
            QMessageBox.information(self, "No Frame", "Load a Target Video first.")
            return
        frame = self._current_orig_bgr.copy()
        snap_settings = copy.deepcopy(self._collect_swap_settings())
        self._detect_btn.setEnabled(False)
        self._preview_status.setText("Detecting faces…")

        def _work() -> None:
            try:
                eng = self._get_engine(snap_settings)
                items = eng.detect_frame_faces(frame, score_thresh=snap_settings.detect_score)
                self._detect_done.emit(items, f"Detected {len(items)} face(s) — click a box or chip to lock")
            except Exception as exc:
                self._detect_done.emit([], f"Detect error: {exc}")

        threading.Thread(target=_work, daemon=True).start()

    def _on_detect_done(self, items: list, msg: str) -> None:
        self._detect_btn.setEnabled(True)
        self._detected_face_items = items
        self._detected_faces = [(it["bbox"], it["kps"], it["score"]) for it in items]
        self._preview_status.setText(msg)
        self._rebuild_face_chips()
        self._refresh_preview_display()

    def _rebuild_face_chips(self) -> None:
        while self._faces_row_lay.count():
            item = self._faces_row_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        if not self._detected_faces:
            self._faces_row.setVisible(False)
            return
        lbl = QLabel("Faces in frame:")
        lbl.setStyleSheet("color:#9aa3b2; font-size:11px;")
        self._faces_row_lay.addWidget(lbl)
        all_btn = QPushButton("Auto")
        if self._selected_face_idx == -1:
            all_btn.setStyleSheet("QPushButton { background:#2f4c73; color:#fff; font-weight:bold; }")
        all_btn.clicked.connect(lambda: self._select_detected_face(-1))
        self._faces_row_lay.addWidget(all_btn)
        items = self._detected_face_items if len(self._detected_face_items) == len(self._detected_faces) else None
        for i, (bbox, _kps, _sc) in enumerate(self._detected_faces):
            if items is not None:
                it = items[i]
                label = f"Face #{it['index']} · {int(round(it['face_px']))}px"
                thumb = it.get("thumb_bgr")
            else:
                fw = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]))
                label = f"Face #{i + 1} · {fw}px"
                thumb = None
            b = QPushButton(label)
            if thumb is not None and thumb.size > 0:
                b.setIcon(QIcon(_bgr_to_pixmap(thumb, 28, 28)))
                b.setIconSize(QSize(28, 28))
            if i == self._selected_face_idx:
                b.setStyleSheet("QPushButton { background:#246a3b; color:#fff; font-weight:bold; }")
            b.clicked.connect(lambda _c=False, idx=i: self._select_detected_face(idx))
            self._faces_row_lay.addWidget(b)
        self._faces_row_lay.addStretch()
        self._faces_row.setVisible(True)

    def _on_monitor_clicked(self, vx: float, vy: float) -> None:
        if not self._detected_faces:
            return
        for i, (bbox, _kps, _sc) in enumerate(self._detected_faces):
            if bbox[0] <= vx <= bbox[2] and bbox[1] <= vy <= bbox[3]:
                self._select_detected_face(i)
                return

    def _select_detected_face(self, idx: int) -> None:
        self._selected_face_idx = idx
        if idx < 0 or idx >= len(self._detected_faces):
            self._clear_face_lock()
        elif self._current_orig_bgr is not None:
            try:
                _bbox, kps, _sc = self._detected_faces[idx]
                eng = self._get_engine()
                vec = eng.extract_raw_arcface(self._current_orig_bgr, kps).tolist()
                self.cfg.swap.target_lock_embedding = vec
                self.cfg.swap.actor_lock_enabled = True
                self._actor_lock_chk.setChecked(True)
                self._sim_spin.setValue(max(0.20, min(0.85, float(self.prefs.default_actor_similarity_threshold))))
                self.cfg.swap.similarity_threshold = float(self._sim_spin.value())
                self._lock_status.setText(f"Locked to Face #{idx + 1}")
                self._preview_status.setText(f"Locked target actor: Face #{idx + 1}")
                save_config(self.cfg)
            except Exception as exc:
                self._preview_status.setText(f"Lock failed: {exc}")
        self._rebuild_face_chips()
        self._refresh_preview_display()
        self._schedule_live_refresh()

    # ---- Playback ----------------------------------------------------------------

    def _toggle_play(self) -> None:
        if self._cap is None or self._video_meta["total"] <= 1:
            return
        if self._playing:
            self._stop_play()
        else:
            fps = max(1.0, self._video_meta["fps"])
            self._play_timer.setInterval(max(10, int(round(1000.0 / fps))))
            self._playing = True
            self._timeline.set_playing_state(True)
            self._play_timer.start()

    def _stop_play(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self._timeline.set_playing_state(False)

    def _on_play_tick(self) -> None:
        nxt = self._timeline.current_frame() + 1
        in_f, out_f = self._timeline.export_range()
        if nxt > out_f or nxt >= self._video_meta["total"]:
            self._stop_play()
            if self.prefs.timeline_return_to_start_on_end:
                self._timeline.set_current_frame(in_f, emit=False)
                self._show_frame(in_f, use_sequential=False)
            return
        self._timeline.set_current_frame(nxt, emit=False)
        self._show_frame(nxt, use_sequential=True)

    # ---- Config & Preset helpers -------------------------------------------------

    def _apply_swap_to_ui(self, s: SwapSettings) -> None:
        idx = self._restorer_combo.findData(s.restorer_mode)
        if idx >= 0:
            self._restorer_combo.setCurrentIndex(idx)
        self._restorer_blend.setValue(s.restorer_blend)
        self._detect_interval.setValue(s.detect_interval)
        self._roi_chk.setChecked(s.roi_tracking)
        self._smooth_chk.setChecked(s.smooth_landmarks)
        self._lab_chk.setChecked(s.color_match_lab)
        self._xseg_chk.setChecked(s.use_xseg_mask)
        self._angle_chk.setChecked(s.angle_aware_blend)
        self._percept_chk.setChecked(s.perceptual_budget)
        self._trt_chk.setChecked(s.use_trt)
        self._real_chk.setChecked(s.realism_pass)
        self._relight_spin.setValue(s.relight_strength)
        self._grain_spin.setValue(s.grain_strength)
        self._sharp_chk.setChecked(s.match_sharpness)
        self._stab_chk.setChecked(s.temporal_stabilize)
        self._mask_ema_spin.setValue(s.mask_temporal_ema)
        self._flow_blend_spin.setValue(s.temporal_flow_blend)
        self._mask_top.setValue(s.mask_top)
        self._mask_bot.setValue(s.mask_bottom)
        self._mask_left.setValue(s.mask_left)
        self._mask_right.setValue(s.mask_right)
        self._mask_blur.setValue(s.mask_blur)
        self._erode_slider.setValue(int(getattr(s, "mask_erode", 0)))
        self._blur_px_slider.setValue(int(getattr(s, "mask_blur_px", s.xseg_blur)))
        self._diff_spin.setValue(s.diff_threshold)
        self._mouth_spin.setValue(s.restore_mouth)
        self._mouth_preserve_chk.setChecked(bool(getattr(s, "mouth_mask_preserve", False)))
        self._mask_overlay_btn.setChecked(bool(getattr(s, "mask_debug_overlay", False)))
        self._actor_lock_chk.setChecked(bool(getattr(s, "actor_lock_enabled", True)))
        sim_val = float(getattr(s, "actor_similarity_threshold", 0.45))
        if s.similarity_threshold > 0.0:
            sim_val = float(s.similarity_threshold)
        self._sim_spin.setValue(max(0.20, min(0.85, sim_val)))
        self._lock_status.setText("Locked" if s.target_lock_embedding else "Off (swaps largest face)")

    def _collect_swap_settings(self) -> SwapSettings:
        s = self.cfg.swap
        s.restorer_mode = self._restorer_combo.currentData()
        s.restorer_blend = float(self._restorer_blend.value())
        s.detect_interval = int(self._detect_interval.value())
        s.roi_tracking = self._roi_chk.isChecked()
        s.smooth_landmarks = self._smooth_chk.isChecked()
        s.color_match_lab = self._lab_chk.isChecked()
        s.use_xseg_mask = self._xseg_chk.isChecked()
        s.xseg_enabled = self._xseg_chk.isChecked()
        s.angle_aware_blend = self._angle_chk.isChecked()
        s.perceptual_budget = self._percept_chk.isChecked()
        s.use_trt = self._trt_chk.isChecked()
        s.realism_pass = self._real_chk.isChecked()
        s.relight_strength = float(self._relight_spin.value())
        s.grain_strength = float(self._grain_spin.value())
        s.match_sharpness = self._sharp_chk.isChecked()
        s.temporal_stabilize = self._stab_chk.isChecked()
        s.mask_temporal_ema = float(self._mask_ema_spin.value())
        s.temporal_flow_blend = float(self._flow_blend_spin.value())
        s.mask_top = float(self._mask_top.value())
        s.mask_bottom = float(self._mask_bot.value())
        s.mask_left = float(self._mask_left.value())
        s.mask_right = float(self._mask_right.value())
        s.mask_blur = float(self._mask_blur.value())
        s.mask_erode = int(self._erode_slider.value())
        s.mask_blur_px = int(self._blur_px_slider.value())
        s.diff_threshold = float(self._diff_spin.value())
        s.restore_mouth = float(self._mouth_spin.value())
        s.mouth_mask_preserve = self._mouth_preserve_chk.isChecked()
        s.mask_debug_overlay = self._mask_overlay_btn.isChecked()
        s.actor_lock_enabled = self._actor_lock_chk.isChecked()
        s.actor_similarity_threshold = float(self._sim_spin.value())
        s.similarity_threshold = float(self._sim_spin.value()) if (s.actor_lock_enabled and s.target_lock_embedding) else 0.0
        return s

    def _lock_current_face(self) -> None:
        if self._current_orig_bgr is None:
            QMessageBox.information(self, "No Frame", "Load a video frame first.")
            return
        try:
            eng = self._get_engine()
            vec = eng.lock_target_face(self._current_orig_bgr, score_thresh=self.cfg.swap.detect_score)
            self.cfg.swap.target_lock_embedding = vec
            if self._sim_spin.value() <= 0.0:
                self._sim_spin.setValue(0.40)
            self._lock_status.setText("Locked to current face")
            self._preview_status.setText("Target face locked for multi-person scenes.")
            save_config(self.cfg)
        except Exception as exc:
            QMessageBox.warning(self, "Lock Error", str(exc))

    def _clear_face_lock(self) -> None:
        self.cfg.swap.target_lock_embedding = None
        self.cfg.swap.similarity_threshold = 0.0
        self._lock_status.setText("Off (swaps largest face)")
        save_config(self.cfg)

    def _on_preset_selected(self, name: str) -> None:
        data = PRESETS.get(name)
        if not data:
            return
        self.cfg.last_preset = name
        for k, v in data.items():
            if hasattr(self.cfg.swap, k):
                setattr(self.cfg.swap, k, v)
        self._apply_swap_to_ui(self.cfg.swap)
        save_config(self.cfg)

    # ---- Engine (preview / scan only) --------------------------------------------

    def _get_engine(self, settings: SwapSettings | None = None) -> FaceSwapperEngine:
        with self._engine_lock:
            if self._engine is None:
                s = settings if settings is not None else self.cfg.swap
                self._engine = FaceSwapperEngine(
                    use_trt=s.use_trt,
                    vram_budget_mb=s.vram_budget_mb,
                    execution_provider=s.execution_provider,
                )
            return self._engine

    def _free_preview_vram(self) -> None:
        with self._engine_lock:
            if self._engine is not None:
                self._engine.models.unload_all()
        used, tot = get_vram_usage_mb()
        self._vram_lbl.setText(f"VRAM: {used} / {tot} MB")
        self._preview_status.setText("Preview VRAM freed.")

    # ---- Inputs ------------------------------------------------------------------

    def _pick_faces(self) -> None:
        start = os.path.dirname(self.cfg.last_source_face) if self.cfg.last_source_face else str(Path.home())
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose Source Face Photo(s) — multi-select for Face Atlas", start, "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if paths:
            self._load_source_faces(paths)

    def _load_source_faces(self, paths: list[str]) -> None:
        self.cfg.last_source_faces = list(paths)
        self.cfg.last_source_face = paths[0]
        save_config(self.cfg)
        self._face_info.setText(f"Loading {len(paths)} photo(s)…")

        def _work():
            try:
                eng = self._get_engine()
                atlas, hits = eng.build_face_atlas(paths)
                self._source_atlas = atlas
                self._face_ready.emit(atlas.primary_thumb(), f"Atlas: {atlas.summary()}\n({hits}/{len(atlas)} cached)")
            except Exception as exc:
                self._face_ready.emit(None, f"Error: {exc}")

        threading.Thread(target=_work, daemon=True).start()

    def _on_face_ready(self, thumb, msg: str) -> None:
        self._face_info.setText(msg)
        if thumb is not None:
            self._face_thumb_lbl.setPixmap(_bgr_to_pixmap(thumb, 220, 125))
        used, tot = get_vram_usage_mb()
        if tot:
            self._vram_lbl.setText(f"VRAM: {used} / {tot} MB")

    def _pick_video(self) -> None:
        start = os.path.dirname(self.cfg.last_target_video) if self.cfg.last_target_video else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Choose Target Video", start, "Videos (*.mp4 *.mkv *.mov *.avi *.webm)")
        if path:
            self._load_target_video(path)

    def _load_target_video(self, path: str) -> None:
        self._stop_play()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "Video Error", f"Could not open video:\n{path}")
            return
        if self._cap is not None:
            self._cap.release()
        self._cap = cap
        self._last_scan = None
        self.cfg.last_target_video = path
        save_config(self.cfg)

        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._video_meta = {"width": w, "height": h, "fps": fps, "total": total}
        self._preview_lbl.set_video_size(w, h)
        self._vid_name.setText(Path(path).name)
        self._vid_meta_lbl.setText(f"{w}×{h}  •  {fps:.2f} FPS  •  {total} frames  •  {total / fps:.1f}s")
        self._timeline.set_video_info(total, fps)
        self._detected_faces = []
        self._selected_face_idx = -1
        self._rebuild_face_chips()
        self._show_frame(0)

    def _on_timeline_seek(self, frame_idx: int) -> None:
        if self._playing:
            self._stop_play()
        self._show_frame(frame_idx)

    def _show_frame(self, frame_idx: int, *, use_sequential: bool = False) -> None:
        if self._cap is None:
            return
        if not use_sequential:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self._cap.read()
        if not ok:
            return
        self._current_orig_bgr = frame
        if self._live_swap_on and self._source_atlas is not None:
            self._queue_current_frame_live_swap(force_full_detect=not use_sequential)
        else:
            self._current_swap_bgr = None
            self._current_stages = {}
            self._refresh_preview_display()

    def _on_stage_selected(self, stage_key: str) -> None:
        self._active_stage = stage_key
        self._refresh_preview_display()

    def _refresh_preview_display(self) -> None:
        if self._minimized_paused or self._current_orig_bgr is None:
            return
        stage_img = self._current_stages.get(self._active_stage) if self._current_stages else None
        if stage_img is not None and self._active_stage != "final":
            img = stage_img.copy()
        elif self._current_swap_bgr is None:
            img = self._current_orig_bgr.copy()
        elif self._compare_chk.isChecked():
            h, w = self._current_orig_bgr.shape[:2]
            mid = w // 2
            img = self._current_orig_bgr.copy()
            img[:, mid:] = self._current_swap_bgr[:, mid:]
            cv2.line(img, (mid, 0), (mid, h), (47, 125, 246), 2)
        else:
            img = self._current_swap_bgr.copy()

        # Draw interactive numbered bounding boxes when Detect Faces has results
        if self._detected_faces and (self._active_stage == "final" or self._current_swap_bgr is None):
            for i, (bbox, _kps, sc) in enumerate(self._detected_faces):
                x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
                fw = max(0, x2 - x1)
                color = (80, 220, 120) if i == self._selected_face_idx else (240, 210, 60)
                thick = 3 if i == self._selected_face_idx else 2
                cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
                label = f"#{i + 1} • {fw}px • {sc:.2f}"
                cv2.putText(img, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        self._preview_lbl.setPixmap(
            _bgr_to_pixmap(img, max(460, self._preview_lbl.width() - 8), max(300, self._preview_lbl.height() - 8))
        )

    def _preview_swap_current(self) -> None:
        if self._current_orig_bgr is None or self._source_atlas is None:
            QMessageBox.information(self, "Ready Check", "Select Source Face photo(s) and a Target Video first.")
            return
        self._stop_play()
        self._test_swap_btn.setEnabled(False)
        self._preview_status.setText("Swapping preview frame…")
        frame = self._current_orig_bgr.copy()
        atlas = self._source_atlas
        settings = copy.deepcopy(self._collect_swap_settings())
        save_config(self.cfg)

        def _work():
            try:
                eng = self._get_engine(settings)
                out, meta = eng.swap_frame(frame, atlas, settings, force_full_detect=True, capture_stages=True)
                msg = (
                    f"face={meta['face_px']}px • {meta['restorer']} • yaw={meta.get('target_yaw', 0):+.2f}"
                    if meta["found"]
                    else "No face detected in this frame."
                )
                self._preview_ready.emit(out, meta, msg)
            except Exception as exc:
                self._preview_ready.emit(None, {}, f"Preview error: {exc}")

        threading.Thread(target=_work, daemon=True).start()

    def _on_preview_ready(self, out_bgr, meta: dict, msg: str) -> None:
        self._test_swap_btn.setEnabled(True)
        self._preview_status.setText(msg)
        if out_bgr is not None:
            self._current_swap_bgr = out_bgr
            self._current_stages = meta.get("stages", {})
            self._active_stage = "final"
            self._pipe_strip.set_active_stage("final")
            if "timings_ms" in meta:
                self._pipe_strip.update_timings(meta["timings_ms"])
            if "backends" in meta:
                self._backend_lbl.setText(meta["backends"])
            self._refresh_preview_display()
        self._update_vram_label()

    # ---- Smart Scan & Contact Sheet ----------------------------------------------

    def _start_scan_and_sheet(self) -> None:
        if not self.cfg.last_target_video or not os.path.isfile(self.cfg.last_target_video):
            QMessageBox.information(self, "Missing Video", "Select a Target Video first.")
            return
        if self._source_atlas is None:
            QMessageBox.information(self, "Missing Face", "Select Source Face photo(s) first.")
            return
        self._stop_play()
        self._scan_btn.setEnabled(False)
        video_path = self.cfg.last_target_video
        score = self.cfg.swap.detect_score

        def _work():
            try:
                eng = self._get_engine()
                report = scan_video(
                    eng, video_path, num_samples=48, detect_score=score,
                    progress_cb=lambda d, t: self._scan_progress.emit(d, t),
                    prefs=self.prefs,
                )
                c = report.counts
                msg = f"Scan done: {c['green']} green / {c['yellow']} yellow / {c['red']} red"
                self._scan_done.emit(report, msg)
            except Exception as exc:
                self._scan_done.emit(None, f"Scan error: {exc}")

        threading.Thread(target=_work, daemon=True).start()

    def _on_scan_done(self, report: ScanReport | None, msg: str) -> None:
        self._scan_btn.setEnabled(True)
        self._preview_status.setText(msg)
        if report is None:
            return
        self._last_scan = report
        self._timeline.set_confidence_samples([(s.frame, s.status) for s in report.samples])
        if report.keyframes and self._source_atlas is not None:
            dlg = ContactSheetDialog(
                keyframes=report.keyframes,
                engine=self._get_engine(),
                atlas=self._source_atlas,
                settings=self._collect_swap_settings(),
                parent=self,
            )
            if dlg.exec() == ContactSheetDialog.Accepted:
                self.cfg.swap = dlg.updated_settings()
                self._apply_swap_to_ui(self.cfg.swap)
                save_config(self.cfg)
                self._preview_status.setText("Applied Contact Sheet settings!")

    # ---- Export ------------------------------------------------------------------

    def _open_export_dialog(self) -> None:
        faces = [f for f in self.cfg.last_source_faces if os.path.isfile(f)]
        if not faces:
            QMessageBox.information(self, "Missing Face", "Select Source Face photo(s) first.")
            return
        if not self.cfg.last_target_video or not os.path.isfile(self.cfg.last_target_video):
            QMessageBox.information(self, "Missing Video", "Select a Target Video first.")
            return

        self._stop_play()
        if not self.cfg.export.output_dir:
            self.cfg.export.output_dir = str(DEFAULT_OUTPUT_DIR)

        in_f, out_f = self._timeline.export_range()
        dlg = ExportDialog(
            video_path=self.cfg.last_target_video,
            width=self._video_meta["width"],
            height=self._video_meta["height"],
            fps=self._video_meta["fps"],
            total_frames=self._video_meta["total"],
            in_frame=in_f,
            out_frame=out_f,
            defaults=self.cfg.export,
            execution_provider=self.cfg.swap.execution_provider,
            parent=self,
        )
        if dlg.exec() != ExportDialog.Accepted:
            return

        out_path, exp_cfg = dlg.result_settings()
        swap_cfg = self._collect_swap_settings()
        # Clear any old debug overlay on export so final video never contains green tint
        swap_cfg.mask_debug_overlay = False
        swap_cfg.execution_provider = dlg.selected_execution_provider()
        self.cfg.export = exp_cfg
        save_config(self.cfg)

        self._free_preview_vram()
        self._queue.enqueue(
            source_face=faces,
            target_video=self.cfg.last_target_video,
            output_path=out_path,
            swap_cfg=swap_cfg,
            exp_cfg=exp_cfg,
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_preview_display()

    def closeEvent(self, event) -> None:
        self._stop_play()
        save_config(self.cfg)
        self._queue.shutdown()
        if self._cap is not None:
            self._cap.release()
        super().closeEvent(event)
