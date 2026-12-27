"""Premiere Pro-inspired dark Preferences Dialog for FaceSwapPro."""

from __future__ import annotations

import copy
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.cache_manager import (
    clear_media_cache,
    format_bytes,
    get_cache_usage_bytes,
    is_safe_media_cache_dir,
)
from core.preferences import Preferences, reset_preferences
from core.video_exporter import get_gpu_adapter_name, probe_hw_decoders, probe_nvenc_caps


def _status_badge(available: bool) -> QLabel:
    lbl = QLabel("Available" if available else "Not Detected")
    if available:
        lbl.setStyleSheet(
            "background:#1b3324; color:#34c759; border:1px solid #2d5c3e; "
            "border-radius:8px; padding:1px 8px; font-size:10px; font-weight:bold;"
        )
    else:
        lbl.setStyleSheet(
            "background:#352222; color:#ff6b6b; border:1px solid #5e3434; "
            "border-radius:8px; padding:1px 8px; font-size:10px; font-weight:bold;"
        )
    return lbl


class PreferencesDialog(QDialog):
    """Dark Premiere-style Preferences dialog with left sidebar & stacked pages."""

    def __init__(self, prefs: Preferences, parent: QWidget | None = None, *, probe_hw: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(740, 500)
        self.setMinimumSize(660, 440)
        self._prefs = copy.deepcopy(prefs)

        if probe_hw:
            self._dec_caps = probe_hw_decoders()
            self._enc_caps = probe_nvenc_caps()
            self._gpu_name = get_gpu_adapter_name()
        else:
            self._dec_caps = {"h264_qsv": False, "hevc_qsv": False, "h264_cuvid": False, "hevc_cuvid": False}
            self._enc_caps = {"nvenc_h264": False, "nvenc_hevc": False}
            self._gpu_name = "Unknown"

        self._build_ui()
        self._load_to_widgets(self._prefs)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 10)
        root.setSpacing(10)

        body = QHBoxLayout()
        body.setSpacing(12)

        # Left category sidebar
        self._sidebar = QListWidget()
        self._sidebar.setObjectName("prefsSidebar")
        self._sidebar.setFixedWidth(180)
        for name in ("Media", "Media Cache", "Timeline", "AI & Masking Defaults"):
            self._sidebar.addItem(name)
        body.addWidget(self._sidebar)

        # Right stacked panels
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_media_page())
        self._stack.addWidget(self._build_cache_page())
        self._stack.addWidget(self._build_timeline_page())
        self._stack.addWidget(self._build_ai_page())
        body.addWidget(self._stack, stretch=1)

        self._sidebar.currentRowChanged.connect(self._stack.setCurrentIndex)
        self._sidebar.setCurrentRow(0)

        root.addLayout(body, stretch=1)

        # Bottom buttons: Reset... | stretch | OK | Cancel
        btn_row = QHBoxLayout()
        reset_btn = QPushButton("Reset…")
        reset_btn.clicked.connect(self._on_reset)
        ok_btn = QPushButton("OK")
        ok_btn.setObjectName("primaryBtn")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self._on_accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(reset_btn)
        btn_row.addStretch()
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        root.addLayout(btn_row)

    # ---- Page 1: Media ---------------------------------------------------------

    def _build_media_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(10)

        title = QLabel("Media")
        title.setStyleSheet("font-size:16px; font-weight:bold; color:#e6e8ec;")
        lay.addWidget(title)

        hw_box = QGroupBox("Hardware Acceleration")
        hl = QVBoxLayout(hw_box)
        hl.setSpacing(8)

        self._hw_dec_chk = QCheckBox("H.264/HEVC Hardware accelerated decoding")
        self._hw_dec_chk.toggled.connect(self._sync_hw_children)
        hl.addWidget(self._hw_dec_chk)

        qsv_row = QHBoxLayout()
        qsv_row.setContentsMargins(24, 0, 0, 0)
        self._qsv_chk = QCheckBox("Intel (Quick Sync) — preferred to save RTX VRAM")
        qsv_avail = bool(self._dec_caps.get("h264_qsv") or self._dec_caps.get("hevc_qsv"))
        qsv_row.addWidget(self._qsv_chk)
        qsv_row.addStretch()
        qsv_row.addWidget(_status_badge(qsv_avail))
        hl.addLayout(qsv_row)

        nvdec_row = QHBoxLayout()
        nvdec_row.setContentsMargins(24, 0, 0, 0)
        self._nvdec_chk = QCheckBox("NVIDIA (NVDEC) — fallback decoder")
        nvdec_avail = bool(self._dec_caps.get("h264_cuvid") or self._dec_caps.get("hevc_cuvid"))
        nvdec_row.addWidget(self._nvdec_chk)
        nvdec_row.addStretch()
        nvdec_row.addWidget(_status_badge(nvdec_avail))
        hl.addLayout(nvdec_row)

        enc_row = QHBoxLayout()
        self._nvenc_chk = QCheckBox("H.264/HEVC Hardware accelerated encoding (NVENC)")
        nvenc_avail = bool(self._enc_caps.get("nvenc_h264") or self._enc_caps.get("nvenc_hevc"))
        enc_row.addWidget(self._nvenc_chk)
        enc_row.addStretch()
        enc_row.addWidget(_status_badge(nvenc_avail))
        hl.addLayout(enc_row)

        gpu_lbl = QLabel(f"Detected GPU Adapter: {self._gpu_name}")
        gpu_lbl.setStyleSheet("color:#9aa3b2; font-size:11px; padding-top:4px;")
        hl.addWidget(gpu_lbl)
        lay.addWidget(hw_box)

        tc_box = QGroupBox("Timecode")
        tf = QFormLayout(tc_box)
        self._tc_combo = QComboBox()
        self._tc_combo.addItem("HH:MM:SS:FF (SMPTE)", "smpte")
        self._tc_combo.addItem("Frames", "frames")
        tf.addRow("Timecode Display:", self._tc_combo)
        lay.addWidget(tc_box)
        lay.addStretch()
        return page

    def _sync_hw_children(self, enabled: bool) -> None:
        self._qsv_chk.setEnabled(enabled)
        self._nvdec_chk.setEnabled(enabled)

    # ---- Page 2: Media Cache ---------------------------------------------------

    def _build_cache_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(10)

        title = QLabel("Media Cache")
        title.setStyleSheet("font-size:16px; font-weight:bold; color:#e6e8ec;")
        lay.addWidget(title)

        loc_box = QGroupBox("Media Cache Files")
        ll = QVBoxLayout(loc_box)
        ll.setSpacing(8)

        note = QLabel(
            "Portable storage for temp export chunks, thumbnails, and preview cache only. "
            "TensorRT caches (cache/trt) and models/ are NEVER deleted."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#9aa3b2; font-size:11px;")
        ll.addWidget(note)

        path_row = QHBoxLayout()
        self._cache_dir_edit = QLineEdit()
        self._cache_dir_edit.editingFinished.connect(self._refresh_cache_usage)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._browse_cache_dir)
        path_row.addWidget(self._cache_dir_edit, stretch=1)
        path_row.addWidget(browse_btn)
        ll.addLayout(path_row)

        use_row = QHBoxLayout()
        self._cache_usage_lbl = QLabel("Used: 0 B")
        self._cache_usage_lbl.setStyleSheet("color:#9ec5fe; font-family:Consolas; font-size:12px;")
        del_btn = QPushButton("Delete Cache…")
        del_btn.setObjectName("dangerBtn")
        del_btn.clicked.connect(self._on_delete_cache)
        use_row.addWidget(self._cache_usage_lbl)
        use_row.addStretch()
        use_row.addWidget(del_btn)
        ll.addLayout(use_row)
        lay.addWidget(loc_box)

        pol_box = QGroupBox("Media Cache Management")
        pl = QVBoxLayout(pol_box)
        pl.setSpacing(8)

        self._pol_group = QButtonGroup(self)
        self._pol_none = QRadioButton("Do not delete cache files automatically")
        self._pol_age = QRadioButton("Automatically delete cache files older than:")
        self._pol_size = QRadioButton("Automatically delete oldest cache files when cache exceeds:")
        self._pol_group.addButton(self._pol_none)
        self._pol_group.addButton(self._pol_age)
        self._pol_group.addButton(self._pol_size)

        pl.addWidget(self._pol_none)

        age_row = QHBoxLayout()
        age_row.addWidget(self._pol_age)
        self._age_spin = QSpinBox()
        self._age_spin.setRange(1, 365)
        self._age_spin.setSuffix(" days")
        age_row.addWidget(self._age_spin)
        age_row.addStretch()
        pl.addLayout(age_row)

        size_row = QHBoxLayout()
        size_row.addWidget(self._pol_size)
        self._size_spin = QDoubleSpinBox()
        self._size_spin.setRange(0.1, 100.0)
        self._size_spin.setSingleStep(0.5)
        self._size_spin.setDecimals(1)
        self._size_spin.setSuffix(" GB")
        size_row.addWidget(self._size_spin)
        size_row.addStretch()
        pl.addLayout(size_row)

        self._pol_none.toggled.connect(self._sync_policy_spins)
        self._pol_age.toggled.connect(self._sync_policy_spins)
        self._pol_size.toggled.connect(self._sync_policy_spins)

        lay.addWidget(pol_box)
        lay.addStretch()
        return page

    def _sync_policy_spins(self) -> None:
        self._age_spin.setEnabled(self._pol_age.isChecked())
        self._size_spin.setEnabled(self._pol_size.isChecked())

    def _browse_cache_dir(self) -> None:
        cur = self._cache_dir_edit.text().strip() or str(Path.home())
        picked = QFileDialog.getExistingDirectory(self, "Choose Media Cache Folder", cur)
        if picked:
            if not is_safe_media_cache_dir(picked):
                QMessageBox.warning(
                    self,
                    "Protected Folder",
                    "Please choose a dedicated temp folder (never models/, cache/trt/, or the app root).",
                )
                return
            self._cache_dir_edit.setText(picked)
            self._refresh_cache_usage()

    def _refresh_cache_usage(self) -> None:
        cdir = self._cache_dir_edit.text().strip()
        used = get_cache_usage_bytes(cdir) if cdir else 0
        self._cache_usage_lbl.setText(f"Used: {format_bytes(used)}")

    def _on_delete_cache(self) -> None:
        cdir = self._cache_dir_edit.text().strip()
        if not cdir or not is_safe_media_cache_dir(cdir):
            QMessageBox.warning(self, "Protected Folder", f"Cannot clear protected or invalid path:\n{cdir}")
            return
        used = format_bytes(get_cache_usage_bytes(cdir))
        reply = QMessageBox.question(
            self,
            "Delete Media Cache",
            f"Delete all temporary media cache files ({used}) in:\n{cdir}\n\n"
            "Note: TensorRT engine caches (cache/trt) and models/ are preserved.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        try:
            count, freed = clear_media_cache(cdir)
            self._refresh_cache_usage()
            QMessageBox.information(
                self, "Cache Cleared", f"Deleted {count} file(s) and freed {format_bytes(freed)}."
            )
        except Exception as exc:
            QMessageBox.warning(self, "Cache Error", str(exc))

    # ---- Page 3: Timeline ------------------------------------------------------

    def _build_timeline_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(10)

        title = QLabel("Timeline")
        title.setStyleSheet("font-size:16px; font-weight:bold; color:#e6e8ec;")
        lay.addWidget(title)

        box = QGroupBox("Timeline Behavior")
        form = QFormLayout(box)
        form.setSpacing(10)

        self._autoscroll_combo = QComboBox()
        self._autoscroll_combo.addItem("Page Scroll", "page")
        self._autoscroll_combo.addItem("Smooth Scroll", "smooth")
        self._autoscroll_combo.addItem("Off (No Scroll)", "off")
        form.addRow("Timeline Playback Auto-Scrolling:", self._autoscroll_combo)

        self._wheel_combo = QComboBox()
        self._wheel_combo.addItem("Horizontal Scroll", True)
        self._wheel_combo.addItem("Vertical Scroll", False)
        form.addRow("Timeline Mouse Scrolling:", self._wheel_combo)

        self._snap_chk = QCheckBox("Snap playhead to markers and In/Out points")
        self._return_start_chk = QCheckBox("At playback end, return to beginning")
        self._play_after_chk = QCheckBox("Play after rendering previews")
        form.addRow("", self._snap_chk)
        form.addRow("", self._return_start_chk)
        form.addRow("", self._play_after_chk)

        lay.addWidget(box)
        lay.addStretch()
        return page

    # ---- Page 4: AI & Masking Defaults -----------------------------------------

    def _build_ai_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(10)

        title = QLabel("AI & Masking Defaults")
        title.setStyleSheet("font-size:16px; font-weight:bold; color:#e6e8ec;")
        lay.addWidget(title)

        box = QGroupBox("Defaults for New Sessions")
        form = QFormLayout(box)
        form.setSpacing(10)

        self._def_actor_lock_chk = QCheckBox("Enable Actor / Identity Lock by default")
        form.addRow("", self._def_actor_lock_chk)

        self._def_actor_sim = QDoubleSpinBox()
        self._def_actor_sim.setRange(0.20, 0.85)
        self._def_actor_sim.setSingleStep(0.05)
        self._def_actor_sim.setDecimals(2)
        form.addRow("Actor Lock Similarity Threshold:", self._def_actor_sim)

        self._def_xseg_chk = QCheckBox("Enable DFL XSeg occlusion mask by default")
        form.addRow("", self._def_xseg_chk)

        self._def_erode_spin = QSpinBox()
        self._def_erode_spin.setRange(-20, 20)
        self._def_erode_spin.setSuffix(" px")
        form.addRow("Default Mask Erode (- dilate / + erode):", self._def_erode_spin)

        self._def_blur_spin = QSpinBox()
        self._def_blur_spin.setRange(0, 40)
        self._def_blur_spin.setSuffix(" px")
        form.addRow("Default Mask Blur:", self._def_blur_spin)

        self._def_mouth_chk = QCheckBox("Preserve inner mouth / teeth mask by default")
        form.addRow("", self._def_mouth_chk)

        self._diag_chk = QCheckBox("Show GPU / Decoder startup diagnostics in logs")
        form.addRow("", self._diag_chk)

        lay.addWidget(box)
        lay.addStretch()
        return page

    # ---- Data binding ----------------------------------------------------------

    def _load_to_widgets(self, p: Preferences) -> None:
        self._hw_dec_chk.setChecked(p.hw_decode_enabled)
        self._qsv_chk.setChecked(p.hw_decode_intel_qsv)
        self._nvdec_chk.setChecked(p.hw_decode_nvidia_nvdec)
        self._sync_hw_children(p.hw_decode_enabled)
        self._nvenc_chk.setChecked(p.hw_encode_nvenc)
        idx = self._tc_combo.findData(p.timecode_mode)
        self._tc_combo.setCurrentIndex(max(0, idx))

        self._cache_dir_edit.setText(p.cache_dir)
        pol = p.normalized_policy()
        self._pol_none.setChecked(pol == "none")
        self._pol_age.setChecked(pol == "max_age_days")
        self._pol_size.setChecked(pol == "max_size_gb")
        self._age_spin.setValue(p.cache_max_age_days)
        self._size_spin.setValue(p.cache_max_size_gb)
        self._sync_policy_spins()
        self._refresh_cache_usage()

        idx = self._autoscroll_combo.findData(p.timeline_auto_scroll)
        self._autoscroll_combo.setCurrentIndex(max(0, idx))
        idx = self._wheel_combo.findData(p.timeline_mouse_wheel_horizontal)
        self._wheel_combo.setCurrentIndex(max(0, idx))
        self._snap_chk.setChecked(p.timeline_snap_playhead)
        self._return_start_chk.setChecked(p.timeline_return_to_start_on_end)
        self._play_after_chk.setChecked(p.timeline_play_after_preview_render)

        self._def_actor_lock_chk.setChecked(p.default_actor_lock_enabled)
        self._def_actor_sim.setValue(p.default_actor_similarity_threshold)
        self._def_xseg_chk.setChecked(p.default_xseg_enabled)
        self._def_erode_spin.setValue(p.default_mask_erode)
        self._def_blur_spin.setValue(p.default_mask_blur)
        self._def_mouth_chk.setChecked(p.default_mouth_mask_preserve)
        self._diag_chk.setChecked(p.show_startup_diagnostics)

    def _collect_from_widgets(self) -> Preferences:
        pol = "none"
        if self._pol_age.isChecked():
            pol = "max_age_days"
        elif self._pol_size.isChecked():
            pol = "max_size_gb"
        return Preferences(
            hw_decode_enabled=self._hw_dec_chk.isChecked(),
            hw_decode_intel_qsv=self._qsv_chk.isChecked(),
            hw_decode_nvidia_nvdec=self._nvdec_chk.isChecked(),
            hw_encode_nvenc=self._nvenc_chk.isChecked(),
            timecode_mode=str(self._tc_combo.currentData() or "smpte"),
            cache_dir=self._cache_dir_edit.text().strip() or self._prefs.cache_dir,
            cache_policy=pol,
            cache_max_age_days=int(self._age_spin.value()),
            cache_max_size_gb=float(self._size_spin.value()),
            timeline_auto_scroll=str(self._autoscroll_combo.currentData() or "page"),
            timeline_mouse_wheel_horizontal=bool(self._wheel_combo.currentData()),
            timeline_snap_playhead=self._snap_chk.isChecked(),
            timeline_return_to_start_on_end=self._return_start_chk.isChecked(),
            timeline_play_after_preview_render=self._play_after_chk.isChecked(),
            default_actor_lock_enabled=self._def_actor_lock_chk.isChecked(),
            default_actor_similarity_threshold=float(self._def_actor_sim.value()),
            default_xseg_enabled=self._def_xseg_chk.isChecked(),
            default_mask_erode=int(self._def_erode_spin.value()),
            default_mask_blur=int(self._def_blur_spin.value()),
            default_mouth_mask_preserve=self._def_mouth_chk.isChecked(),
            show_startup_diagnostics=self._diag_chk.isChecked(),
        )

    def _on_reset(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset Preferences",
            "Reset all preferences to default values?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self._prefs = Preferences()
            self._load_to_widgets(self._prefs)

    def _on_accept(self) -> None:
        cdir = self._cache_dir_edit.text().strip()
        if not cdir or not is_safe_media_cache_dir(cdir):
            QMessageBox.warning(
                self,
                "Invalid Cache Folder",
                "Media cache folder must be a dedicated temporary folder (never models/, cache/trt/, or app root).",
            )
            return
        self._prefs = self._collect_from_widgets()
        self.accept()

    def result_preferences(self) -> Preferences:
        return copy.deepcopy(self._prefs)
