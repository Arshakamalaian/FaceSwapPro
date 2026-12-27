"""Premiere-style interactive timeline widget with zoom/pan, render bar & redraw discipline.

Features:
- Prominent blue monospace timecode readout (SMPTE HH:MM:SS:FF or Frames mode)
- Confidence / Status Bar directly ABOVE the video clip bar (Premiere render-bar style):
    green (#34C759) = locked face swapped cleanly
    yellow (#FFCC00) = borderline similarity / occlusion warning
    red (#FF453A) = no face / tracking drop
- Visible In -> Out work-area bracket with draggable handles and snap-to-marker/In/Out
- Bottom horizontal zoom scrollbar (drag ends to zoom in/out, drag center to pan)
- Compact transport bar: { Set In, } Set Out, |< Start, < Step Back, Play/Pause, > Step Forward, >| End
- craft-launcher redraw discipline: _last_hover_key prevents wasted repaints in mouseMoveEvent
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


def format_timecode(frame: int, fps: float, mode: str = "smpte") -> str:
    if mode == "frames":
        return f"F {max(0, int(frame)):06d}"
    fps = fps if fps and fps > 0 else 30.0
    total_sec = max(0.0, frame / fps)
    whole = int(total_sec)
    ff = int(round((total_sec - whole) * fps))
    if ff >= int(round(fps)):
        ff = 0
        whole += 1
    m, s = divmod(whole, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def format_short_duration(frames: int, fps: float) -> str:
    fps = fps if fps and fps > 0 else 30.0
    sec = max(0.0, frames / fps)
    m, s = divmod(sec, 60)
    if m >= 1:
        return f"{int(m):02d}:{s:04.1f}"
    return f"{s:.1f}s"


def _status_color(status: str) -> QColor:
    s = status.lower()
    if s in ("green", "locked"):
        return QColor("#34C759")
    if s in ("yellow", "borderline"):
        return QColor("#FFCC00")
    return QColor("#FF453A")


class _TimelineZoomBar(QWidget):
    """Premiere-style bottom horizontal zoom/pan scrollbar."""

    range_changed = Signal(float, float)  # (view_start_norm, view_end_norm)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(16)
        self.setMouseTracking(True)
        self._v0 = 0.0
        self._v1 = 1.0
        self._drag_mode: str | None = None  # "left" | "right" | "pan"
        self._drag_x = 0.0
        self._drag_v0 = 0.0
        self._drag_v1 = 1.0
        self._last_hover_key: tuple | None = None
        self._pad = 10.0

    def set_view(self, v0: float, v1: float) -> None:
        v0 = max(0.0, min(0.95, float(v0)))
        v1 = max(v0 + 0.02, min(1.0, float(v1)))
        if abs(v0 - self._v0) > 1e-4 or abs(v1 - self._v1) > 1e-4:
            self._v0 = v0
            self._v1 = v1
            self.update()

    def _thumb_rect(self) -> QRectF:
        usable = max(10.0, self.width() - 2 * self._pad)
        x0 = self._pad + self._v0 * usable
        x1 = self._pad + self._v1 * usable
        return QRectF(x0, 2.0, max(16.0, x1 - x0), self.height() - 4.0)

    def _hit_zone(self, x: float) -> str | None:
        tr = self._thumb_rect()
        if abs(x - tr.left()) <= 8.0:
            return "left"
        if abs(x - tr.right()) <= 8.0:
            return "right"
        if tr.left() < x < tr.right():
            return "pan"
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            x = event.position().x()
            self._drag_mode = self._hit_zone(x)
            self._drag_x = x
            self._drag_v0 = self._v0
            self._drag_v1 = self._v1

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        if self._drag_mode is not None:
            usable = max(10.0, self.width() - 2 * self._pad)
            delta = (x - self._drag_x) / usable
            v0, v1 = self._drag_v0, self._drag_v1
            if self._drag_mode == "pan":
                span = v1 - v0
                nv0 = max(0.0, min(1.0 - span, v0 + delta))
                nv1 = nv0 + span
            elif self._drag_mode == "left":
                nv0 = max(0.0, min(v1 - 0.04, v0 + delta))
                nv1 = v1
            else:
                nv0 = v0
                nv1 = max(v0 + 0.04, min(1.0, v1 + delta))
            if abs(nv0 - self._v0) > 1e-4 or abs(nv1 - self._v1) > 1e-4:
                self._v0, self._v1 = nv0, nv1
                self.update()
                self.range_changed.emit(self._v0, self._v1)
            return

        zone = self._hit_zone(x)
        hover_key = (zone,)
        if hover_key == self._last_hover_key:
            return
        self._last_hover_key = hover_key
        if zone in ("left", "right"):
            self.setCursor(Qt.SizeHorCursor)
        elif zone == "pan":
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_mode = None

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#121419"))
        track = QRectF(self._pad, 4.0, max(10.0, self.width() - 2 * self._pad), self.height() - 8.0)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#20242d"))
        p.drawRoundedRect(track, 4, 4)

        tr = self._thumb_rect()
        p.setBrush(QColor("#363d4d") if not self._last_hover_key or self._last_hover_key == (None,) else QColor("#455066"))
        p.drawRoundedRect(tr, 4, 4)

        # Left/right zoom grip dots
        p.setBrush(QColor("#8ab4f8"))
        p.drawEllipse(QPointF(tr.left() + 5.0, tr.center().y()), 2.5, 2.5)
        p.drawEllipse(QPointF(tr.right() - 5.0, tr.center().y()), 2.5, 2.5)


class _TimelineCanvas(QWidget):
    """Custom-painted scrubber bar with render bar above clip, In/Out handles, markers & zoom."""

    seek_requested = Signal(int)
    range_dragged = Signal(int, int)
    view_changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(74)
        self.setMouseTracking(True)
        self._total_frames = 1
        self._fps = 30.0
        self._current = 0
        self._in_frame = 0
        self._out_frame = 0
        self._view_start = 0.0
        self._view_end = 1.0
        self._confidence_samples: list[tuple[int, str]] = []
        self._markers: list[int] = []
        self._snap_enabled = True
        self._wheel_horizontal = True
        self._drag_mode: str | None = None  # "playhead" | "in" | "out"
        self._last_hover_key: tuple | None = None
        self._hover_zone: str | None = None
        self._pad_x = 12
        self.repaint_count = 0  # exposed for smoke/perf verification

    def set_confidence_samples(self, samples: list[tuple[int, str]]) -> None:
        self._confidence_samples = list(samples)
        self.update()

    def set_markers(self, markers: list[int]) -> None:
        self._markers = sorted(set(int(m) for m in markers if 0 <= m < self._total_frames))
        self.update()

    def set_behavior(self, *, snap_enabled: bool, wheel_horizontal: bool) -> None:
        self._snap_enabled = bool(snap_enabled)
        self._wheel_horizontal = bool(wheel_horizontal)

    def set_view(self, v0: float, v1: float) -> None:
        v0 = max(0.0, min(0.95, float(v0)))
        v1 = max(v0 + 0.02, min(1.0, float(v1)))
        if abs(v0 - self._view_start) > 1e-4 or abs(v1 - self._view_end) > 1e-4:
            self._view_start = v0
            self._view_end = v1
            self.update()

    def ensure_frame_visible(self, frame: int, mode: str = "page") -> None:
        if mode == "off" or self._total_frames <= 1:
            return
        span = self._view_end - self._view_start
        if span >= 0.999:
            return
        pos = frame / float(self._total_frames - 1)
        if mode == "smooth":
            nv0 = max(0.0, min(1.0 - span, pos - span * 0.5))
            if abs(nv0 - self._view_start) > 1e-4:
                self._view_start, self._view_end = nv0, nv0 + span
                self.view_changed.emit(self._view_start, self._view_end)
                self.update()
        elif pos < self._view_start or pos > self._view_end:
            nv0 = max(0.0, min(1.0 - span, pos - span * 0.1))
            self._view_start, self._view_end = nv0, nv0 + span
            self.view_changed.emit(self._view_start, self._view_end)
            self.update()

    def set_video_info(self, total_frames: int, fps: float) -> None:
        self._total_frames = max(1, int(total_frames))
        self._fps = float(fps) if fps > 0 else 30.0
        self._current = max(0, min(self._total_frames - 1, self._current))
        self._in_frame = 0
        self._out_frame = self._total_frames - 1
        self._view_start = 0.0
        self._view_end = 1.0
        self._confidence_samples = []
        self._markers = []
        self.update()

    def set_current(self, frame: int) -> None:
        f = max(0, min(self._total_frames - 1, int(frame)))
        if f != self._current:
            self._current = f
            self.update()

    def set_range(self, in_frame: int, out_frame: int) -> None:
        ni = max(0, min(self._total_frames - 1, int(in_frame)))
        no = max(ni, min(self._total_frames - 1, int(out_frame)))
        if ni != self._in_frame or no != self._out_frame:
            self._in_frame = ni
            self._out_frame = no
            self.update()

    def _frame_to_x(self, frame: int) -> float:
        usable = max(1.0, self.width() - 2 * self._pad_x)
        if self._total_frames <= 1:
            return float(self._pad_x)
        norm = frame / float(self._total_frames - 1)
        span = max(1e-4, self._view_end - self._view_start)
        return self._pad_x + ((norm - self._view_start) / span) * usable

    def _x_to_frame(self, x: float) -> int:
        usable = max(1.0, self.width() - 2 * self._pad_x)
        rel = max(0.0, min(1.0, (x - self._pad_x) / usable))
        norm = self._view_start + rel * (self._view_end - self._view_start)
        norm = max(0.0, min(1.0, norm))
        return int(round(norm * max(0, self._total_frames - 1)))

    def _snap_frame(self, frame: int, *, include_range: bool = True) -> int:
        if not self._snap_enabled or self._total_frames <= 1:
            return frame
        targets = list(self._markers)
        if include_range:
            targets.extend([self._in_frame, self._out_frame])
        fx = self._frame_to_x(frame)
        best = frame
        best_dx = 9.0
        for t in targets:
            dx = abs(self._frame_to_x(t) - fx)
            if dx < best_dx:
                best_dx = dx
                best = t
        return best

    def _hit_zone(self, x: float, y: float) -> str:
        x_in = self._frame_to_x(self._in_frame)
        x_out = self._frame_to_x(self._out_frame)
        if 18 <= y <= self.height() - 4:
            if abs(x - x_in) <= 7.0:
                return "in"
            if abs(x - x_out) <= 7.0:
                return "out"
        return "scrub"

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.angleDelta().x()
        if delta == 0:
            return
        if event.modifiers() & Qt.ControlModifier:
            # Ctrl+Wheel zooms around cursor
            span = self._view_end - self._view_start
            factor = 0.82 if delta > 0 else 1.22
            new_span = max(0.04, min(1.0, span * factor))
            usable = max(1.0, self.width() - 2 * self._pad_x)
            anchor = max(0.0, min(1.0, (event.position().x() - self._pad_x) / usable))
            norm_pos = self._view_start + anchor * span
            nv0 = max(0.0, min(1.0 - new_span, norm_pos - anchor * new_span))
            self._view_start, self._view_end = nv0, nv0 + new_span
            self.view_changed.emit(self._view_start, self._view_end)
            self.update()
        elif self._wheel_horizontal and (self._view_end - self._view_start) < 0.999:
            span = self._view_end - self._view_start
            step = -0.08 * span if delta > 0 else 0.08 * span
            nv0 = max(0.0, min(1.0 - span, self._view_start + step))
            if abs(nv0 - self._view_start) > 1e-4:
                self._view_start, self._view_end = nv0, nv0 + span
                self.view_changed.emit(self._view_start, self._view_end)
                self.update()
        else:
            self.seek_requested.emit(max(0, min(self._total_frames - 1, self._current + (1 if delta > 0 else -1))))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            x, y = event.position().x(), event.position().y()
            zone = self._hit_zone(x, y)
            if zone in ("in", "out"):
                self._drag_mode = zone
            else:
                self._drag_mode = "playhead"
                f = self._snap_frame(self._x_to_frame(x))
                if f != self._current:
                    self._current = f
                    self.update()
                    self.seek_requested.emit(f)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x, y = event.position().x(), event.position().y()
        if self._drag_mode == "playhead":
            f = self._snap_frame(self._x_to_frame(x))
            if f != self._current:
                self._current = f
                self._last_hover_key = ("drag_playhead", f)
                self.update()
                self.seek_requested.emit(f)
            return
        if self._drag_mode == "in":
            f = self._snap_frame(self._x_to_frame(x), include_range=False)
            f = max(0, min(self._out_frame, f))
            if f != self._in_frame:
                self._in_frame = f
                self._last_hover_key = ("drag_in", f)
                self.update()
                self.range_dragged.emit(self._in_frame, self._out_frame)
            return
        if self._drag_mode == "out":
            f = self._snap_frame(self._x_to_frame(x), include_range=False)
            f = max(self._in_frame, min(self._total_frames - 1, f))
            if f != self._out_frame:
                self._out_frame = f
                self._last_hover_key = ("drag_out", f)
                self.update()
                self.range_dragged.emit(self._in_frame, self._out_frame)
            return

        # craft-launcher redraw discipline: skip update() if hover state did not change!
        zone = self._hit_zone(x, y)
        hover_key = (zone,)
        if hover_key == self._last_hover_key:
            return
        self._last_hover_key = hover_key
        self._hover_zone = zone
        self.setCursor(Qt.SizeHorCursor if zone in ("in", "out") else Qt.PointingHandCursor)
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_mode = None

    def paintEvent(self, _event) -> None:
        self.repaint_count += 1
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = self.height()

        p.fillRect(self.rect(), QColor("#15171c"))

        # Ruler ticks & timestamps
        ruler_y = 20
        p.setPen(QPen(QColor("#2c303a"), 1))
        p.drawLine(self._pad_x, ruler_y, w - self._pad_x, ruler_y)

        p.setFont(QFont("Consolas", 8))
        usable = max(1, w - 2 * self._pad_x)
        f_vis_start = int(round(self._view_start * max(0, self._total_frames - 1)))
        f_vis_end = int(round(self._view_end * max(0, self._total_frames - 1)))
        n_ticks = max(2, min(10, usable // 90))
        for i in range(n_ticks + 1):
            frac = i / n_ticks
            f_idx = int(round(f_vis_start + frac * max(0, f_vis_end - f_vis_start)))
            x = self._frame_to_x(f_idx)
            p.setPen(QPen(QColor("#4c5363"), 1))
            p.drawLine(int(x), ruler_y - 5, int(x), ruler_y)
            sec = f_idx / self._fps if self._fps > 0 else 0
            mm, ss = divmod(int(sec), 60)
            label = f"{mm:02d}:{ss:02d}"
            p.setPen(QColor("#8c95a6"))
            align_x = x - 14 if i < n_ticks else x - 30
            p.drawText(int(max(2, align_x)), 12, label)

        # Premiere Render/Confidence Bar directly ABOVE the video clip bar
        conf_y = 23
        conf_h = 7
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#232730"))
        p.drawRect(QRectF(self._pad_x, conf_y, usable, conf_h))
        if self._confidence_samples:
            vis_span = max(1.0, (self._view_end - self._view_start) * len(self._confidence_samples))
            seg_w = max(3.0, usable / vis_span)
            for f_idx, status in self._confidence_samples:
                sx = self._frame_to_x(f_idx)
                if sx < self._pad_x - seg_w or sx > w - self._pad_x + seg_w:
                    continue
                p.setBrush(_status_color(status))
                p.drawRect(QRectF(max(self._pad_x, sx - seg_w * 0.5), conf_y, seg_w + 0.5, conf_h))

        # Video clip bar region (below confidence bar)
        clip_y = conf_y + conf_h + 3
        clip_h = max(18, h - clip_y - 6)
        track_rect = QRectF(self._pad_x, clip_y, usable, clip_h)
        p.setBrush(QColor("#213248"))
        p.setPen(QPen(QColor("#2e4b6e"), 1))
        p.drawRoundedRect(track_rect, 4, 4)

        # Shaded In -> Out export work area
        x_in = max(float(self._pad_x), min(float(w - self._pad_x), self._frame_to_x(self._in_frame)))
        x_out = max(float(self._pad_x), min(float(w - self._pad_x), self._frame_to_x(self._out_frame)))
        p.setPen(Qt.NoPen)
        if x_out > x_in:
            sel_rect = QRectF(x_in, clip_y, max(4.0, x_out - x_in), clip_h)
            p.setBrush(QColor(45, 140, 255, 95))
            p.drawRoundedRect(sel_rect, 3, 3)

        # Draggable In / Out bracket handles
        in_col = QColor("#66b2ff") if self._hover_zone == "in" else QColor("#2D8CFF")
        out_col = QColor("#66b2ff") if self._hover_zone == "out" else QColor("#2D8CFF")
        p.setBrush(in_col)
        p.drawRect(QRectF(self._frame_to_x(self._in_frame) - 2.0, conf_y - 2, 4.0, clip_h + conf_h + 8))
        p.setBrush(out_col)
        p.drawRect(QRectF(self._frame_to_x(self._out_frame) - 2.0, conf_y - 2, 4.0, clip_h + conf_h + 8))

        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.setPen(QColor("#9ec5fe"))
        if (x_out - x_in) > 85:
            p.drawText(QRectF(x_in + 6, clip_y, x_out - x_in - 12, clip_h), Qt.AlignCenter, "EXPORT WORK AREA")

        # Markers on ruler
        for mf in self._markers:
            mx = self._frame_to_x(mf)
            if self._pad_x <= mx <= w - self._pad_x:
                p.setBrush(QColor("#34C759"))
                p.drawPolygon(QPolygonF([QPointF(mx - 4, 15), QPointF(mx + 4, 15), QPointF(mx, 22)]))

        # Playhead line + handle
        xp = self._frame_to_x(self._current)
        if self._pad_x - 2 <= xp <= w - self._pad_x + 2:
            p.setPen(QPen(QColor("#2D8CFF"), 2))
            p.drawLine(int(xp), 18, int(xp), h - 2)
            tri = QPolygonF([QPointF(xp - 6, 14), QPointF(xp + 6, 14), QPointF(xp, 22)])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#2D8CFF"))
            p.drawPolygon(tri)


class EditorTimelineWidget(QFrame):
    """Complete Premiere-style timeline panel with transport, zoom bar & render bar."""

    frame_changed = Signal(int)
    range_changed = Signal(int, int)
    play_toggled = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("timelineRoot")
        self.setProperty("activePanel", "false")
        self.setStyleSheet("QFrame#timelineRoot { background:#1d1f25; border-radius:6px; }")

        self._total = 1
        self._fps = 30.0
        self._current = 0
        self._in_frame = 0
        self._out_frame = 0
        self._playing = False
        self._tc_mode = "smpte"
        self._auto_scroll_mode = "page"

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(5)

        # Header & compact transport bar
        bar = QHBoxLayout()
        bar.setSpacing(5)

        self._tc_lbl = QLabel("00:00:00:00")
        self._tc_lbl.setStyleSheet("color:#2D8CFF; font-family:Consolas; font-size:15px; font-weight:bold;")
        self._tc_lbl.setMinimumWidth(110)
        bar.addWidget(self._tc_lbl)

        self._frame_lbl = QLabel("F 0 / 0")
        self._frame_lbl.setStyleSheet("color:#9aa3b2; font-family:Consolas; font-size:11px;")
        bar.addWidget(self._frame_lbl)

        bar.addStretch()

        # Compact Premiere transport: {  }  |<  <  Play/Pause  >  >|
        self._in_btn = QPushButton("{")
        self._in_btn.setFixedWidth(28)
        self._in_btn.setToolTip("Set In point (key: I)")
        self._in_btn.clicked.connect(self.mark_in)

        self._out_btn = QPushButton("}")
        self._out_btn.setFixedWidth(28)
        self._out_btn.setToolTip("Set Out point (key: O)")
        self._out_btn.clicked.connect(self.mark_out)

        self._start_btn = QPushButton("|<")
        self._start_btn.setFixedWidth(30)
        self._start_btn.setToolTip("Jump to start")
        self._start_btn.clicked.connect(lambda: self.set_current_frame(0, emit=True))

        self._prev_btn = QPushButton("<")
        self._prev_btn.setFixedWidth(28)
        self._prev_btn.setToolTip("Previous frame (Left Arrow)")
        self._prev_btn.clicked.connect(lambda: self.step(-1))

        self._play_btn = QPushButton("▶")
        self._play_btn.setFixedWidth(44)
        self._play_btn.setToolTip("Play / Pause (Space)")
        self._play_btn.clicked.connect(self.play_toggled.emit)

        self._next_btn = QPushButton(">")
        self._next_btn.setFixedWidth(28)
        self._next_btn.setToolTip("Next frame (Right Arrow)")
        self._next_btn.clicked.connect(lambda: self.step(1))

        self._end_btn = QPushButton(">|")
        self._end_btn.setFixedWidth(30)
        self._end_btn.setToolTip("Jump to end")
        self._end_btn.clicked.connect(lambda: self.set_current_frame(self._total - 1, emit=True))

        for btn in (self._in_btn, self._out_btn, self._start_btn, self._prev_btn, self._play_btn, self._next_btn, self._end_btn):
            bar.addWidget(btn)

        bar.addStretch()

        self._marker_btn = QPushButton("+M")
        self._marker_btn.setFixedWidth(34)
        self._marker_btn.setToolTip("Toggle marker at playhead (key: M)")
        self._marker_btn.clicked.connect(self.toggle_marker)
        bar.addWidget(self._marker_btn)

        self._clear_btn = QPushButton("Full Range")
        self._clear_btn.setToolTip("Reset export range to full video")
        self._clear_btn.clicked.connect(self.clear_range)
        bar.addWidget(self._clear_btn)

        self._range_lbl = QLabel("In 0 → Out 0  (0.0s)")
        self._range_lbl.setStyleSheet("color:#9ec5fe; font-family:Consolas; font-size:11px;")
        bar.addWidget(self._range_lbl)
        lay.addLayout(bar)

        self._canvas = _TimelineCanvas()
        self._canvas.seek_requested.connect(self._on_canvas_seek)
        self._canvas.range_dragged.connect(self._on_canvas_range_dragged)
        lay.addWidget(self._canvas)

        self._zoom_bar = _TimelineZoomBar()
        self._zoom_bar.range_changed.connect(self._canvas.set_view)
        self._canvas.view_changed.connect(self._zoom_bar.set_view)
        lay.addWidget(self._zoom_bar)

    def apply_preferences(self, prefs) -> None:
        self._tc_mode = str(getattr(prefs, "timecode_mode", "smpte"))
        self._auto_scroll_mode = str(getattr(prefs, "timeline_auto_scroll", "page"))
        self._canvas.set_behavior(
            snap_enabled=bool(getattr(prefs, "timeline_snap_playhead", True)),
            wheel_horizontal=bool(getattr(prefs, "timeline_mouse_wheel_horizontal", True)),
        )
        self._update_labels()

    def set_video_info(self, total_frames: int, fps: float) -> None:
        self._total = max(1, int(total_frames))
        self._fps = float(fps) if fps > 0 else 30.0
        self._current = 0
        self._in_frame = 0
        self._out_frame = self._total - 1
        self._zoom_bar.set_view(0.0, 1.0)
        self._canvas.set_video_info(self._total, self._fps)
        self._update_labels()

    def set_confidence_samples(self, samples: list[tuple[int, str]]) -> None:
        self._canvas.set_confidence_samples(samples)

    def toggle_marker(self) -> None:
        cur = set(self._canvas._markers)
        if self._current in cur:
            cur.remove(self._current)
        else:
            cur.add(self._current)
        self._canvas.set_markers(list(cur))

    def current_frame(self) -> int:
        return self._current

    def export_range(self) -> tuple[int, int]:
        return self._in_frame, self._out_frame

    def set_current_frame(self, frame: int, emit: bool = False) -> None:
        self._current = max(0, min(self._total - 1, int(frame)))
        self._canvas.set_current(self._current)
        self._canvas.ensure_frame_visible(self._current, mode=self._auto_scroll_mode)
        self._update_labels()
        if emit:
            self.frame_changed.emit(self._current)

    def step(self, delta: int) -> None:
        self.set_current_frame(self._current + delta, emit=True)

    def mark_in(self) -> None:
        self._in_frame = self._current
        if self._out_frame < self._in_frame:
            self._out_frame = self._total - 1
        self._canvas.set_range(self._in_frame, self._out_frame)
        self._update_labels()
        self.range_changed.emit(self._in_frame, self._out_frame)

    def mark_out(self) -> None:
        self._out_frame = self._current
        if self._in_frame > self._out_frame:
            self._in_frame = 0
        self._canvas.set_range(self._in_frame, self._out_frame)
        self._update_labels()
        self.range_changed.emit(self._in_frame, self._out_frame)

    def clear_range(self) -> None:
        self._in_frame = 0
        self._out_frame = self._total - 1
        self._canvas.set_range(self._in_frame, self._out_frame)
        self._update_labels()
        self.range_changed.emit(self._in_frame, self._out_frame)

    def set_playing_state(self, playing: bool) -> None:
        self._playing = bool(playing)
        self._play_btn.setText("❚❚" if self._playing else "▶")

    def _on_canvas_seek(self, frame: int) -> None:
        self._current = frame
        self._update_labels()
        self.frame_changed.emit(frame)

    def _on_canvas_range_dragged(self, in_f: int, out_f: int) -> None:
        self._in_frame = in_f
        self._out_frame = out_f
        self._update_labels()
        self.range_changed.emit(in_f, out_f)

    def _update_labels(self) -> None:
        self._tc_lbl.setText(format_timecode(self._current, self._fps, mode=self._tc_mode))
        self._frame_lbl.setText(f"F {self._current} / {max(0, self._total - 1)}")
        span = max(1, self._out_frame - self._in_frame + 1)
        dur = format_short_duration(span, self._fps)
        self._range_lbl.setText(f"In {self._in_frame} → Out {self._out_frame}  ({dur})")
