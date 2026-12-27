"""Premiere-style interactive timeline widget with In / Out export range.

Features:
- Click or drag anywhere on the track to scrub the playhead
- Shaded blue In -> Out work area bar showing the exact export range
- Timecode ruler + HH:MM:SS:FF readout + selected duration
- Buttons for Set In [I], Set Out [O], Clear Range, Step -1/+1, Play/Pause
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


def format_timecode(frame: int, fps: float) -> str:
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


class _TimelineCanvas(QWidget):
    """Custom-painted scrubber bar with ruler, In/Out work area, and playhead."""

    seek_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(54)
        self.setCursor(Qt.PointingHandCursor)
        self._total_frames = 1
        self._fps = 30.0
        self._current = 0
        self._in_frame = 0
        self._out_frame = 0
        self._confidence_samples: list[tuple[int, str]] = []
        self._dragging = False
        self._pad_x = 12

    def set_confidence_samples(self, samples: list[tuple[int, str]]) -> None:
        """Paint green/yellow/red confidence heatmap across the timeline track."""
        self._confidence_samples = list(samples)
        self.update()

    def set_video_info(self, total_frames: int, fps: float) -> None:
        self._total_frames = max(1, int(total_frames))
        self._fps = float(fps) if fps > 0 else 30.0
        self._current = max(0, min(self._total_frames - 1, self._current))
        self._in_frame = 0
        self._out_frame = self._total_frames - 1
        self._confidence_samples = []
        self.update()

    def set_current(self, frame: int) -> None:
        self._current = max(0, min(self._total_frames - 1, int(frame)))
        self.update()

    def set_range(self, in_frame: int, out_frame: int) -> None:
        self._in_frame = max(0, min(self._total_frames - 1, int(in_frame)))
        self._out_frame = max(self._in_frame, min(self._total_frames - 1, int(out_frame)))
        self.update()

    def _frame_to_x(self, frame: int) -> float:
        usable = max(1.0, self.width() - 2 * self._pad_x)
        if self._total_frames <= 1:
            return float(self._pad_x)
        return self._pad_x + (frame / float(self._total_frames - 1)) * usable

    def _x_to_frame(self, x: float) -> int:
        usable = max(1.0, self.width() - 2 * self._pad_x)
        ratio = max(0.0, min(1.0, (x - self._pad_x) / usable))
        return int(round(ratio * max(0, self._total_frames - 1)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            f = self._x_to_frame(event.position().x())
            self._current = f
            self.update()
            self.seek_requested.emit(f)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            f = self._x_to_frame(event.position().x())
            if f != self._current:
                self._current = f
                self.update()
                self.seek_requested.emit(f)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = False

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        h = self.height()

        # Background track
        p.fillRect(self.rect(), QColor("#15171c"))

        # Ruler ticks & timestamps
        ruler_y = 20
        p.setPen(QPen(QColor("#2c303a"), 1))
        p.drawLine(self._pad_x, ruler_y, w - self._pad_x, ruler_y)

        p.setFont(QFont("Consolas", 8))
        usable = max(1, w - 2 * self._pad_x)
        n_ticks = max(2, min(10, usable // 90))
        for i in range(n_ticks + 1):
            frac = i / n_ticks
            f_idx = int(round(frac * max(0, self._total_frames - 1)))
            x = self._frame_to_x(f_idx)
            p.setPen(QPen(QColor("#4c5363"), 1))
            p.drawLine(int(x), ruler_y - 5, int(x), ruler_y)
            sec = f_idx / self._fps if self._fps > 0 else 0
            mm, ss = divmod(int(sec), 60)
            label = f"{mm:02d}:{ss:02d}"
            p.setPen(QColor("#8c95a6"))
            align_x = x - 14 if i < n_ticks else x - 30
            p.drawText(int(max(2, align_x)), 12, label)

        # Track bar region
        track_rect = QRectF(self._pad_x, 26, usable, h - 34)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#22262f"))
        p.drawRoundedRect(track_rect, 4, 4)

        # Optional Confidence Heatmap strip along bottom edge of track (green/yellow/red)
        if self._confidence_samples:
            color_map = {
                "green": QColor(46, 184, 114, 210),
                "yellow": QColor(245, 190, 65, 215),
                "red": QColor(224, 79, 79, 220),
            }
            seg_w = max(3.0, usable / max(1, len(self._confidence_samples)))
            for f_idx, status in self._confidence_samples:
                sx = self._frame_to_x(f_idx)
                p.setBrush(color_map.get(status, QColor("#444")))
                p.drawRect(QRectF(sx - seg_w * 0.5, h - 14, seg_w + 0.5, 6))

        # Shaded In -> Out export work area
        x_in = self._frame_to_x(self._in_frame)
        x_out = self._frame_to_x(self._out_frame)
        sel_rect = QRectF(x_in, 26, max(4.0, x_out - x_in), h - 34)
        p.setBrush(QColor(47, 125, 246, 95))
        p.drawRoundedRect(sel_rect, 3, 3)

        # Bold In / Out bracket bars
        p.setBrush(QColor("#3ea6ff"))
        p.drawRect(QRectF(x_in - 1.5, 23, 3.0, h - 28))
        p.drawRect(QRectF(x_out - 1.5, 23, 3.0, h - 28))

        # Subtle In/Out labels
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.setPen(QColor("#9ec5fe"))
        if (x_out - x_in) > 70:
            p.drawText(QRectF(x_in + 6, 26, x_out - x_in - 12, h - 34), Qt.AlignCenter, "EXPORT RANGE")

        # Playhead line + handle triangle
        xp = self._frame_to_x(self._current)
        p.setPen(QPen(QColor("#ff9f43"), 2))
        p.drawLine(int(xp), 18, int(xp), h - 4)
        tri = QPolygonF([
            QPointF(xp - 6, 15),
            QPointF(xp + 6, 15),
            QPointF(xp, 23),
        ])
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#ff9f43"))
        p.drawPolygon(tri)


class EditorTimelineWidget(QFrame):
    """Complete Premiere-style timeline bar with transport + In/Out controls."""

    frame_changed = Signal(int)
    range_changed = Signal(int, int)
    play_toggled = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet("QFrame#timelineRoot { background:#1d1f25; border:1px solid #30343e; border-radius:6px; }")
        self.setObjectName("timelineRoot")

        self._total = 1
        self._fps = 30.0
        self._current = 0
        self._in_frame = 0
        self._out_frame = 0
        self._playing = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(6)

        # Top control bar
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self._tc_lbl = QLabel("00:00:00:00")
        self._tc_lbl.setStyleSheet("color:#ff9f43; font-family:Consolas; font-size:13px; font-weight:bold;")
        self._tc_lbl.setMinimumWidth(98)
        bar.addWidget(self._tc_lbl)

        self._frame_lbl = QLabel("F 0 / 0")
        self._frame_lbl.setStyleSheet("color:#9aa3b2; font-family:Consolas; font-size:11px;")
        bar.addWidget(self._frame_lbl)

        bar.addStretch()

        # Transport controls
        self._prev_btn = QPushButton("◀")
        self._prev_btn.setFixedWidth(30)
        self._prev_btn.setToolTip("Previous frame (Left Arrow)")
        self._prev_btn.clicked.connect(lambda: self.step(-1))

        self._play_btn = QPushButton("▶ Play")
        self._play_btn.setMinimumWidth(78)
        self._play_btn.setToolTip("Play / Pause monitor preview (Space)")
        self._play_btn.clicked.connect(self.play_toggled.emit)

        self._next_btn = QPushButton("▶")
        self._next_btn.setFixedWidth(30)
        self._next_btn.setToolTip("Next frame (Right Arrow)")
        self._next_btn.clicked.connect(lambda: self.step(1))

        bar.addWidget(self._prev_btn)
        bar.addWidget(self._play_btn)
        bar.addWidget(self._next_btn)

        bar.addStretch()

        # Premiere In / Out buttons
        self._in_btn = QPushButton("Set In [I]")
        self._in_btn.setToolTip("Mark export START at the current playhead (key: I)")
        self._in_btn.clicked.connect(self.mark_in)

        self._out_btn = QPushButton("Set Out [O]")
        self._out_btn.setToolTip("Mark export END at the current playhead (key: O)")
        self._out_btn.clicked.connect(self.mark_out)

        self._clear_btn = QPushButton("Full Range")
        self._clear_btn.setToolTip("Reset export range to the entire video")
        self._clear_btn.clicked.connect(self.clear_range)

        self._range_lbl = QLabel("In 0 → Out 0  (0.0s)")
        self._range_lbl.setStyleSheet("color:#9ec5fe; font-family:Consolas; font-size:11px;")

        bar.addWidget(self._in_btn)
        bar.addWidget(self._out_btn)
        bar.addWidget(self._clear_btn)
        bar.addSpacing(4)
        bar.addWidget(self._range_lbl)
        lay.addLayout(bar)

        self._canvas = _TimelineCanvas()
        self._canvas.seek_requested.connect(self._on_canvas_seek)
        lay.addWidget(self._canvas)

    def set_video_info(self, total_frames: int, fps: float) -> None:
        self._total = max(1, int(total_frames))
        self._fps = float(fps) if fps > 0 else 30.0
        self._current = 0
        self._in_frame = 0
        self._out_frame = self._total - 1
        self._canvas.set_video_info(self._total, self._fps)
        self._update_labels()

    def set_confidence_samples(self, samples: list[tuple[int, str]]) -> None:
        self._canvas.set_confidence_samples(samples)

    def current_frame(self) -> int:
        return self._current

    def export_range(self) -> tuple[int, int]:
        return self._in_frame, self._out_frame

    def set_current_frame(self, frame: int, emit: bool = False) -> None:
        self._current = max(0, min(self._total - 1, int(frame)))
        self._canvas.set_current(self._current)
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
        self._play_btn.setText("⏸ Pause" if self._playing else "▶ Play")

    def _on_canvas_seek(self, frame: int) -> None:
        self._current = frame
        self._update_labels()
        self.frame_changed.emit(frame)

    def _update_labels(self) -> None:
        self._tc_lbl.setText(format_timecode(self._current, self._fps))
        self._frame_lbl.setText(f"F {self._current} / {max(0, self._total - 1)}")
        span = max(1, self._out_frame - self._in_frame + 1)
        dur = format_short_duration(span, self._fps)
        self._range_lbl.setText(f"In {self._in_frame} → Out {self._out_frame}  ({dur})")
