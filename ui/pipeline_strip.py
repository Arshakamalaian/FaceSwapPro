"""Mini Pipeline Strip — live per-stage millisecond readout & click-to-inspect!

Shows:
  [Detect 9.1ms] → [Swap 11.4ms] → [Restore 6.7ms] → [XSeg 4.3ms] → [Color 1.8ms] → [Realism 1.5ms] → [Paste 4.0ms] → [Final]

Click any chip to view that exact stage's output right inside the Program Monitor.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget


_STAGES = [
    ("detect", "Detect"),
    ("swap", "Swap"),
    ("restore", "Restore"),
    ("xseg", "XSeg"),
    ("color", "Color"),
    ("realism", "Realism"),
    ("final", "Final"),
]


class PipelineStripWidget(QFrame):
    """Horizontal node-like strip showing live ms costs and stage preview selector."""

    stage_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet(
            "QFrame#pipeRoot { background:#181a20; border:1px solid #2e323d; border-radius:5px; }"
        )
        self.setObjectName("pipeRoot")
        self.setFixedHeight(34)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 3, 8, 3)
        lay.setSpacing(4)

        self._buttons: dict[str, QPushButton] = {}
        self._active = "final"

        for i, (key, label) in enumerate(_STAGES):
            btn = QPushButton(f"{label}  —")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(f"Click to inspect the '{label}' stage output on the monitor.")
            btn.clicked.connect(lambda _checked, k=key: self._select(k))
            self._buttons[key] = btn
            lay.addWidget(btn)
            if i < len(_STAGES) - 1:
                arrow = QLabel("›")
                arrow.setStyleSheet("color:#555d70; font-weight:bold; font-size:13px;")
                lay.addWidget(arrow)

        lay.addStretch()
        self._total_lbl = QLabel("Total: —")
        self._total_lbl.setStyleSheet("color:#9ec5fe; font-family:Consolas; font-size:11px; font-weight:bold;")
        lay.addWidget(self._total_lbl)

        self._apply_styles()

    def _select(self, key: str) -> None:
        self._active = key
        self._apply_styles()
        self.stage_selected.emit(key)

    def set_active_stage(self, key: str) -> None:
        if key in self._buttons:
            self._active = key
            self._apply_styles()

    def update_timings(self, timings_ms: dict[str, float]) -> None:
        total = 0.0
        for key, label in _STAGES:
            if key == "final":
                val = float(timings_ms.get("paste", 0.0))
                txt = f"Final ({val:.1f}ms)" if val > 0 else "Final"
                total += val
            else:
                val = float(timings_ms.get(key, 0.0))
                txt = f"{label} {val:.1f}ms" if val > 0 else f"{label} off"
                total += val
            self._buttons[key].setText(txt)
        fps = (1000.0 / total) if total > 0 else 0.0
        self._total_lbl.setText(f"{total:.1f} ms  ({fps:.1f} FPS)")

    def _apply_styles(self) -> None:
        for key, btn in self._buttons.items():
            active = (key == self._active)
            btn.setChecked(active)
            if active:
                btn.setStyleSheet(
                    "QPushButton { background:#2f7df6; color:#ffffff; border:none; "
                    "border-radius:3px; padding:2px 8px; font-size:11px; font-weight:bold; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background:#23262e; color:#b8c0cf; border:1px solid #343946; "
                    "border-radius:3px; padding:2px 8px; font-size:11px; }"
                    "QPushButton:hover { background:#2e333e; color:#ffffff; }"
                )
