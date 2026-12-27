"""Premiere-style Export Queue widget backed by isolated worker processes."""

from __future__ import annotations

import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from config import ExportSettings, SwapSettings
from core.session_logger import get_log_path
from core.worker_process import ExportJobHandle


def _fmt_eta(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


@dataclass
class QueuedJob:
    job_id: str
    source_faces: list[str]
    target_video: str
    output_path: str
    swap_cfg: SwapSettings
    exp_cfg: ExportSettings
    status: str = "queued"  # queued | running | done | failed | canceled


class _JobRow(QFrame):
    def __init__(self, job: QueuedJob, on_pause, on_cancel, on_open, on_play):
        super().__init__()
        self.job_id = job.job_id
        self.output_path = job.output_path
        self.setStyleSheet("QFrame { background:#23252b; border:1px solid #353944; border-radius:6px; }")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(4)

        top = QHBoxLayout()
        self.badge = QLabel("QUEUED")
        self.badge.setStyleSheet("background:#3d4452; color:#fff; font-weight:bold; font-size:10px; padding:2px 6px; border-radius:3px; border:none;")
        self.title = QLabel(f"{Path(job.target_video).name}  →  {Path(job.output_path).name}")
        self.title.setStyleSheet("font-weight:bold; border:none;")
        self.stats = QLabel("Waiting in queue…")
        self.stats.setStyleSheet("color:#9fb0c8; font-size:11px; border:none;")

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setVisible(False)
        self.pause_btn.clicked.connect(lambda: on_pause(self.job_id))

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("dangerBtn")
        self.cancel_btn.clicked.connect(lambda: on_cancel(self.job_id))

        self.open_btn = QPushButton("Open Folder")
        self.open_btn.setVisible(False)
        self.open_btn.clicked.connect(lambda: on_open(self.output_path))

        self.play_btn = QPushButton("Play")
        self.play_btn.setVisible(False)
        self.play_btn.clicked.connect(lambda: on_play(self.output_path))

        top.addWidget(self.badge)
        top.addWidget(self.title, stretch=1)
        top.addWidget(self.stats)
        top.addWidget(self.pause_btn)
        top.addWidget(self.cancel_btn)
        top.addWidget(self.open_btn)
        top.addWidget(self.play_btn)
        lay.addLayout(top)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        lay.addWidget(self.bar)

    def set_badge(self, text: str, color: str) -> None:
        self.badge.setText(text)
        self.badge.setStyleSheet(
            f"background:{color}; color:#fff; font-weight:bold; font-size:10px; padding:2px 6px; border-radius:3px; border:none;"
        )


class ExportQueueWidget(QFrame):
    """Manages a sequential queue of isolated export worker processes."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setStyleSheet("QFrame#queueRoot { background:#1a1c20; border-top:1px solid #30343e; }")
        self.setObjectName("queueRoot")
        self.setMinimumHeight(145)
        self.setMaximumHeight(230)

        self._jobs: list[QueuedJob] = []
        self._rows: dict[str, _JobRow] = {}
        self._active_handle: ExportJobHandle | None = None
        self._active_job: QueuedJob | None = None
        self._ui_paused = False
        self._last_ui_update = 0.0
        self._pending_progress: tuple[_JobRow, dict] | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 6)
        outer.setSpacing(6)

        hdr = QHBoxLayout()
        lbl = QLabel("Export Queue")
        lbl.setStyleSheet("font-weight:bold; color:#8ab4f8; font-size:12px;")
        self._summary = QLabel("Idle — no jobs queued")
        self._summary.setStyleSheet("color:#9aa3b2; font-size:11px;")
        log_btn = QPushButton("Open Log")
        log_btn.setToolTip("Open logs/session_latest.log in your default text editor.")
        log_btn.clicked.connect(lambda: os.startfile(str(get_log_path())))
        clear_btn = QPushButton("Clear Finished")
        clear_btn.clicked.connect(self.clear_finished)
        hdr.addWidget(lbl)
        hdr.addWidget(self._summary, stretch=1)
        hdr.addWidget(log_btn)
        hdr.addWidget(clear_btn)
        outer.addLayout(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._list_host = QWidget()
        self._list_lay = QVBoxLayout(self._list_host)
        self._list_lay.setContentsMargins(0, 0, 0, 0)
        self._list_lay.setSpacing(5)
        self._list_lay.addStretch()
        scroll.setWidget(self._list_host)
        outer.addWidget(scroll, stretch=1)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(125)  # max 8 Hz polling (craft-launcher discipline)
        self._poll_timer.timeout.connect(self._poll_active)
        self._poll_timer.start()

    def set_ui_paused(self, paused: bool) -> None:
        """Pause non-essential UI progress repaints while main window is minimized."""
        self._ui_paused = bool(paused)
        if not self._ui_paused and self._pending_progress is not None:
            row, ev = self._pending_progress
            self._pending_progress = None
            self._apply_progress_to_row(row, ev)

    def has_active_job(self) -> bool:
        return self._active_handle is not None and self._active_job is not None

    def _apply_progress_to_row(self, row: _JobRow, ev: dict) -> None:
        done = int(ev.get("done", 0))
        total = max(1, int(ev.get("total", 1)))
        pct = min(100, int(round(done / total * 100)))
        fps = float(ev.get("fps", 0.0))
        eta = _fmt_eta(float(ev.get("eta", 0.0)))
        rest = ev.get("restorer", "none")
        dmode = ev.get("detect_mode", "full")
        vram = int(ev.get("vram_mb", 0))
        row.bar.setRange(0, 100)
        row.bar.setValue(pct)
        row.stats.setText(
            f"frame {done}/{total}  •  {fps:.1f} fps  •  ETA {eta}  •  {dmode}/{rest}  •  VRAM {vram} MB"
        )

    def enqueue(
        self,
        source_face: str | list[str],
        target_video: str,
        output_path: str,
        swap_cfg: SwapSettings,
        exp_cfg: ExportSettings,
    ) -> str:
        faces = [source_face] if isinstance(source_face, str) else list(source_face)
        job = QueuedJob(
            job_id=uuid.uuid4().hex[:8],
            source_faces=faces,
            target_video=target_video,
            output_path=output_path,
            swap_cfg=swap_cfg,
            exp_cfg=exp_cfg,
        )
        self._jobs.append(job)
        row = _JobRow(job, self.toggle_pause_job, self.cancel_job, self._open_folder, self._play_file)
        self._rows[job.job_id] = row
        self._list_lay.insertWidget(self._list_lay.count() - 1, row)
        self._update_summary()
        self._maybe_start_next()
        return job.job_id

    def _maybe_start_next(self) -> None:
        if self._active_handle is not None:
            return
        for job in self._jobs:
            if job.status == "queued":
                job.status = "running"
                row = self._rows[job.job_id]
                row.set_badge("STARTING", "#2f7df6")
                row.bar.setRange(0, 0)
                row.stats.setText("Spawning isolated worker process…")
                handle = ExportJobHandle(
                    job.job_id,
                    job.source_faces,
                    job.target_video,
                    job.output_path,
                    job.swap_cfg,
                    job.exp_cfg,
                )
                handle.start()
                self._active_handle = handle
                self._active_job = job
                self._update_summary()
                return

    def _poll_active(self) -> None:
        if self._active_handle is None or self._active_job is None:
            return
        q = self._active_handle.event_queue
        row = self._rows.get(self._active_job.job_id)

        while True:
            try:
                ev = q.get_nowait()
            except Exception:
                break
            etype = ev.get("type")
            if row is None:
                continue
            if etype == "status":
                row.stats.setText(ev.get("stage", ""))
                row.bar.setRange(0, 0)
            elif etype == "started":
                enc = ev.get("encoder", "NVENC")
                row.set_badge(enc, "#2f7df6")
                row.bar.setRange(0, 100)
                row.bar.setValue(0)
                row.pause_btn.setVisible(True)
                row.pause_btn.setText("Pause")
                row.stats.setText(f"0 / {ev.get('total', 0)} frames")
            elif etype == "progress":
                if self._ui_paused:
                    self._pending_progress = (row, ev)
                    continue
                now = time.monotonic()
                done = int(ev.get("done", 0))
                total = max(1, int(ev.get("total", 1)))
                # Throttle progress bar & telemetry repaints to max 8 Hz (125 ms)
                if (now - self._last_ui_update) >= 0.125 or done >= total:
                    self._last_ui_update = now
                    self._apply_progress_to_row(row, ev)
                else:
                    self._pending_progress = (row, ev)
            elif etype == "finished":
                ok = bool(ev.get("ok"))
                canceled = bool(ev.get("canceled"))
                elapsed = float(ev.get("elapsed", 0.0))
                msg = ev.get("message", "")
                row.pause_btn.setVisible(False)
                row.cancel_btn.setVisible(False)
                row.bar.setRange(0, 100)
                if ok:
                    self._active_job.status = "done"
                    row.output_path = ev.get("output_path", row.output_path)
                    row.set_badge("DONE", "#2e8b57")
                    row.bar.setValue(100)
                    row.stats.setText(f"{msg}  ({elapsed:.1f}s)")
                    row.open_btn.setVisible(True)
                    row.play_btn.setVisible(True)
                elif canceled:
                    self._active_job.status = "canceled"
                    row.set_badge("CANCELED", "#9e7b2b")
                    row.bar.setValue(0)
                    row.stats.setText(msg)
                else:
                    self._active_job.status = "failed"
                    row.set_badge("ERROR", "#b83b3b")
                    row.stats.setText(msg)
                self._active_handle = None
                self._active_job = None
                self._update_summary()
                self._maybe_start_next()
                return

        if self._active_handle is not None and not self._active_handle.is_alive():
            if self._active_job is not None and self._active_job.status == "running":
                self._active_job.status = "failed"
                if row:
                    row.set_badge("CRASHED", "#b83b3b")
                    row.pause_btn.setVisible(False)
                    row.cancel_btn.setVisible(False)
                    row.bar.setRange(0, 100)
                    row.stats.setText("Worker process exited unexpectedly.")
            self._active_handle = None
            self._active_job = None
            self._update_summary()
            self._maybe_start_next()

    def toggle_pause_job(self, job_id: str) -> None:
        if self._active_job and self._active_job.job_id == job_id and self._active_handle:
            paused = self._active_handle.toggle_pause()
            row = self._rows.get(job_id)
            if row:
                row.pause_btn.setText("Resume" if paused else "Pause")
                row.set_badge("PAUSED" if paused else "RUNNING", "#9e7b2b" if paused else "#2f7df6")

    def cancel_job(self, job_id: str) -> None:
        if self._active_job and self._active_job.job_id == job_id and self._active_handle:
            self._active_handle.cancel()
            row = self._rows.get(job_id)
            if row:
                row.stats.setText("Canceling…")
                row.cancel_btn.setEnabled(False)
            return
        for job in self._jobs:
            if job.job_id == job_id and job.status == "queued":
                job.status = "canceled"
                row = self._rows.get(job_id)
                if row:
                    row.set_badge("CANCELED", "#9e7b2b")
                    row.pause_btn.setVisible(False)
                    row.cancel_btn.setVisible(False)
                    row.stats.setText("Removed from queue.")
        self._update_summary()

    def clear_finished(self) -> None:
        keep: list[QueuedJob] = []
        for job in self._jobs:
            if job.status in ("done", "failed", "canceled"):
                row = self._rows.pop(job.job_id, None)
                if row:
                    row.setParent(None)
                    row.deleteLater()
            else:
                keep.append(job)
        self._jobs = keep
        self._update_summary()

    def shutdown(self) -> None:
        if self._active_handle is not None:
            self._active_handle.cancel()
            self._active_handle.terminate()

    def _update_summary(self) -> None:
        queued = sum(1 for j in self._jobs if j.status == "queued")
        running = sum(1 for j in self._jobs if j.status == "running")
        done = sum(1 for j in self._jobs if j.status == "done")
        if running or queued:
            self._summary.setText(f"{running} running  •  {queued} queued  •  {done} done")
        elif done:
            self._summary.setText(f"All finished ({done} exported)")
        else:
            self._summary.setText("Idle — click 'Export Video…' to add a job")

    def _open_folder(self, path: str) -> None:
        if path and os.path.isfile(path):
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif path and os.path.isdir(os.path.dirname(path)):
            os.startfile(os.path.dirname(path))

    def _play_file(self, path: str) -> None:
        if path and os.path.isfile(path):
            os.startfile(path)
