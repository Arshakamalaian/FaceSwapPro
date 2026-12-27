"""Isolated OS worker process for video export jobs.

Supports:
- Multi-photo Yaw-indexed Face Atlas (falls back seamlessly to 1 photo)
- Async decoder prefetch thread (overlaps disk/decode with GPU inference)
- Chunked Resumable Export: saves finished segments in cache/chunks/<hash>/
  so interrupted/canceled long exports resume from the last finished chunk!
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
import threading
import time
import traceback
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import CHUNKS_CACHE_DIR, ExportSettings, SwapSettings
from core.cache_manager import enforce_cache_policy
from core.face_swapper import FaceSwapperEngine
from core.model_manager import get_vram_usage_mb
from core.preferences import load_preferences
from core.session_logger import log_error, log_info
from core.video_exporter import BufferedVideoWriter, detect_video_codec, find_ffmpeg, probe_hw_decoders


class ExportRateTracker:
    """HandBrake work.c style dual-FPS tracker for jitter-free ETA."""

    def __init__(self, total_frames: int, ema_alpha: float = 0.1):
        self.total_frames = max(1, int(total_frames))
        self.ema_alpha = float(ema_alpha)
        self.t_start = time.perf_counter()
        self.t_win = self.t_start
        self.win_frames = 0
        self.done_frames = 0
        self.rate_cur = 0.0
        self.rate_avg = 0.0

    def step(self, n: int = 1) -> dict[str, Any]:
        now = time.perf_counter()
        self.done_frames += n
        self.win_frames += n
        dt_win = now - self.t_win
        if dt_win >= 1.0:
            self.rate_cur = self.win_frames / dt_win
            self.rate_avg = self.rate_cur if self.rate_avg == 0.0 else (
                (1.0 - self.ema_alpha) * self.rate_avg + self.ema_alpha * self.rate_cur
            )
            self.t_win = now
            self.win_frames = 0
        elapsed = max(now - self.t_start, 1e-3)
        fps_for_eta = self.rate_avg or (self.done_frames / elapsed)
        fps_display = self.rate_cur or fps_for_eta
        remaining = max(0, self.total_frames - self.done_frames)
        eta_sec = int(remaining / max(fps_for_eta, 0.1))
        return {
            "done": self.done_frames,
            "total": self.total_frames,
            "fps_cur": round(fps_display, 1),
            "fps_avg": round(fps_for_eta, 1),
            "eta": eta_sec,
        }


def _job_chunk_dir(source_faces: list[str], target_video: str, start_f: int, end_f: int, swap_dict: dict, exp_dict: dict, chunks_root: Path | None = None) -> Path:
    key_obj = {
        "faces": [str(Path(f).resolve()) for f in source_faces],
        "video": str(Path(target_video).resolve()),
        "start": start_f,
        "end": end_f,
        "swap": swap_dict,
        "enc": exp_dict.get("encoder"),
        "preset": exp_dict.get("nvenc_preset"),
        "qual": exp_dict.get("quality"),
        "scale": exp_dict.get("output_scale"),
        "chunk_frames": exp_dict.get("chunk_frames", 300),
    }
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    root = chunks_root if chunks_root is not None else CHUNKS_CACHE_DIR
    return root / digest


def _concat_chunks_and_mux(
    chunk_files: list[Path],
    output_path: Path,
    source_video: str,
    start_time: float,
    stop_time: float,
    keep_audio: bool,
) -> Path:
    ff = find_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not ff:
        raise RuntimeError("ffmpeg not found for concatenating chunks.")

    list_file = chunk_files[0].parent / "_concat_list.txt"
    with list_file.open("w", encoding="utf-8") as lf:
        for cf in chunk_files:
            escaped = str(cf.resolve()).replace("\\", "/").replace("'", "'\\''")
            lf.write(f"file '{escaped}'\n")

    mov_flags = "+faststart+disable_chpl+write_colr+negative_cts_offsets"
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_file)]
    if keep_audio:
        # Try lossless audio stream copy first (zero AAC priming drift/clicks)
        cmd_copy = cmd + [
            "-ss", f"{max(0.0, start_time):.6f}", "-to", f"{stop_time:.6f}", "-i", str(source_video),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-c:a", "copy", "-shortest",
            "-movflags", mov_flags, str(output_path),
        ]
        proc = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and output_path.is_file():
            return output_path
        cmd += ["-ss", f"{max(0.0, start_time):.6f}", "-to", f"{stop_time:.6f}", "-i", str(source_video)]
        cmd += ["-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-c:v", "copy"]
    cmd += ["-movflags", mov_flags, str(output_path)]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not output_path.is_file():
        cmd_no_audio = [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c:v", "copy", "-movflags", mov_flags, str(output_path)]
        subprocess.run(cmd_no_audio, check=True)
    return output_path


class _HwFrameReader:
    """Hybrid FFmpeg hardware decode reader (Intel QSV preferred, NVDEC fallback).

    Preserves 2-stage hybrid accurate seeking (`-ss` before `-i` + fine seek)
    so chunk seams never drift, and falls back silently to `cv2.VideoCapture`
    when hardware decoding is disabled or unsupported (e.g., 10-bit 4:2:2).
    """

    def __init__(
        self,
        video_path: str,
        start_frame: int,
        num_frames: int,
        width: int,
        height: int,
        fps: float,
        prefs=None,
    ):
        self._proc: subprocess.Popen | None = None
        self._frame_bytes = width * height * 3
        self._w = width
        self._h = height
        self._ok = False
        self.decoder_label = "CPU"

        if prefs is not None and not getattr(prefs, "hw_decode_enabled", True):
            return
        ff = find_ffmpeg()
        if not ff or self._frame_bytes <= 0:
            return

        caps = probe_hw_decoders()
        codec_hint = detect_video_codec(video_path)
        is_hevc = codec_hint == "hevc"
        want_qsv = True if prefs is None else bool(getattr(prefs, "hw_decode_intel_qsv", True))
        want_nvdec = True if prefs is None else bool(getattr(prefs, "hw_decode_nvidia_nvdec", True))

        candidates: list[tuple[str, str, str]] = []
        if is_hevc:
            if want_qsv and caps.get("hevc_qsv"):
                candidates.append(("qsv", "hevc_qsv", "QSV"))
            if want_nvdec and caps.get("hevc_cuvid"):
                candidates.append(("cuda", "hevc_cuvid", "NVDEC"))
        else:
            if want_qsv and caps.get("h264_qsv"):
                candidates.append(("qsv", "h264_qsv", "QSV"))
            if want_nvdec and caps.get("h264_cuvid"):
                candidates.append(("cuda", "h264_cuvid", "NVDEC"))
            # Also probe alternate codec if container header detection was empty
            if not codec_hint:
                if want_qsv and caps.get("hevc_qsv"):
                    candidates.append(("qsv", "hevc_qsv", "QSV"))
                if want_nvdec and caps.get("hevc_cuvid"):
                    candidates.append(("cuda", "hevc_cuvid", "NVDEC"))

        start_sec = max(0.0, float(start_frame) / max(fps, 1e-3))
        fast_seek = max(0.0, start_sec - 2.0) if start_sec > 2.0 else 0.0
        precise_seek = max(0.0, start_sec - fast_seek)
        for hwaccel, dec, label in candidates:
            cmd = [
                ff, "-hide_banner", "-loglevel", "error",
                "-hwaccel", hwaccel, "-c:v", dec,
            ]
            if fast_seek > 0.0:
                cmd += ["-ss", f"{fast_seek:.6f}"]
            cmd += ["-i", str(video_path)]
            if precise_seek > 0.0:
                cmd += ["-ss", f"{precise_seek:.6f}"]
            cmd += [
                "-frames:v", str(max(1, num_frames)),
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "pipe:1",
            ]
            proc = None
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self._frame_bytes * 2)
                raw = proc.stdout.read(self._frame_bytes) if proc.stdout else b""
                if len(raw) == self._frame_bytes:
                    self._proc = proc
                    self._first = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
                    self._ok = True
                    self.decoder_label = label
                    log_info(f"HW decode active: {label}/{dec} ({width}x{height} from frame {start_frame})")
                    return
                if proc.stdout:
                    proc.stdout.close()
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                if proc is not None:
                    try:
                        if proc.stdout:
                            proc.stdout.close()
                    except Exception:
                        pass
                    try:
                        proc.terminate()
                        proc.wait(timeout=2)
                    except Exception:
                        pass

    @property
    def active(self) -> bool:
        return self._ok

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._ok or self._proc is None or self._proc.stdout is None:
            return False, None
        if self._first is not None:
            f = self._first
            self._first = None
            return True, f
        raw = self._proc.stdout.read(self._frame_bytes)
        if len(raw) != self._frame_bytes:
            return False, None
        return True, np.frombuffer(raw, dtype=np.uint8).reshape((self._h, self._w, 3)).copy()

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdout:
                    self._proc.stdout.close()
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None
        self._ok = False


# Backwards-compatible alias
_NvdecFrameReader = _HwFrameReader


def _process_segment(
    engine: FaceSwapperEngine,
    atlas,
    cap: cv2.VideoCapture,
    seg_start: int,
    seg_end: int,
    out_file: Path,
    width: int,
    height: int,
    out_w: int,
    out_h: int,
    fps: float,
    fps_str: str,
    swap_cfg: SwapSettings,
    exp_cfg: ExportSettings,
    cancel_event: mp.Event,
    on_frame_done,
    pause_event: mp.Event | None = None,
    preroll_frames: int = 12,
    video_path: str | None = None,
    prefs=None,
) -> tuple[bool, int, str]:
    # Non-encoded pre-roll warm-up prevents tracker / OneEuro / LAB EMA pops at chunk seams!
    roll_start = max(0, seg_start - preroll_frames) if seg_start > 0 else 0
    total_read = max(1, seg_end - roll_start + 1)

    nvdec: _HwFrameReader | None = None
    if video_path:
        nvdec = _HwFrameReader(video_path, roll_start, total_read, width, height, fps, prefs=prefs)
        if not nvdec.active:
            nvdec = None
    if nvdec is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, roll_start)

    writer = BufferedVideoWriter(
        output_path=out_file,
        width=out_w,
        height=out_h,
        fps=fps,
        encoder=exp_cfg.encoder,
        quality=exp_cfg.quality,
        nvenc_preset=exp_cfg.nvenc_preset,
        fps_str=fps_str,
        queue_size=4,
    )
    enc_label = writer.encoder_label
    dt = 1.0 / fps
    batch_sz = 4 if getattr(exp_cfg, "batch_export", False) else 1

    # Tight bounded queue for 16 GB RAM safety (especially important for 4K frames)
    decode_q: queue.Queue = queue.Queue(maxsize=6)
    stop_decode = threading.Event()

    def _decoder_loop() -> None:
        try:
            for f_idx in range(roll_start, seg_end + 1):
                if stop_decode.is_set() or cancel_event.is_set():
                    break
                ok, frame_bgr = nvdec.read() if nvdec is not None else cap.read()
                if not ok or frame_bgr is None:
                    break
                while not stop_decode.is_set() and not cancel_event.is_set():
                    try:
                        decode_q.put((f_idx, frame_bgr), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        finally:
            if nvdec is not None:
                nvdec.close()
            decode_q.put(None)

    dec_thread = threading.Thread(target=_decoder_loop, daemon=True)
    dec_thread.start()

    count = 0

    def _flush_batch(pending: list[tuple[int, np.ndarray]]) -> None:
        nonlocal count
        if not pending:
            return
        frames = [p[1] for p in pending]
        if batch_sz > 1 and len(frames) > 1:
            outs = engine.swap_batch(frames, atlas, swap_cfg, dt=dt, in_place=True, batch_size=batch_sz)
        else:
            outs = [engine.swap_frame(f, atlas, swap_cfg, dt=dt, in_place=True) for f in frames]
        for (f_idx, _orig), (swapped, meta) in zip(pending, outs):
            if f_idx < seg_start:
                continue
            if out_w != width or out_h != height:
                swapped = cv2.resize(swapped, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(swapped)
            count += 1
            on_frame_done(meta, enc_label)
        pending.clear()

    pending_batch: list[tuple[int, np.ndarray]] = []
    try:
        while True:
            if cancel_event.is_set():
                stop_decode.set()
                dec_thread.join(timeout=2)
                writer.finalize(cancel=True)
                return False, count, enc_label

            # Clean Pause / Resume (waits without tearing down TRT engines!)
            if pause_event is not None:
                while not pause_event.is_set() and not cancel_event.is_set():
                    time.sleep(0.1)
                if cancel_event.is_set():
                    stop_decode.set()
                    dec_thread.join(timeout=2)
                    writer.finalize(cancel=True)
                    return False, count, enc_label

            item = decode_q.get()
            if item is None:
                break
            pending_batch.append(item)
            if len(pending_batch) >= batch_sz:
                _flush_batch(pending_batch)

        _flush_batch(pending_batch)
        stop_decode.set()
        dec_thread.join(timeout=2)
        writer.finalize(keep_audio=False, cancel=False)
        return True, count, enc_label
    except Exception:
        stop_decode.set()
        dec_thread.join(timeout=2)
        writer.finalize(cancel=True)
        raise


def export_worker_main(
    job_id: str,
    source_face_paths: list[str] | str,
    target_video_path: str,
    output_path: str,
    swap_dict: dict[str, Any],
    export_dict: dict[str, Any],
    event_queue: mp.Queue,
    cancel_event: mp.Event,
    pause_event: mp.Event | None = None,
) -> None:
    t_start = time.perf_counter()
    engine: FaceSwapperEngine | None = None
    cap: cv2.VideoCapture | None = None

    def emit(payload: dict[str, Any]) -> None:
        payload["job_id"] = job_id
        try:
            event_queue.put(payload)
        except Exception:
            pass

    try:
        faces = [source_face_paths] if isinstance(source_face_paths, str) else list(source_face_paths)
        swap_cfg = SwapSettings(**swap_dict)
        exp_cfg = ExportSettings(**export_dict)
        prefs = load_preferences()
        if not prefs.hw_encode_nvenc and exp_cfg.encoder in ("nvenc_h264", "nvenc_hevc"):
            exp_cfg.encoder = "x264_cpu"

        emit({"type": "status", "stage": "Loading models & Face Atlas…"})
        log_info(f"Worker start job={job_id} video={target_video_path} ep={swap_cfg.execution_provider}")
        engine = FaceSwapperEngine(
            use_trt=swap_cfg.use_trt,
            vram_budget_mb=swap_cfg.vram_budget_mb,
            execution_provider=swap_cfg.execution_provider,
        )
        atlas, cache_hits = engine.build_face_atlas(faces)
        emit({"type": "status", "stage": f"Face Atlas ready ({atlas.summary()}, {cache_hits} cached). Opening video…"})

        cap = cv2.VideoCapture(target_video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open target video: {target_video_path}")

        try:
            total_video_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if fps <= 0:
                fps = 30.0
            fps_frac = Fraction(fps).limit_denominator(1001)
            fps_str = f"{fps_frac.numerator}/{fps_frac.denominator}"
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            scale = max(0.25, min(1.0, float(exp_cfg.output_scale or 1.0)))
            out_w = max(2, (int(round(width * scale)) // 2) * 2)
            out_h = max(2, (int(round(height * scale)) // 2) * 2)

            start_f = max(0, min(total_video_frames - 1, int(exp_cfg.start_frame)))
            end_f = int(exp_cfg.end_frame)
            if end_f < 0 or end_f >= total_video_frames or end_f < start_f:
                end_f = total_video_frames - 1
            total_to_process = max(1, end_f - start_f + 1)

            use_chunks = bool(exp_cfg.chunked_resume and total_to_process > max(60, int(exp_cfg.chunk_frames)))
            chunk_size = max(60, int(exp_cfg.chunk_frames))

            if use_chunks:
                chunks_root = Path(prefs.cache_dir) / "chunks"
                chunk_dir = _job_chunk_dir(faces, target_video_path, start_f, end_f, swap_dict, export_dict, chunks_root=chunks_root)
                chunk_dir.mkdir(parents=True, exist_ok=True)
                segments = [(s, min(end_f, s + chunk_size - 1)) for s in range(start_f, end_f + 1, chunk_size)]
            else:
                chunk_dir = None
                segments = [(start_f, end_f)]

            emit({
                "type": "started",
                "total": total_to_process,
                "encoder": "NVENC H.264" if exp_cfg.encoder == "nvenc_h264" else exp_cfg.encoder,
                "output_path": str(Path(output_path)),
            })

            done_total = 0
            resumed_frames = 0
            last_emit = 0.0
            rate_tracker = ExportRateTracker(total_to_process)
            chunk_files: list[Path] = []
            engine.reset_temporal_state()

            for seg_idx, (s_f, e_f) in enumerate(segments):
                seg_len = e_f - s_f + 1
                if use_chunks and chunk_dir is not None:
                    seg_file = chunk_dir / f"seg_{seg_idx:04d}.mp4"
                    done_marker = chunk_dir / f"seg_{seg_idx:04d}.done"
                    if seg_file.is_file() and done_marker.is_file() and seg_file.stat().st_size > 1000:
                        chunk_files.append(seg_file)
                        done_total += seg_len
                        resumed_frames += seg_len
                        emit({
                            "type": "progress",
                            "done": done_total,
                            "total": total_to_process,
                            "fps": 0.0,
                            "eta": 0.0,
                            "restorer": f"resumed chunk {seg_idx + 1}/{len(segments)}",
                            "detect_mode": "skip",
                            "vram_mb": get_vram_usage_mb()[0],
                        })
                        continue
                else:
                    out_p = Path(output_path)
                    seg_file = out_p.with_name(f"{out_p.stem}_seg_only{out_p.suffix}")
                    done_marker = None

                def _on_frame(meta: dict, enc_label: str) -> None:
                    nonlocal done_total, last_emit
                    done_total += 1
                    stats = rate_tracker.step(1)
                    now = time.perf_counter()
                    if (now - last_emit) >= 0.12 or done_total == 1 or done_total >= total_to_process:
                        last_emit = now
                        emit({
                            "type": "progress",
                            "done": done_total,
                            "total": total_to_process,
                            "fps": stats["fps_cur"],
                            "fps_avg": stats["fps_avg"],
                            "eta": stats["eta"],
                            "restorer": meta.get("restorer", "none"),
                            "detect_mode": meta.get("detect_mode", "full"),
                            "vram_mb": get_vram_usage_mb()[0],
                            "encoder": enc_label,
                        })

                completed, _cnt, _enc = _process_segment(
                    engine, atlas, cap, s_f, e_f, seg_file,
                    width, height, out_w, out_h, fps, fps_str,
                    swap_cfg, exp_cfg, cancel_event, _on_frame,
                    pause_event=pause_event,
                    video_path=target_video_path,
                    prefs=prefs,
                )
                if not completed:
                    emit({
                        "type": "finished",
                        "ok": False,
                        "canceled": True,
                        "message": (
                            f"Canceled — {len(chunk_files)} chunk(s) saved for resume."
                            if (use_chunks and chunk_files)
                            else "Canceled by user."
                        ),
                        "elapsed": time.perf_counter() - t_start,
                    })
                    return

                if done_marker is not None:
                    done_marker.write_text("ok", encoding="utf-8")
                chunk_files.append(seg_file)

            emit({"type": "status", "stage": "Merging chunks & muxing audio…"})
            start_time = start_f / fps
            stop_time = (end_f + 1) / fps
            final_file = _concat_chunks_and_mux(
                chunk_files, Path(output_path), target_video_path, start_time, stop_time, exp_cfg.keep_audio
            )

            # Cleanup temp chunk folder / single temp file
            if chunk_dir is not None and chunk_dir.is_dir():
                shutil.rmtree(chunk_dir, ignore_errors=True)
            else:
                for cf in chunk_files:
                    if cf.is_file() and cf != final_file:
                        try:
                            cf.unlink()
                        except OSError:
                            pass

            # Enforce portable media cache policy after export completion (never touches trt_cache/models)
            try:
                enforce_cache_policy(prefs)
            except Exception:
                pass

            emit({
                "type": "finished",
                "ok": True,
                "canceled": False,
                "output_path": str(final_file),
                "message": f"Saved {final_file.name}",
                "elapsed": time.perf_counter() - t_start,
            })
            log_info(f"Worker finished job={job_id} -> {final_file} ({time.perf_counter() - t_start:.1f}s)")
        finally:
            if cap is not None:
                cap.release()
    except Exception as exc:
        tb = traceback.format_exc()
        log_error(f"Worker error job={job_id}: {exc}\n{tb}")
        emit({
            "type": "finished",
            "ok": False,
            "canceled": False,
            "message": f"{type(exc).__name__}: {exc}",
            "elapsed": time.perf_counter() - t_start,
        })
    finally:
        if engine is not None:
            try:
                engine.models.unload_all()
            except Exception:
                pass


class ExportJobHandle:
    """Thin parent-side handle managing one running worker process."""

    def __init__(
        self,
        job_id: str,
        source_faces: list[str] | str,
        target_video: str,
        output_path: str,
        swap_cfg: SwapSettings,
        exp_cfg: ExportSettings,
    ):
        self.job_id = job_id
        self.ctx = mp.get_context("spawn")
        self.event_queue: mp.Queue = self.ctx.Queue()
        self.cancel_event: mp.Event = self.ctx.Event()
        self.pause_event: mp.Event = self.ctx.Event()
        self.pause_event.set()  # set = running, cleared = paused
        self.is_paused = False
        self.process = self.ctx.Process(
            target=export_worker_main,
            args=(
                job_id,
                source_faces,
                target_video,
                output_path,
                asdict(swap_cfg),
                asdict(exp_cfg),
                self.event_queue,
                self.cancel_event,
                self.pause_event,
            ),
            daemon=True,
        )

    def start(self) -> None:
        self.process.start()

    def toggle_pause(self) -> bool:
        """Toggle pause state. Returns True if now paused."""
        if self.is_paused:
            self.pause_event.set()
            self.is_paused = False
        else:
            self.pause_event.clear()
            self.is_paused = True
        return self.is_paused

    def cancel(self) -> None:
        self.pause_event.set()  # wake worker if paused so it exits promptly
        self.cancel_event.set()

    def is_alive(self) -> bool:
        return self.process.is_alive()

    def terminate(self) -> None:
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=3)
