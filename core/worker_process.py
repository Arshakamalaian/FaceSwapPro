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
from collections import deque
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import CHUNKS_CACHE_DIR, ExportSettings, MODELS_DIR, SwapSettings
from core.cache_manager import enforce_cache_policy
from core.face_swapper import FaceSwapperEngine
from core.model_manager import get_vram_usage_mb
from core.preferences import load_preferences
from core.session_logger import log_error, log_info, log_warning
from core.video_exporter import (
    BufferedVideoWriter,
    bt709_decode_filter,
    detect_video_codec,
    find_ffmpeg,
    probe_hw_decoders,
)
from core.zero_pipe_io import ZeroPipeNvdecDecoder, ZeroPipeNvencEncoder


def _read_exact_into(stream, buf: np.ndarray) -> bool:
    """Fill `buf` completely from an unbuffered (`bufsize=0`) Windows pipe stream.

    Mandatory with `bufsize=0`: raw `FileIO.readinto()` returns short reads (4-64 KB)
    instead of waiting for a full 1080p/4K frame.
    """
    mv = memoryview(buf).cast("B")
    total = len(mv)
    offset = 0
    while offset < total:
        n = stream.readinto(mv[offset:])
        if not n:
            return False
        offset += n
    return True


def _probe_video_meta(video_path: str) -> tuple[int, int, float, str, int]:
    """Read (width, height, fps, fps_str, total_frames) via PyAV (falls back to OpenCV)."""
    try:
        import av
        with av.open(video_path) as c:
            s = c.streams.video[0]
            w = int(s.codec_context.width)
            h = int(s.codec_context.height)
            rate = s.average_rate or s.base_rate
            if rate and float(rate) > 0:
                fps = float(rate)
                fps_str = f"{rate.numerator}/{rate.denominator}"
            else:
                fps = 30.0
                fps_str = "30/1"
            total = int(s.frames or 0)
            if total <= 0 and c.duration is not None:
                total = max(1, int(round((float(c.duration) / av.time_base) * fps)))
            # Apply rotation swap to reported dimensions (ffmpeg autorotates output)
            rot = 0
            for key in ("rotate", "rotation"):
                v = (s.metadata or {}).get(key)
                if v is not None:
                    rot = int(float(v)) % 360
                    break
            if rot in (90, 270):
                w, h = h, w
            if w > 0 and h > 0 and total > 0:
                return w, h, fps, fps_str, total
    except Exception:
        pass
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open target video: {video_path}")
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        frac = Fraction(fps).limit_denominator(1001)
        return (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps,
            f"{frac.numerator}/{frac.denominator}",
            total,
        )
    finally:
        cap.release()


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


def _model_fingerprints() -> dict[str, list[int]]:
    """Cheap size+mtime fingerprints so stale chunks are invalidated when models change."""
    out: dict[str, list[int]] = {}
    if MODELS_DIR.is_dir():
        for p in sorted(MODELS_DIR.glob("*.onnx")):
            try:
                st = p.stat()
                out[p.name] = [int(st.st_size), int(st.st_mtime)]
            except OSError:
                continue
    return out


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
        "models": _model_fingerprints(),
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
    color_tags = [
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
    ]
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(list_file)]
    if keep_audio:
        # Try lossless audio stream copy first (zero AAC priming drift/clicks)
        cmd_copy = cmd + [
            "-ss", f"{max(0.0, start_time):.6f}", "-to", f"{stop_time:.6f}", "-i", str(source_video),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy", "-c:a", "copy", "-shortest",
            *color_tags,
            "-movflags", mov_flags, str(output_path),
        ]
        proc = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and output_path.is_file():
            return output_path
        cmd += ["-ss", f"{max(0.0, start_time):.6f}", "-to", f"{stop_time:.6f}", "-i", str(source_video)]
        cmd += ["-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    else:
        cmd += ["-c:v", "copy"]
    cmd += [*color_tags, "-movflags", mov_flags, str(output_path)]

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
        codec_hint: str | None = None,
        color_vf: list[str] | None = None,
    ):
        self._proc: subprocess.Popen | None = None
        self._frame_bytes = width * height * 3
        self._first: np.ndarray | None = None
        self._stderr_tail: deque[str] = deque(maxlen=20)
        self._stderr_thread: threading.Thread | None = None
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
        if codec_hint is None:
            codec_hint = detect_video_codec(video_path)
        if color_vf is None:
            color_vf = bt709_decode_filter(video_path, width, height)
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
            vf_parts: list[str] = []
            if hwaccel == "qsv":
                # QSV outputs opaque `qsv` surfaces; MUST hwdownload to nv12 before rawvideo/scale.
                vf_parts.append("hwdownload,format=nv12")
            if len(color_vf) == 2 and color_vf[0] == "-vf":
                vf_parts.append(color_vf[1])
            vf_args = ["-vf", ",".join(vf_parts)] if vf_parts else []
            cmd += [
                "-frames:v", str(max(1, num_frames)),
                *vf_args,
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "pipe:1",
            ]
            proc = None
            err_tail: deque[str] = deque(maxlen=20)
            try:
                # bufsize=0 removes the 50 MB BufferedReader and hidden extra 4K copy;
                # _read_exact_into() loops to handle Windows pipe short reads safely.
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
                def _drain(pipe, tail=err_tail):
                    try:
                        for line in iter(pipe.readline, b""):
                            txt = line.decode("utf-8", errors="replace").rstrip()
                            if txt:
                                tail.append(txt)
                    except Exception:
                        pass
                    finally:
                        try:
                            pipe.close()
                        except Exception:
                            pass
                eth = threading.Thread(target=_drain, args=(proc.stderr,), daemon=True) if proc.stderr else None
                if eth is not None:
                    eth.start()
                first_buf = np.empty((height, width, 3), dtype=np.uint8)
                if proc.stdout is not None and _read_exact_into(proc.stdout, first_buf):
                    self._proc = proc
                    self._first = first_buf
                    self._stderr_tail = err_tail
                    self._stderr_thread = eth
                    self._ok = True
                    self.decoder_label = label
                    log_info(f"HW decode active: {label}/{dec} ({width}x{height} from frame {start_frame})")
                    return
                if proc.stdout:
                    proc.stdout.close()
                proc.terminate()
                proc.wait(timeout=2)
                if eth is not None:
                    eth.join(timeout=1)
                if err_tail:
                    log_warning(f"HW decode {label}/{dec} failed ({' | '.join(list(err_tail)[-4:])})")
            except Exception as exc:
                log_warning(f"HW decode {label}/{dec} exception: {exc}")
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
        log_warning("Falling back to CPU OpenCV decode for this segment.")

    @property
    def active(self) -> bool:
        return self._ok

    def read_into(self, dst: np.ndarray) -> bool:
        """Read next frame directly into pre-allocated `dst` buffer (zero-copy)."""
        if not self._ok or self._proc is None or self._proc.stdout is None:
            return False
        if self._first is not None:
            np.copyto(dst, self._first)
            self._first = None
            return True
        return _read_exact_into(self._proc.stdout, dst)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._ok or self._proc is None or self._proc.stdout is None:
            return False, None
        if self._first is not None:
            f, self._first = self._first, None
            return True, f
        frame = np.empty((self._h, self._w, 3), dtype=np.uint8)
        if not _read_exact_into(self._proc.stdout, frame):
            return False, None
        return True, frame

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdout:
                    self._proc.stdout.close()
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1)
            self._proc = None
        self._ok = False


# Backwards-compatible alias
_NvdecFrameReader = _HwFrameReader


def _process_segment_zero_pipe(
    engine: FaceSwapperEngine,
    atlas,
    zp_dec: ZeroPipeNvdecDecoder,
    seg_start: int,
    seg_end: int,
    out_file: Path,
    out_w: int,
    out_h: int,
    swap_cfg: SwapSettings,
    exp_cfg: ExportSettings,
    cancel_event: mp.Event,
    on_frame_done,
    pause_event: mp.Event | None = None,
    preroll_frames: int = 12,
) -> tuple[bool, int, str]:
    """3-stage zero-pipe GPU segment processor: NVDEC -> NV12-ROI GPU swap -> NVENC."""
    if preroll_frames > 0:
        engine.reset_temporal_state()
    roll_start = max(0, seg_start - preroll_frames) if seg_start > 0 else 0
    dt = 1.0 / max(1e-3, zp_dec.fps)
    out_hw = (out_h, out_w) if (out_h != zp_dec.height or out_w != zp_dec.width) else None

    zp_enc = ZeroPipeNvencEncoder(
        out_file,
        out_w,
        out_h,
        zp_dec.fps_frac,
        encoder=exp_cfg.encoder,
        preset=exp_cfg.nvenc_preset,
        quality=exp_cfg.quality,
    )
    if not zp_enc.active:
        raise RuntimeError("ZeroPipeNvencEncoder failed to initialize")
    enc_label = zp_enc.encoder_label

    dec_q: queue.Queue = queue.Queue(maxsize=3)
    enc_q: queue.Queue = queue.Queue(maxsize=3)
    stop_ev = threading.Event()
    errors: list[BaseException] = []

    def _offer(q: queue.Queue, item) -> None:
        while not stop_ev.is_set() and not cancel_event.is_set():
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _decode_worker() -> None:
        try:
            for f_idx in range(roll_start, seg_end + 1):
                if stop_ev.is_set() or cancel_event.is_set():
                    break
                t = zp_dec.get_frame(f_idx)
                if t is None:
                    break
                _offer(dec_q, (f_idx, t))
        except BaseException as exc:
            errors.append(exc)
        finally:
            _offer(dec_q, None)

    def _encode_worker() -> None:
        try:
            while not stop_ev.is_set():
                try:
                    item = enc_q.get(timeout=0.15)
                except queue.Empty:
                    if cancel_event.is_set():
                        break
                    continue
                if item is None:
                    break
                zp_enc.write(item)
        except BaseException as exc:
            errors.append(exc)

    dec_t = threading.Thread(target=_decode_worker, daemon=True)
    enc_t = threading.Thread(target=_encode_worker, daemon=True)
    dec_t.start()
    enc_t.start()

    count = 0
    try:
        while True:
            if cancel_event.is_set():
                stop_ev.set()
                dec_t.join(timeout=2)
                enc_t.join(timeout=2)
                zp_enc.finalize(cancel=True)
                return False, count, enc_label
            if pause_event is not None:
                while not pause_event.is_set() and not cancel_event.is_set():
                    time.sleep(0.1)
                if cancel_event.is_set():
                    stop_ev.set()
                    dec_t.join(timeout=2)
                    enc_t.join(timeout=2)
                    zp_enc.finalize(cancel=True)
                    return False, count, enc_label
            try:
                item = dec_q.get(timeout=0.2)
            except queue.Empty:
                if errors:
                    break
                continue
            if item is None:
                break
            f_idx, nv12_gpu = item
            out_nv12, meta = engine.swap_frame_nv12_gpu(
                nv12_gpu,
                zp_dec.height,
                zp_dec.width,
                atlas,
                swap_cfg,
                matrix=zp_dec.matrix,
                dt=dt,
                out_hw=out_hw,
            )
            if f_idx >= seg_start:
                _offer(enc_q, out_nv12)
                count += 1
                on_frame_done(meta, enc_label)

        _offer(enc_q, None)
        dec_t.join(timeout=5)
        enc_t.join(timeout=30)
        if errors:
            raise RuntimeError(f"ZeroPipe worker error: {errors[0]}") from errors[0]
        expected = seg_end - seg_start + 1
        allowed_short = 3 if seg_end >= zp_dec.num_frames - 1 else 0
        if count < expected - allowed_short:
            raise RuntimeError(f"ZeroPipe returned {count}/{expected} frames for {seg_start}-{seg_end}.")
        zp_enc.finalize(cancel=False)
        return True, count, enc_label
    except Exception:
        stop_ev.set()
        dec_t.join(timeout=2)
        enc_t.join(timeout=5)
        zp_enc.finalize(cancel=True)
        raise


def _process_segment(
    engine: FaceSwapperEngine,
    atlas,
    cap: cv2.VideoCapture | None,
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
    codec_hint: str | None = None,
    color_vf: list[str] | None = None,
    total_frames: int = 1 << 62,
    eof_tolerance: int = 3,
) -> tuple[bool, int, str]:
    # Only reset temporal state when actually re-reading pre-roll frames (chunk 0 or post-resume);
    # when running warm consecutive chunks (preroll_frames == 0), preserve smooth temporal state!
    if preroll_frames > 0:
        engine.reset_temporal_state()
    roll_start = max(0, seg_start - preroll_frames) if seg_start > 0 else 0
    total_read = max(1, seg_end - roll_start + 1)

    hw_reader: _HwFrameReader | None = None
    if video_path:
        hw_reader = _HwFrameReader(
            video_path, roll_start, total_read, width, height, fps,
            prefs=prefs, codec_hint=codec_hint, color_vf=color_vf,
        )
        if not hw_reader.active:
            hw_reader = None
    if hw_reader is None:
        if cap is None:
            if not video_path:
                raise RuntimeError("No video capture source available.")
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video for CPU decode fallback: {video_path}")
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
    if getattr(exp_cfg, "batch_export", False):
        log_warning("batch_export is disabled (FaceAtlas yaw SLERP breaks same_latent & wastes ~1.5 GB VRAM); using B=1.")
    batch_sz = 1

    # Tight bounded queue for 16 GB RAM safety (especially important for 4K frames)
    decode_q: queue.Queue = queue.Queue(maxsize=6)
    stop_decode = threading.Event()
    decode_error: list[BaseException] = []
    # Small recycle pool eliminates repeated 25 MB 4K allocations when hw_reader is active
    buf_pool: queue.Queue[np.ndarray] = queue.Queue()
    if hw_reader is not None and out_w == width and out_h == height:
        for _ in range(3):
            buf_pool.put(np.empty((height, width, 3), dtype=np.uint8))

    def _offer(item) -> None:
        while not stop_decode.is_set() and not cancel_event.is_set():
            try:
                decode_q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _decoder_loop() -> None:
        try:
            for f_idx in range(roll_start, seg_end + 1):
                if stop_decode.is_set() or cancel_event.is_set():
                    break
                if hw_reader is not None:
                    if out_w == width and out_h == height:
                        try:
                            frame_bgr = buf_pool.get_nowait()
                        except queue.Empty:
                            frame_bgr = np.empty((height, width, 3), dtype=np.uint8)
                        ok = hw_reader.read_into(frame_bgr)
                    else:
                        ok, frame_bgr = hw_reader.read()
                else:
                    assert cap is not None
                    ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                _offer((f_idx, frame_bgr))
        except BaseException as exc:
            decode_error.append(exc)
        finally:
            if hw_reader is not None:
                hw_reader.close()
            _offer(None)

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
        for (f_idx, orig_buf), (swapped, meta) in zip(pending, outs):
            if f_idx < seg_start:
                if hw_reader is not None and out_w == width and out_h == height:
                    buf_pool.put(orig_buf)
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

            try:
                item = decode_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            pending_batch.append(item)
            if len(pending_batch) >= batch_sz:
                _flush_batch(pending_batch)

        _flush_batch(pending_batch)
        stop_decode.set()
        dec_thread.join(timeout=2)
        if decode_error:
            raise RuntimeError(f"Decoder failed: {decode_error[0]}") from decode_error[0]
        # Never mark a short segment done (silently causes progressive A/V drift!)
        expected = seg_end - seg_start + 1
        allowed_short = eof_tolerance if seg_end >= total_frames - 1 else 0
        if count < expected - allowed_short:
            raise RuntimeError(
                f"Decoder returned {count}/{expected} frames for segment {seg_start}-{seg_end}."
            )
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

        width, height, fps, fps_str, total_video_frames = _probe_video_meta(target_video_path)
        codec_hint = detect_video_codec(target_video_path)
        color_vf = bt709_decode_filter(target_video_path, width, height)

        # Phase 2 Zero-Pipe GPU fast-path (PyNvVideoCodec NVDEC -> NV12-only-ROI -> NVENC)
        zp_dec: ZeroPipeNvdecDecoder | None = None
        can_zero_pipe = (
            swap_cfg.execution_provider not in ("cpu",)
            and exp_cfg.encoder in ("nvenc_h264", "nvenc_hevc")
            and swap_cfg.restorer_mode not in ("gfpgan512", "gpen512")
        )
        if can_zero_pipe:
            cand_zp = ZeroPipeNvdecDecoder(target_video_path)
            if cand_zp.active:
                zp_dec = cand_zp
                width, height = zp_dec.width, zp_dec.height
                fps = zp_dec.fps
                fps_str = f"{zp_dec.fps_frac.numerator}/{zp_dec.fps_frac.denominator}"
                if zp_dec.num_frames > 0:
                    total_video_frames = zp_dec.num_frames

        log_info(
            f"Video metadata: {width}x{height} {fps:.3f}fps ({fps_str}) frames={total_video_frames} "
            f"codec={codec_hint or 'unknown'} zero_pipe={zp_dec is not None} color_vf={color_vf or 'native'}"
        )

        try:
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
            if max(width, height) >= 3000 and chunk_size < 600:
                chunk_size = 600  # cut 4K chunk-respawn & seek overhead in half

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
            warm = False  # chunk 0 always cold-starts with pre-roll; sequential warm chunks skip it

            for seg_idx, (s_f, e_f) in enumerate(segments):
                seg_len = e_f - s_f + 1
                if use_chunks and chunk_dir is not None:
                    seg_file = chunk_dir / f"seg_{seg_idx:04d}.mp4"
                    done_marker = chunk_dir / f"seg_{seg_idx:04d}.done"
                    if seg_file.is_file() and done_marker.is_file() and seg_file.stat().st_size > 1000:
                        chunk_files.append(seg_file)
                        done_total += seg_len
                        resumed_frames += seg_len
                        rate_tracker.total_frames = max(1, total_to_process - resumed_frames)
                        warm = False  # next uncached chunk needs pre-roll warm-up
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

                preroll = 0 if warm else 12
                if zp_dec is not None:
                    try:
                        completed, _cnt, _enc = _process_segment_zero_pipe(
                            engine, atlas, zp_dec, s_f, e_f, seg_file,
                            out_w, out_h, swap_cfg, exp_cfg, cancel_event, _on_frame,
                            pause_event=pause_event, preroll_frames=preroll,
                        )
                    except Exception as zp_exc:
                        log_warning(f"ZeroPipe segment failed ({zp_exc}); falling back to FFmpeg pipe path.")
                        zp_dec.close()
                        zp_dec = None
                        completed, _cnt, _enc = _process_segment(
                            engine, atlas, cap, s_f, e_f, seg_file,
                            width, height, out_w, out_h, fps, fps_str,
                            swap_cfg, exp_cfg, cancel_event, _on_frame,
                            pause_event=pause_event,
                            preroll_frames=12,
                            video_path=target_video_path,
                            prefs=prefs,
                            codec_hint=codec_hint,
                            color_vf=color_vf,
                            total_frames=total_video_frames,
                        )
                else:
                    completed, _cnt, _enc = _process_segment(
                        engine, atlas, cap, s_f, e_f, seg_file,
                        width, height, out_w, out_h, fps, fps_str,
                        swap_cfg, exp_cfg, cancel_event, _on_frame,
                        pause_event=pause_event,
                        preroll_frames=preroll,
                        video_path=target_video_path,
                        prefs=prefs,
                        codec_hint=codec_hint,
                        color_vf=color_vf,
                        total_frames=total_video_frames,
                    )
                warm = True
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
            if zp_dec is not None:
                zp_dec.close()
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
                engine.close()
            except Exception:
                pass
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
