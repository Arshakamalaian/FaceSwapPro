"""Fast, non-blocking video writer with double-buffered NVENC H.264 / HEVC encoding.

Frames are pushed from the swap loop into a bounded queue consumed by a
dedicated writer thread so disk I/O and encoding never stall GPU inference.
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.session_logger import log_error, log_info, log_warning


@lru_cache(maxsize=1)
def get_gpu_adapter_name() -> str:
    """Detect primary CUDA GPU adapter name safely (Qt-free)."""
    try:
        import torch
        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return "CPU (no CUDA adapter detected)"


@lru_cache(maxsize=1)
def probe_hw_decoders() -> dict[str, bool]:
    """Probe FFmpeg Intel QSV and NVIDIA NVDEC decoders once per session.

    Uses a lightweight runtime decode probe on an in-memory 1-frame lavfi stream
    (falls back to `-decoders` check for codec listing) so unavailable runtimes
    like missing Intel MediaSDK/oneVPL don't report false positives.
    """
    ff = find_ffmpeg()
    caps = {
        "h264_qsv": False,
        "hevc_qsv": False,
        "h264_cuvid": False,
        "hevc_cuvid": False,
    }
    if not ff:
        return caps

    listed = ""
    try:
        r_list = subprocess.run(
            [ff, "-hide_banner", "-decoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        listed = r_list.stdout or ""
    except Exception:
        listed = ""

    # Runtime probe for QSV and CUDA hwaccel availability by encoding 1 tiny frame -> piping into decoder
    def _runtime_probe(enc_codec: str, dec_codec: str, hwaccel: str) -> bool:
        if dec_codec not in listed:
            return False
        try:
            # Generate 1 raw bitstream frame into memory using libx264/libx265 or matching hw encoder
            gen_cmd = [
                ff, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.04",
                "-frames:v", "1", "-pix_fmt", "yuv420p",
                "-c:v", enc_codec,
                "-f", "hevc" if "hevc" in dec_codec else "h264",
                "pipe:1",
            ]
            gen = subprocess.run(gen_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5)
            if gen.returncode != 0 or not gen.stdout:
                return False
            dec_cmd = [
                ff, "-hide_banner", "-loglevel", "error",
                "-hwaccel", hwaccel,
                "-c:v", dec_codec,
                "-f", "hevc" if "hevc" in dec_codec else "h264",
                "-i", "pipe:0",
                "-frames:v", "1",
                "-f", "null", "-",
            ]
            dec = subprocess.run(dec_cmd, input=gen.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            return dec.returncode == 0
        except Exception:
            return False

    caps["h264_qsv"] = _runtime_probe("h264_qsv", "h264_qsv", "qsv") or _runtime_probe("libx264", "h264_qsv", "qsv")
    caps["hevc_qsv"] = _runtime_probe("hevc_qsv", "hevc_qsv", "qsv") or _runtime_probe("libx265", "hevc_qsv", "qsv")
    caps["h264_cuvid"] = _runtime_probe("h264_nvenc", "h264_cuvid", "cuda") or _runtime_probe("libx264", "h264_cuvid", "cuda")
    caps["hevc_cuvid"] = _runtime_probe("hevc_nvenc", "hevc_cuvid", "cuda") or _runtime_probe("libx265", "hevc_cuvid", "cuda")
    log_info(f"HW decoder probe: {caps}")
    return caps


def select_hw_decoder(codec_hint: str | None = None, prefs=None) -> tuple[str | None, str | None, str]:
    """Select preferred hardware decoder obeying user Preferences.

    Returns (hwaccel, ffmpeg_decoder, human_label), e.g.:
      ("qsv", "h264_qsv", "QSV")
      ("cuda", "h264_cuvid", "NVDEC")
      (None, None, "CPU")
    """
    hw_enabled = True if prefs is None else bool(getattr(prefs, "hw_decode_enabled", True))
    want_qsv = True if prefs is None else bool(getattr(prefs, "hw_decode_intel_qsv", True))
    want_nvdec = True if prefs is None else bool(getattr(prefs, "hw_decode_nvidia_nvdec", True))
    if not hw_enabled:
        return None, None, "CPU"

    caps = probe_hw_decoders()
    hint = (codec_hint or "").lower()
    is_hevc = any(k in hint for k in ("hevc", "h265", "hvc1", "hev1"))

    order = (
        (("qsv", "hevc_qsv", "QSV"), ("cuda", "hevc_cuvid", "NVDEC"))
        if is_hevc
        else (("qsv", "h264_qsv", "QSV"), ("cuda", "h264_cuvid", "NVDEC"))
    )
    for hwaccel, dec, label in order:
        if label == "QSV" and not want_qsv:
            continue
        if label == "NVDEC" and not want_nvdec:
            continue
        if caps.get(dec, False):
            return hwaccel, dec, label
    return None, None, "CPU"


def detect_video_codec(video_path: str) -> str:
    """Quickly detect video codec name (e.g. 'h264', 'hevc') using ffmpeg header output."""
    ff = find_ffmpeg()
    if not ff or not video_path or not os.path.isfile(video_path):
        return ""
    try:
        r = subprocess.run(
            [ff, "-hide_banner", "-i", str(video_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
        )
        txt = (r.stderr or "").lower()
        for line in txt.splitlines():
            if "video:" in line:
                if "hevc" in line or "h265" in line or "hvc1" in line:
                    return "hevc"
                if "h264" in line or "avc1" in line:
                    return "h264"
                break
    except Exception:
        pass
    return ""


def bt709_decode_filter(video_path: str, width: int, height: int) -> list[str]:
    """Force BT.709 decode matrix for untagged HD sources (prevents BT.601 green shift).

    NOTE: Call ONCE per job (not per chunk) to avoid repeated ffmpeg spawns.
    """
    ff = find_ffmpeg()
    if not ff or min(width, height) < 720:
        return []
    try:
        r = subprocess.run(
            [ff, "-hide_banner", "-i", str(video_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=6,
        )
    except Exception:
        return []
    line = next((l for l in (r.stderr or "").lower().splitlines() if "video:" in l), "")
    m = re.search(r"(?:yuv|nv12|p010)[a-z0-9]*\(([^)]*)\)", line)
    tags = m.group(1) if m else ""
    if any(t in tags for t in ("bt709", "bt470", "smpte", "bt2020", "fcc")):
        return []
    return ["-vf", "scale=in_color_matrix=bt709"]


def log_hardware_diagnostics(prefs=None) -> dict[str, object]:
    """Log GPU adapter, probed decoders/encoders, and active selection at startup."""
    adapter = get_gpu_adapter_name()
    dec_caps = probe_hw_decoders()
    enc_caps = probe_nvenc_caps()
    _hw, _dec, active_dec = select_hw_decoder("h264", prefs=prefs)
    want_nvenc = True if prefs is None else bool(getattr(prefs, "hw_encode_nvenc", True))
    active_enc = "NVENC" if (want_nvenc and enc_caps.get("nvenc_h264")) else "x264"
    info = {
        "gpu_adapter": adapter,
        "decoders": dec_caps,
        "encoders": enc_caps,
        "active_decoder": active_dec,
        "active_encoder": active_enc,
    }
    log_info(
        f"Hardware diagnostics | GPU: {adapter} | Decoder: {active_dec} "
        f"(QSV={dec_caps.get('h264_qsv') or dec_caps.get('hevc_qsv')}, "
        f"NVDEC={dec_caps.get('h264_cuvid') or dec_caps.get('hevc_cuvid')}) | "
        f"Encoder: {active_enc} (NVENC H264={enc_caps.get('nvenc_h264')}, HEVC={enc_caps.get('nvenc_hevc')})"
    )
    return info


@lru_cache(maxsize=1)
def probe_nvenc_caps() -> dict[str, bool]:
    """Probe NVENC encoder availability once (HandBrake nvenc_common style)."""
    ff = find_ffmpeg()
    caps = {"nvenc_h264": False, "nvenc_hevc": False}
    if not ff:
        return caps
    for key, codec in (("nvenc_h264", "h264_nvenc"), ("nvenc_hevc", "hevc_nvenc")):
        cmd = [
            ff, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.04",
            "-frames:v", "1", "-c:v", codec, "-f", "null", "-",
        ]
        try:
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            caps[key] = (r.returncode == 0)
        except Exception:
            caps[key] = False
    return caps


def find_ffmpeg() -> str | None:
    """Locate ffmpeg from PATH or imageio-ffmpeg."""
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return None


def _build_ffmpeg_cmd(
    ffmpeg_exe: str,
    encoder: str,
    width: int,
    height: int,
    fps: float,
    quality: int,
    out_path: str,
    nvenc_preset: str = "p3",
    fps_str: str | None = None,
) -> tuple[list[str], str]:
    q = max(0, min(50, int(quality)))
    preset = nvenc_preset if nvenc_preset in ("p1", "p2", "p3", "p4", "p5", "p6", "p7") else "p3"
    rate = fps_str or f"{fps:.6f}"
    # Explicit BT.709 conversion prevents silent BT.601 green/desaturated shifts on HD players.
    vf = "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv"
    color_flags = [
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        "-video_track_timescale", "90000",
        "-movflags", "+faststart+disable_chpl+write_colr+negative_cts_offsets",
    ]
    base = [
        ffmpeg_exe,
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", rate,
        "-i", "pipe:",
        "-an",
        "-vf", vf,
    ]
    qp_i = max(0, q - 2)
    qp_p = q
    qp_b = min(51, q + 2)
    if encoder == "nvenc_h264":
        return base + [
            "-c:v", "h264_nvenc", "-preset", preset, "-rc", "vbr",
            "-cq", str(q), "-b:v", "0",
            "-init_qpI", str(qp_i), "-init_qpP", str(qp_p), "-init_qpB", str(qp_b),
            "-forced-idr", "1",
        ] + color_flags + [out_path], f"NVENC H.264 ({preset})"
    if encoder == "nvenc_hevc":
        return base + [
            "-c:v", "hevc_nvenc", "-preset", preset, "-rc", "vbr",
            "-cq", str(q), "-b:v", "0",
            "-init_qpI", str(qp_i), "-init_qpP", str(qp_p), "-init_qpB", str(qp_b),
            "-forced-idr", "1",
        ] + color_flags + [out_path], f"NVENC HEVC ({preset})"
    x264_preset = "veryfast" if preset in ("p1", "p2") else ("faster" if preset in ("p3", "p4") else "medium")
    return base + [
        "-c:v", "libx264", "-preset", x264_preset, "-crf", str(q),
    ] + color_flags + [out_path], f"x264 CPU ({x264_preset})"


class BufferedVideoWriter:
    """Async double-buffered writer thread wrapping ffmpeg (NVENC/x264) or OpenCV."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float,
        encoder: str = "nvenc_h264",
        quality: int = 20,
        nvenc_preset: str = "p3",
        fps_str: str | None = None,
        queue_size: int = 8,
    ):
        self.final_path = Path(output_path)
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_path = self.final_path.with_name(f"{self.final_path.stem}_temp{self.final_path.suffix}")
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if fps > 0 else 30.0
        self.fps_str = fps_str
        self.encoder = encoder
        self.quality = int(quality)
        self.nvenc_preset = nvenc_preset
        self.encoder_label = ""

        self._q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(2, queue_size))
        self._error: str | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._proc: subprocess.Popen | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self._thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._closed = False

        self._open()

    def _drain_stderr(self, pipe) -> None:
        """Continuously drain ffmpeg stderr to prevent Windows 4 KB pipe deadlocks."""
        try:
            for raw_line in iter(pipe.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_tail.append(line)
                    log_error(f"[ffmpeg] {line}")
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _open(self) -> None:
        if self.encoder == "opencv_mp4v":
            self._cv_writer = cv2.VideoWriter(
                str(self.temp_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )
            if not self._cv_writer.isOpened():
                raise RuntimeError(f"Failed to open OpenCV VideoWriter: {self.temp_path}")
            self.encoder_label = "OpenCV mp4v"
        else:
            ff = find_ffmpeg()
            if not ff:
                raise RuntimeError("ffmpeg not found (install imageio-ffmpeg or select OpenCV).")
            candidates = [self.encoder]
            if self.encoder in ("nvenc_h264", "nvenc_hevc"):
                candidates.append("x264_cpu")

            last_err = ""
            for cand in candidates:
                cmd, label = _build_ffmpeg_cmd(
                    ff, cand, self.width, self.height, self.fps, self.quality, str(self.temp_path),
                    nvenc_preset=self.nvenc_preset, fps_str=self.fps_str,
                )
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
                # Poll briefly for startup failure instead of sleeping unconditionally 80ms
                for _ in range(4):
                    time.sleep(0.015)
                    if proc.poll() is not None:
                        break
                if proc.poll() is None:
                    self._proc = proc
                    self.encoder_label = label
                    break
                last_err = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
            if self._proc is None:
                raise RuntimeError(f"Could not start encoder ({self.encoder}): {last_err}")

            # Start background stderr drain thread immediately so ffmpeg never deadlocks!
            if self._proc.stderr is not None:
                self._stderr_thread = threading.Thread(
                    target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
                )
                self._stderr_thread.start()
            log_info(f"Started writer: {self.encoder_label} {self.width}x{self.height} -> {self.final_path}")

        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

    def _writer_loop(self) -> None:
        while True:
            frame = self._q.get()
            if frame is None:
                break
            try:
                if self._proc is not None and self._proc.stdin is not None:
                    arr = np.ascontiguousarray(frame, dtype=np.uint8)
                    if arr.shape[1] != self.width or arr.shape[0] != self.height:
                        arr = cv2.resize(arr, (self.width, self.height))
                    self._proc.stdin.write(memoryview(arr).cast("B"))
                elif self._cv_writer is not None:
                    self._cv_writer.write(frame)
            except Exception as exc:
                self._error = str(exc)
                break

    def _put(self, item) -> bool:
        """Bounded put that exits cleanly if the writer thread died."""
        while self._thread is not None and self._thread.is_alive():
            try:
                self._q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._error or not self._put(frame_bgr):
            raise RuntimeError(f"Encoder write failed: {self._error or 'writer thread stopped'}")

    def finalize(self, *, source_audio_video: str | None = None, start_time: float = 0.0, stop_time: float | None = None, keep_audio: bool = True, cancel: bool = False) -> Path | None:
        if self._closed:
            return self.final_path if self.final_path.is_file() else None
        self._closed = True

        self._put(None)
        if self._thread is not None:
            self._thread.join(timeout=60)

        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=60)
            except Exception as exc:
                if not cancel:
                    self._error = self._error or f"ffmpeg did not exit cleanly: {exc}"
                try:
                    self._proc.kill()
                except Exception:
                    pass
            if not cancel and self._proc.returncode not in (0, None):
                self._error = self._error or f"ffmpeg exit code {self._proc.returncode}"
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2)
        if self._cv_writer is not None:
            self._cv_writer.release()

        if cancel or self._error:
            if self.temp_path.is_file():
                try:
                    self.temp_path.unlink()
                except OSError:
                    pass
            if self._error:
                tail = "\n".join(self._stderr_tail)
                detail = f"{self._error}\n{tail}".strip()
                raise RuntimeError(f"Encoder failed: {detail}")
            return None

        ff = find_ffmpeg()
        if not keep_audio or not source_audio_video or not ff:
            os.replace(self.temp_path, self.final_path)
            return self.final_path

        mov_flags = "+faststart+disable_chpl+write_colr+negative_cts_offsets"
        base_cmd = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(self.temp_path),
            "-ss", f"{max(0.0, start_time):.6f}",
        ]
        if stop_time is not None and stop_time > start_time:
            base_cmd += ["-to", f"{stop_time:.6f}"]
        base_cmd += [
            "-i", str(source_audio_video),
            "-map", "0:v:0", "-map", "1:a:0?",
            "-c:v", "copy",
        ]

        # Try lossless audio stream copy first (avoids AAC re-encode priming drift)
        cmd_copy = base_cmd + ["-c:a", "copy", "-movflags", mov_flags, "-shortest", str(self.final_path)]
        proc = subprocess.run(cmd_copy, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and self.final_path.is_file():
            try:
                self.temp_path.unlink()
            except OSError:
                pass
            return self.final_path

        # Fallback: re-encode audio to AAC if stream copy is incompatible with MP4
        cmd_aac = base_cmd + ["-c:a", "aac", "-b:a", "192k", "-movflags", mov_flags, "-shortest", str(self.final_path)]
        proc = subprocess.run(cmd_aac, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and self.final_path.is_file():
            try:
                self.temp_path.unlink()
            except OSError:
                pass
            return self.final_path

        log_error(f"Audio mux failed ({proc.stderr.strip()}); keeping silent video.")
        # Fallback: keep silent video rather than losing user's work
        os.replace(self.temp_path, self.final_path)
        return self.final_path
