"""Fast, non-blocking video writer with double-buffered NVENC H.264 / HEVC encoding.

Frames are pushed from the swap loop into a bounded queue consumed by a
dedicated writer thread so disk I/O and encoding never stall GPU inference.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.session_logger import log_error, log_info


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
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                time.sleep(0.08)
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
                    self._proc.stdin.write(arr.tobytes())
                elif self._cv_writer is not None:
                    self._cv_writer.write(frame)
            except Exception as exc:
                self._error = str(exc)
                break

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._error:
            raise RuntimeError(f"Encoder write failed: {self._error}")
        self._q.put(frame_bgr)

    def finalize(self, *, source_audio_video: str | None = None, start_time: float = 0.0, stop_time: float | None = None, keep_audio: bool = True, cancel: bool = False) -> Path | None:
        if self._closed:
            return self.final_path if self.final_path.is_file() else None
        self._closed = True

        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout=60)

        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=60)
            except Exception:
                pass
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
