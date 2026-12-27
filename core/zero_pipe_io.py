"""Zero-pipe GPU video I/O using PyNvVideoCodec 2.1.0 (Qt-free).

Decodes directly into CUDA NV12 `(h*3//2, w)` uint8 tensors via DLPack (no CPU
`swscale`, no Windows anonymous pipes) and encodes directly from CUDA NV12
tensors via `CreateEncoder`, writing exact BT.709 MP4 segments with
`colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0`.
"""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

from core.gpu_ops import rotate_nv12_gpu
from core.nvc_compat import NVC_IMPORT_ERROR, NVC_OK, nvc
from core.session_logger import log_info, log_warning
from core.video_exporter import find_ffmpeg


def _probe_stream_info(video_path: str) -> dict[str, Any]:
    """Read rotation, color matrix, bit depth, exact rational FPS via PyAV once."""
    info: dict[str, Any] = {
        "rotation": 0,
        "matrix": "bt709",
        "codec": "",
        "fps_frac": Fraction(30, 1),
        "fps": 30.0,
        "is_10bit": False,
        "width": 0,
        "height": 0,
        "num_frames": 0,
    }
    try:
        import av
        with av.open(video_path) as c:
            s = c.streams.video[0]
            info["width"] = int(s.codec_context.width)
            info["height"] = int(s.codec_context.height)
            info["codec"] = str(s.codec_context.name or "").lower()
            pf = str(s.codec_context.pix_fmt or "").lower()
            info["is_10bit"] = any(k in pf for k in ("10", "12", "16", "p010"))
            rate = s.average_rate or s.base_rate
            if rate and float(rate) > 0:
                info["fps_frac"] = Fraction(rate.numerator, rate.denominator)
                info["fps"] = float(rate)
            info["num_frames"] = int(s.frames or 0)
            if info["num_frames"] <= 0 and c.duration is not None:
                info["num_frames"] = max(1, int(round((float(c.duration) / av.time_base) * info["fps"])))
            for key in ("rotate", "rotation"):
                v = (s.metadata or {}).get(key)
                if v is not None:
                    info["rotation"] = int(float(v)) % 360
                    break
            cs = getattr(s.codec_context, "colorspace", None)
            cs_s = str(cs).lower() if cs is not None else ""
            if "601" in cs_s or "470" in cs_s or "170" in cs_s:
                info["matrix"] = "bt601"
            elif "2020" in cs_s:
                info["matrix"] = "bt2020"
            else:
                info["matrix"] = "bt709"
    except Exception as exc:
        log_warning(f"PyAV stream probe warning: {exc}")
    return info


class _PlaneView:
    def __init__(self, t: torch.Tensor):
        self.__cuda_array_interface__ = {
            "shape": tuple(t.shape),
            "strides": tuple(s * t.element_size() for s in t.stride()),
            "typestr": "|u1",
            "data": (t.data_ptr(), False),
            "version": 3,
        }


class _NV12Surface:
    """Wrap contiguous `(h*3//2, w)` uint8 CUDA tensor for NVENC NV12 input."""

    def __init__(self, t: torch.Tensor, h: int, w: int):
        self.planes = [
            _PlaneView(t[:h].reshape(h, w, 1)),
            _PlaneView(t[h : h + h // 2].reshape(h // 2, w // 2, 2)),
        ]

    def cuda(self):
        return self.planes


class ZeroPipeNvdecDecoder:
    """Random-access NVDEC decoder returning upright contiguous CUDA NV12 tensors."""

    def __init__(self, video_path: str):
        self.video_path = str(video_path)
        self.active = False
        self.info = _probe_stream_info(self.video_path)
        self._dec = None
        self.width = 0
        self.height = 0
        self.coded_width = 0
        self.coded_height = 0
        self.rotation = int(self.info["rotation"])
        self.matrix = str(self.info["matrix"])
        self.fps_frac: Fraction = self.info["fps_frac"]
        self.fps = float(self.info["fps"])
        self.num_frames = int(self.info["num_frames"])

        if not NVC_OK or nvc is None:
            log_warning(f"ZeroPipeNvdec unavailable: {NVC_IMPORT_ERROR}")
            return
        if not torch.cuda.is_available():
            return
        if self.info["is_10bit"]:
            log_info("ZeroPipeNvdec skipped: 10-bit source detected (falling back cleanly).")
            return
        if self.info["codec"] not in ("h264", "hevc", "av1"):
            log_info(f"ZeroPipeNvdec skipped: codec={self.info['codec']}")
            return

        try:
            dec = nvc.SimpleDecoder(
                self.video_path,
                use_device_memory=True,
                decoder_cache_size=1,  # 1 = +332 MB on 4K (default 4 eats +3.3 GB VRAM!)
                output_color_type=nvc.OutputColorType.NATIVE,
            )
            meta = dec.get_stream_metadata()
            cw, ch = int(meta.width), int(meta.height)
            # Validate first frame dtype & exact 8-bit NV12 layout (guards against P010!)
            sample = torch.from_dlpack(dec[0])
            if sample.dtype != torch.uint8 or sample.numel() != (cw * ch * 3 // 2):
                log_warning(
                    f"ZeroPipeNvdec rejected surface dtype={sample.dtype} numel={sample.numel()} (expected uint8 NV12)"
                )
                return
            self._dec = dec
            self.coded_width = cw
            self.coded_height = ch
            if self.rotation in (90, 270):
                self.width, self.height = ch, cw
            else:
                self.width, self.height = cw, ch
            meta_n = int(getattr(meta, "num_frames", 0) or 0)
            if meta_n > 0:
                self.num_frames = meta_n
            self.active = True
            log_info(
                f"ZeroPipeNvdec active: {self.info['codec']} {self.width}x{self.height} "
                f"rot={self.rotation} matrix={self.matrix} frames={self.num_frames}"
            )
        except Exception as exc:
            log_warning(f"ZeroPipeNvdec init failed ({exc}); falling back.")
            self._dec = None
            self.active = False

    @torch.inference_mode()
    def get_frame(self, idx: int) -> torch.Tensor | None:
        """Return a private contiguous upright `(h*3//2, w)` uint8 CUDA NV12 tensor."""
        if not self.active or self._dec is None:
            return None
        try:
            t = torch.from_dlpack(self._dec[int(idx)])
        except Exception:
            return None
        # Clone immediately because NVDEC decoder surfaces are recycled!
        nv12 = t.reshape(self.coded_height * 3 // 2, self.coded_width).contiguous().clone()
        if self.rotation:
            nv12, _nh, _nw = rotate_nv12_gpu(nv12, self.coded_height, self.coded_width, self.rotation)
        return nv12

    def close(self) -> None:
        self._dec = None
        self.active = False


class ZeroPipeNvencEncoder:
    """Zero-pipe NVENC encoder consuming contiguous CUDA NV12 `(h*3//2, w)` uint8 tensors."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps_frac: Fraction,
        *,
        encoder: str = "nvenc_h264",
        preset: str = "p3",
        quality: int = 20,
    ):
        self.final_path = Path(output_path)
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps_frac = fps_frac
        self.codec = "hevc" if encoder == "nvenc_hevc" else "h264"
        self.raw_path = self.final_path.with_suffix(f".{self.codec}")
        self.preset = str(preset or "p3").upper()
        if self.preset not in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
            self.preset = "P3"
        self.quality = max(0, min(51, int(quality)))
        self._enc = None
        self._fh = None
        self._closed = False
        self.encoder_label = f"ZeroPipe NVENC {self.codec.upper()} ({self.preset})"
        self.active = False

        if not NVC_OK or nvc is None:
            return
        try:
            caps = nvc.GetEncoderCaps(codec=self.codec)
            if self.width > int(caps.get("width_max", 4096)) or self.height > int(caps.get("height_max", 4096)):
                log_warning(f"ZeroPipeNvenc skipped: {self.width}x{self.height} exceeds {self.codec} caps")
                return
            self._enc = nvc.CreateEncoder(
                self.width,
                self.height,
                "NV12",
                False,
                codec=self.codec,
                preset=self.preset,
                tuning_info="high_quality",
                rc="vbr",
                cq=str(self.quality),
                bf="0",
                fps=f"{self.fps_frac.numerator}/{self.fps_frac.denominator}",
                colorspace="bt709",
            )
            self._fh = self.raw_path.open("wb")
            self.active = True
            log_info(f"Started {self.encoder_label} {self.width}x{self.height} -> {self.final_path.name}")
        except Exception as exc:
            log_warning(f"ZeroPipeNvenc init failed ({exc}); falling back to FFmpeg writer.")
            self._enc = None
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None
            self.active = False

    def _write_pkt(self, pkt) -> None:
        if not pkt or self._fh is None:
            return
        self._fh.write(bytes(pkt) if isinstance(pkt, (bytes, bytearray)) else b"".join(pkt))

    def write(self, nv12_gpu: torch.Tensor) -> None:
        if not self.active or self._enc is None:
            raise RuntimeError("ZeroPipeNvencEncoder is not active")
        t = nv12_gpu.contiguous()
        # Ensure GPU ROI paste kernels have finished before NVENC reads the surface
        torch.cuda.current_stream().synchronize()
        pkt = self._enc.Encode(_NV12Surface(t, self.height, self.width))
        self._write_pkt(pkt)

    def finalize(self, *, cancel: bool = False) -> Path | None:
        if self._closed:
            return self.final_path if self.final_path.is_file() else None
        self._closed = True

        if self._enc is not None and not cancel:
            try:
                self._write_pkt(self._enc.EndEncode())
            except Exception as exc:
                log_warning(f"ZeroPipeNvenc EndEncode warning: {exc}")
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        self._enc = None

        if cancel or not self.raw_path.is_file() or self.raw_path.stat().st_size == 0:
            self.raw_path.unlink(missing_ok=True)
            return None

        ff = find_ffmpeg()
        if not ff:
            raise RuntimeError("ffmpeg not found for ZeroPipe MP4 mux.")
        bsf = (
            "hevc_metadata=colour_primaries=1:transfer_characteristics=1:"
            "matrix_coefficients=1:video_full_range_flag=0"
            if self.codec == "hevc"
            else "h264_metadata=colour_primaries=1:transfer_characteristics=1:"
                 "matrix_coefficients=1:video_full_range_flag=0"
        )
        cmd = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-r", f"{self.fps_frac.numerator}/{self.fps_frac.denominator}",
            "-i", str(self.raw_path),
            "-c", "copy",
            "-bsf:v", bsf,
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "tv",
            "-video_track_timescale", "90000",
            "-movflags", "+faststart+disable_chpl+write_colr+negative_cts_offsets",
            str(self.final_path),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        self.raw_path.unlink(missing_ok=True)
        if proc.returncode != 0 or not self.final_path.is_file():
            raise RuntimeError(f"ZeroPipe MP4 mux failed: {proc.stderr.strip()}")
        return self.final_path
