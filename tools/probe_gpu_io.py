"""One-off probe of PyNvVideoCodec 2.1.0 on this PC before wiring Phase 2 I/O.

    F:\\Rope\\venv\\Scripts\\python.exe tools\\probe_gpu_io.py path\\to\\video.mp4

Writes only to cache/probe/. Tests:
  - mandatory import-torch-first DLL order via core.nvc_compat
  - MP4 rotation metadata (SimpleDecoder does NOT auto-rotate!)
  - NVDEC decode speed, tensor shape, dtype (guards against P010 uint16), and VRAM
  - NVENC encode speed from CUDA memory via CreateEncoder (list-of-bytes safe join)
"""

from __future__ import annotations

import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from core.nvc_compat import NVC_IMPORT_ERROR, NVC_OK, nvc  # noqa: E402
from core.video_exporter import find_ffmpeg  # noqa: E402

N = 120


class _Plane:
    def __init__(self, t: torch.Tensor):
        self.__cuda_array_interface__ = {
            "shape": tuple(t.shape),
            "strides": tuple(s * t.element_size() for s in t.stride()),
            "typestr": "|u1",
            "data": (t.data_ptr(), False),
            "version": 3,
        }


class NV12Surface:
    """Wrap a contiguous (h*3/2, w) uint8 CUDA tensor as NVENC NV12 input."""

    def __init__(self, t: torch.Tensor, h: int, w: int):
        self.planes = [_Plane(t[:h].reshape(h, w, 1)), _Plane(t[h:].reshape(h // 2, w // 2, 2))]

    def cuda(self):
        return self.planes


def vram_mb() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) // (1024 * 1024)


def read_rotation_deg(path: str) -> int:
    try:
        import av
        with av.open(path) as c:
            s = c.streams.video[0]
            for key in ("rotate", "rotation"):
                v = (s.metadata or {}).get(key)
                if v is not None:
                    return int(float(v)) % 360
    except Exception:
        pass
    return 0


def main() -> int:
    if not NVC_OK or nvc is None:
        print(f"PyNvVideoCodec unavailable: {NVC_IMPORT_ERROR}")
        return 1
    if len(sys.argv) < 2:
        print("Usage: probe_gpu_io.py <path/to/video.mp4>")
        return 1

    src = sys.argv[1]
    out_dir = ROOT / "cache" / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.zeros(1, device="cuda")
    v0 = vram_mb()

    rot = read_rotation_deg(src)
    dec = nvc.SimpleDecoder(src, use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
    meta = dec.get_stream_metadata()
    w, h = int(meta.width), int(meta.height)
    fps = float(meta.average_fps) or 30.0
    fps_frac = Fraction(fps).limit_denominator(1001)
    n_frames = min(N, int(getattr(meta, "num_frames", N) or N))
    print(f"stream: {w}x{h} fps={fps:.3f} ({fps_frac}) rotation={rot} deg frames_to_test={n_frames}")
    if rot in (90, 270):
        print("WARNING: SimpleDecoder does NOT auto-rotate mobile vertical clips! Rotate NV12 on GPU or use PyAV.")

    frames, t0 = [], time.perf_counter()
    for i in range(n_frames):
        t = torch.from_dlpack(dec[i])
        if i == 0:
            print("decoded tensor:", tuple(t.shape), t.dtype, t.device, "stride", t.stride())
        frames.append(t.clone())
    torch.cuda.synchronize()
    print(f"NVDEC: {n_frames / max(1e-6, time.perf_counter() - t0):.1f} fps   VRAM +{vram_mb() - v0} MB (incl. {n_frames} cloned frames)")

    if frames[0].dtype != torch.uint8 or frames[0].numel() != (h * w * 3 // 2):
        print(f"STOP: unexpected surface dtype/layout ({frames[0].dtype}, {frames[0].numel()} elems) — likely P010/10-bit!")
        return 2

    frames = [f.reshape(h * 3 // 2, w).contiguous() for f in frames]
    enc = nvc.CreateEncoder(
        w, h, "NV12", False,
        codec="h264", preset="P3", tuning_info="high_quality",
        rc="vbr", cq="20", bf="0",
        fps=f"{fps_frac.numerator}/{fps_frac.denominator}",
        colorspace="bt709",
    )
    raw = out_dir / "probe.h264"
    t0 = time.perf_counter()
    with raw.open("wb") as fh:
        for f in frames:
            torch.cuda.synchronize()
            pkt = enc.Encode(NV12Surface(f, h, w))
            if pkt:
                fh.write(bytes(pkt) if isinstance(pkt, (bytes, bytearray)) else b"".join(pkt))
        tail = enc.EndEncode()
        if tail:
            fh.write(bytes(tail) if isinstance(tail, (bytes, bytearray)) else b"".join(tail))
    print(f"NVENC: {n_frames / max(1e-6, time.perf_counter() - t0):.1f} fps   size {raw.stat().st_size / 1e6:.2f} MB")

    mp4 = out_dir / "probe.mp4"
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-v", "error",
            "-r", f"{fps_frac.numerator}/{fps_frac.denominator}",
            "-i", str(raw), "-c", "copy",
            "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:"
                      "matrix_coefficients=1:video_full_range_flag=0",
            "-video_track_timescale", "90000",
            str(mp4),
        ],
        check=True,
    )
    print("wrote", mp4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
