"""Reproducible Phase 2 Zero-Pipe GPU 4K benchmark.

    python tools\\bench_test_face_p2.py --face path\\to\\face.jpg --video path\\to\\video.mp4
"""

from __future__ import annotations

import argparse
import ast
import multiprocessing as mp
import py_compile
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from config import ExportSettings, SwapSettings  # noqa: E402
from core.face_swapper import FaceSwapperEngine  # noqa: E402
from core.model_manager import get_vram_usage_mb  # noqa: E402
from core.video_exporter import find_ffmpeg  # noqa: E402
from core.worker_process import export_worker_main  # noqa: E402
from core.zero_pipe_io import ZeroPipeNvdecDecoder  # noqa: E402

OUT_MP4 = str(ROOT / "output" / "test_phase2_swapped.mp4")


def check_hygiene() -> None:
    files = [
        ROOT / "config.py",
        ROOT / "core" / "gpu_ops.py",
        ROOT / "core" / "gpu_session.py",
        ROOT / "core" / "temporal_stabilizer.py",
        ROOT / "core" / "zero_pipe_io.py",
        ROOT / "core" / "realism.py",
        ROOT / "core" / "face_swapper.py",
        ROOT / "core" / "worker_process.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)
    for f in (ROOT / "core").glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not any(k in node.module.lower() for k in ("pyside", "pyqt")), (f.name, node.module)
    print(f"[PASS] py_compile ({len(files)} files) + zero Qt imports in core/")


def run_per_stage_gpu(test_face: str, test_video: str) -> None:
    print("=== 1. Phase 2 NV12-GPU Per-Stage Timing (CUDA synced) ===")
    eng = FaceSwapperEngine(use_trt=True, execution_provider="auto")
    atlas, _hits = eng.build_face_atlas([test_face])
    zp = ZeroPipeNvdecDecoder(test_video)
    assert zp.active, "ZeroPipeNvdecDecoder failed to activate!"
    swap_cfg = SwapSettings()
    sums: dict[str, float] = {}
    count = 0
    for i in range(18):
        nv12 = zp.get_frame(i)
        assert nv12 is not None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _out, meta = eng.swap_frame_nv12_gpu(nv12, zp.height, zp.width, atlas, swap_cfg, matrix=zp.matrix, dt=1.0 / zp.fps)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if i >= 3:
            count += 1
            sums["wall"] = sums.get("wall", 0.0) + wall_ms
            for k, v in meta.get("timings_ms", {}).items():
                sums[k] = sums.get(k, 0.0) + v
            if i == 3:
                print(f"Sample meta: found={meta['found']} face_px={meta['face_px']} restorer={meta['restorer']} mode={meta['detect_mode']}")
    zp.close()
    print(f"Backends: {eng.models.backend_report()} | VRAM: {get_vram_usage_mb()} MB")
    if count:
        avg_wall = sums["wall"] / count
        print(f"Avg over {count} frames (wall={avg_wall:.2f} ms -> {1000.0 / avg_wall:.2f} FPS):")
        for k, v in sorted(sums.items()):
            if k != "wall":
                print(f"  {k:12s}: {v / count:6.2f} ms")
    eng.close()
    eng.models.unload_all()
    del eng
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def run_full_export(test_face: str, test_video: str) -> None:
    print(f"\n=== 2. Phase 2 Full Zero-Pipe Export -> {OUT_MP4} ===")
    Path(OUT_MP4).unlink(missing_ok=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    cancel = ctx.Event()
    pause = ctx.Event()
    pause.set()
    swap_cfg = SwapSettings()
    exp_cfg = ExportSettings(encoder="nvenc_h264", nvenc_preset="p3", quality=20, chunked_resume=False)
    t0 = time.perf_counter()
    p = ctx.Process(
        target=export_worker_main,
        args=("bench_p2", [test_face], test_video, OUT_MP4, asdict(swap_cfg), asdict(exp_cfg), q, cancel, pause),
    )
    p.start()
    peak_vram = 0
    while p.is_alive() or not q.empty():
        try:
            ev = q.get(timeout=0.5)
        except Exception:
            continue
        et = ev.get("type")
        if et == "progress":
            peak_vram = max(peak_vram, int(ev.get("vram_mb", 0)))
            done = int(ev.get("done", 0))
            tot = int(ev.get("total", 0))
            if done % 100 == 0 or done == tot:
                print(
                    f"  progress {done}/{tot} | cur={ev.get('fps')} fps | avg={ev.get('fps_avg')} fps | "
                    f"vram={ev.get('vram_mb')} MB | {ev.get('detect_mode')}/{ev.get('restorer')} | {ev.get('encoder', '')}"
                )
        elif et in ("status", "started", "finished"):
            print(f"  [{et}] { {k: v for k, v in ev.items() if k != 'job_id'} }")
    p.join()
    elapsed = time.perf_counter() - t0
    out_p = Path(OUT_MP4)
    print(f"DONE: elapsed={elapsed:.2f}s | effective_fps={409.0 / max(1e-6, elapsed):.2f} | peak_vram={peak_vram} MB | exists={out_p.is_file()}")
    if out_p.is_file():
        print(f"Output size: {out_p.stat().st_size / (1024 * 1024):.2f} MB")
        r = subprocess.run(
            [find_ffmpeg(), "-hide_banner", "-i", str(out_p)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        )
        for line in r.stderr.splitlines():
            if any(k in line.lower() for k in ("duration", "stream #")):
                print("  " + line.strip())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Benchmark Phase 2 Zero-Pipe NV12 GPU export pipeline.")
    ap.add_argument("--face", required=True, help="Path to source face image")
    ap.add_argument("--video", required=True, help="Path to target video file")
    ap.add_argument("--export-only", action="store_true", help="Skip in-process per-stage timing")
    args = ap.parse_args()
    if args.export_only:
        run_full_export(args.face, args.video)
    else:
        check_hygiene()
        run_per_stage_gpu(args.face, args.video)
        run_full_export(args.face, args.video)
