"""Reproducible real-world 4K benchmark (Phase 1 FFmpeg pipe path).

    python tools\\bench_test_face.py --face path\\to\\face.jpg --video path\\to\\video.mp4
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from config import ExportSettings, SwapSettings  # noqa: E402
from core.face_swapper import FaceSwapperEngine  # noqa: E402
from core.model_manager import get_vram_usage_mb  # noqa: E402
from core.video_exporter import find_ffmpeg  # noqa: E402
from core.worker_process import _HwFrameReader, export_worker_main  # noqa: E402

OUT_MP4 = str(ROOT / "output" / "test_phase1_swapped.mp4")


def run_per_stage(test_face: str, test_video: str) -> None:
    print("=== 1. Per-Stage Timing (CUDA synced) ===")
    eng = FaceSwapperEngine(use_trt=True, execution_provider="auto")
    atlas, hits = eng.build_face_atlas([test_face])
    print(f"Atlas loaded: {atlas.summary()} (cache_hits={hits})")
    swap_cfg = SwapSettings()
    r = _HwFrameReader(test_video, 0, 20, 2160, 3840, 25.0, codec_hint="h264", color_vf=[])
    print(f"HW reader active={r.active} label={r.decoder_label}")
    buf = np.empty((3840, 2160, 3), np.uint8)
    sums: dict[str, float] = {}
    count = 0
    for i in range(18):
        if not r.read_into(buf):
            break
        frame = buf.copy()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _out, meta = eng.swap_frame(frame, atlas, swap_cfg, dt=1.0 / 25.0, in_place=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if i >= 3:
            count += 1
            sums["wall"] = sums.get("wall", 0.0) + wall_ms
            for k, v in meta.get("timings_ms", {}).items():
                sums[k] = sums.get(k, 0.0) + v
            if i == 3:
                print(f"Sample meta: found={meta['found']} face_px={meta['face_px']} restorer={meta['restorer']} mode={meta['detect_mode']}")
    r.close()
    print(f"Backends: {eng.models.backend_report()} | VRAM: {get_vram_usage_mb()} MB")
    if count:
        avg_wall = sums["wall"] / count
        print(f"Avg over {count} frames (wall={avg_wall:.2f} ms -> {1000.0 / avg_wall:.2f} FPS):")
        for k, v in sorted(sums.items()):
            if k != "wall":
                print(f"  {k:12s}: {v / count:6.2f} ms")
    eng.models.unload_all()
    del eng


def run_full_export(test_face: str, test_video: str, out_path: str = OUT_MP4) -> None:
    print(f"\n=== 2. Full End-to-End Export -> {out_path} ===")
    Path(out_path).unlink(missing_ok=True)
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
        args=("bench_test_face", [test_face], test_video, out_path, asdict(swap_cfg), asdict(exp_cfg), q, cancel, pause),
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
                    f"vram={ev.get('vram_mb')} MB | {ev.get('detect_mode')}/{ev.get('restorer')}"
                )
        elif et in ("status", "started", "finished"):
            info = {k: v for k, v in ev.items() if k != "job_id"}
            print(f"  [{et}] {info}")
    p.join()
    elapsed = time.perf_counter() - t0
    out_p = Path(out_path)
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
    ap = argparse.ArgumentParser(description="Benchmark Phase 1 FFmpeg pipe export pipeline.")
    ap.add_argument("--face", required=True, help="Path to source face image")
    ap.add_argument("--video", required=True, help="Path to target video file")
    args = ap.parse_args()
    shutil.rmtree(ROOT / "cache" / "probe", ignore_errors=True)
    run_per_stage(args.face, args.video)
    run_full_export(args.face, args.video)
