# FaceSwapPro

A modular, Premiere-style desktop video face-swapping editor built in Python + PySide6, optimized for **6 GB laptop GPUs** (tested on RTX 3060 Laptop GPU, 16 GB RAM, Windows 11) with TensorRT FP16 acceleration, ONNXRuntime `IOBinding`, and HandBrake-inspired NVENC export.

> **Privacy note:** Model weights (`models/`), TensorRT/embedding caches (`cache/`), rendered videos (`output/`), session logs (`logs/`), and local user settings (`config.json`, which stores local media paths and cached face embeddings) are excluded via `.gitignore`.

---

## Architecture & Key Design Rules

- **Strict separation:** `core/` is **100% free of PySide6/Qt imports** and can run headless in workers or benchmarks.
- **Read-only Python runtime:** Launches via `run.bat` reusing an existing Python 3.12 environment (`F:\Rope\venv\Scripts\python.exe`) without modifying it.
- **Cache/temp isolation:** `run.bat` pins `TEMP`, `TMP`, `CUDA_CACHE_PATH`, and `TORCH_HOME` inside `cache/` so `C:\` is never bloated.
- **VRAM budget:** Peak VRAM stays around **1.8–1.9 GB** on a 6 GB GPU (well under the 4.5 GB safety ceiling).

---

## Core Features

### Inference & Acceleration
- **Keyed TensorRT FP16 Cache + Cross-Process Lock (`core/model_manager.py`)**:
  - Cache dirs are keyed by `(model, input_size, batch)` so shape mismatches never happen.
  - Windows `msvcrt` file lock (`trt_cache_lock`) prevents concurrent UI/worker engine build corruption.
  - `trt_cuda_graph_enable=True` enabled selectively on static-shape models (`inswapper_128`, `gpen256`, `dfl_xseg`).
  - Selectable `execution_provider` (`auto | tensorrt | cuda | cpu`) with automatic `TRT → CUDA → CPU` fallback and live `backend_report()`.
  - LRU VRAM eviction for idle optional models.
- **ORT `IOBinding` GPU Path (`core/face_swapper.py`)**:
  - Binds `inswapper_128`, `gpen256`, and `dfl_xseg` inputs/outputs directly to `torch.Tensor.data_ptr()` on CUDA to cut PCIe roundtrips.
  - Adaptive restorer stays on TRT FP16 `gpen256` with a smooth `90 → 150 px` linear blend ramp (no silent mid-shot switch to slow CUDA-FP32 `gfpgan512`).
- **2-Pass Head-Centered Crop (`core/face_swapper.py`)**: Automatically refines faces `< 120 px` with a `2.2×` zoomed crop on full-detection frames.

### Tracking, Smoothing & Realism
- **Temporal Tracking + Scene-Cut Reset (`core/tracker.py`)**: Runs full-frame detection every `N` frames (default `5`) or on scene cuts; intermediate frames use fast ROI crops + IoU matching with a `max_gap_frames` guard against jumping to background faces.
- **PointGate + Velocity-Decay Gap Fill (`core/smoothing.py`)**:
  - `RobustLandmarkTracker` wraps `OneEuroFilter` to reject impossible 1-frame teleportation jumps and extrapolate missed detections for up to 4 frames with decaying velocity (`0.70×`).
  - `EMAStatsSmoother` stabilizes LAB color-match statistics across frames.
- **Multi-Photo `FaceAtlas` & Embedding Cache (`core/face_atlas.py`, `core/embedding_cache.py`)**:
  - Caches extracted ArcFace vectors by SHA-256 hash in `cache/embeddings/`.
  - Supports multiple source photos indexed by yaw with SLERP interpolation.
- **VisoMaster-Style Masking & Controls (`core/face_swapper.py`, `config.py`)**:
  - 4-side adjustable border mask (`mask_top/bottom/left/right`, `mask_blur`) with a strict zeroed outer ring to prevent `BORDER_REPLICATE` streaking.
  - Differencing mask (`diff_threshold`), inner-mouth/teeth preservation (`restore_mouth`), and Multi-Face Target Lock (`target_lock_embedding` + `similarity_threshold`).
  - Eroded-mask, gamut-clamped `64×64` LUT LAB color matching + asymmetric far-side yaw feather.
- **Fast Realism Pass (`core/realism.py`)**:
  - Pre-baked 16-frame tileable noise bank matched to target grain (64×64 MAD computed every 5th frame with EMA smoothing).
  - 32×32 downscale-upscale low-frequency ratio relighting.
  - Corneal eye catchlight screen-blend and sharpness/motion-blur matching.

### Export Pipeline (HandBrake-Inspired)
- **NVENC Capability Probe & Color Lock (`core/video_exporter.py`)**:
  - Probes `h264_nvenc` and `hevc_nvenc` once at startup (256×256 null encode) and disables unavailable hardware encoders in the UI.
  - Constant-quality NVENC formula: `-b:v 0 -rc vbr -cq Q` with `init_qpI = max(0, Q-2)`, `init_qpP = Q`, `init_qpB = min(51, Q+2)`.
  - Explicit BT.709 color tags (`scale=out_color_matrix=bt709:out_range=tv`, `-colorspace bt709`, `-color_primaries bt709`, `-color_trc bt709`, `-color_range tv`).
  - MP4 mux flags: `-video_track_timescale 90000 -forced-idr 1 -movflags +faststart+disable_chpl+write_colr+negative_cts_offsets`.
  - Bounded async writer thread + daemon `stderr` drain thread (`deque(maxlen=40)`) to prevent Windows pipe deadlocks.
  - Lossless `-c:a copy` audio muxing (with automatic `aac 192k` fallback).
- **Isolated Resumable Worker (`core/worker_process.py`)**:
  - Runs exports in a separate `spawn` OS process with async decoder prefetch (`maxsize=12`).
  - **300-frame resumable chunks** with a **12-frame non-encoded pre-roll warm-up** to eliminate chunk-boundary pops.
  - Rational `Fraction` FPS support (e.g., `30000/1001`), real `Pause/Resume` via `pause_event`, and dual-FPS `ExportRateTracker` (`fps_cur` / `fps_avg` + smooth ETA).
  - Explicit `engine.models.unload_all()` in `finally:` and full traceback logging to `logs/session_latest.log` (`core/session_logger.py`).

### Premiere-Style PySide6 UI (`ui/`)
- **44px Top Header Bar (`ui/main_window.py`)**: `FaceSwapPro`, Preset selector, live `VRAM` pill, live `Backend` pill (`rf:TRT | swap:TRT | rest:TRT | xseg:TRT`), `Free VRAM`, `?` shortcuts popup, and prominent `Export Video…` button.
- **Interactive Program Monitor (`ui/main_window.py`)**:
  - **`Live Face Swap: ON/OFF`** toggle (shortcut `F`) powered by a latest-frame-only / drop-stale-frames background thread for continuous scrubbing and `Space` playback with debounced slider updates.
  - **`Detect Faces`** clickable bounding-box overlay (`#1 • px • score`) plus clickable face-thumbnail strip below the monitor for 1-click Multi-Face Target Lock.
  - **Split Before/After** view and **`PipelineStripWidget`** (`ui/pipeline_strip.py`) showing per-stage ms chips (click any chip to inspect that stage's image).
- **Confidence Timeline & Contact Sheet (`ui/timeline_widget.py`, `ui/contact_sheet_dialog.py`, `core/scene_scan.py`)**:
  - Custom `QPainter` timeline with ruler, `HH:MM:SS:FF`, shaded `In → Out` work area, and green/yellow/red Confidence Heatmap.
  - 3×2 Contact Sheet of 6 representative keyframes (`Closest`, `Widest`, `Darkest`, `Brightest`, `Profile`, `Sharpest`) with live tweak controls.
- **3-Tab Inspector**: `Basic`, `Mask & Realism`, `Advanced`.
- **Export Dialog & Queue (`ui/export_dialog.py`, `ui/queue_widget.py`)**:
  - 1-click profiles (`Turbo Draft`, `Fast & Clean`, `Final Quality`), `AI Provider` dropdown, `In → Out` range, chunked resumable toggle, `Pause/Resume`, `Cancel`, `Open Folder`, `Play`, and `Open Log`.

---

## Real Measured Benchmarks

Hardware: **RTX 3060 Laptop GPU (6,144 MiB VRAM)**, all 4 models confirmed on `TensorrtExecutionProvider`.

| Workload | Backend | VRAM | Key Stage Timings | Throughput |
| --- | --- | --- | --- | --- |
| **1080p warm benchmark** | `rf:TRT \| swap:TRT \| rest:TRT \| xseg:TRT` | `1,775–1,777 MB` | `detect 13.44 ms`, `inswapper 15.54 ms`, `gpen256 7.44 ms`, `dfl_xseg 4.30 ms`, `LAB 6.84 ms`, `realism 2.62 ms` | **18.5 FPS** (full-det) / **23.0 FPS** (`detect_every=5`) |
| **4K vertical real footage** (`2160×3840 @ 25 fps`) | `rf:TRT \| swap:TRT \| rest:TRT \| xseg:TRT` | `1,895 MB` | CPU `cv2.VideoCapture` decode `82.2 ms`, `swap_frame` `134.1 ms` (measured before `in_place=True`) | **4.62 FPS** (incl. decode) / **7.46 FPS** (swap-only) |

---

## Keyboard Shortcuts

- `Space` — Play / Pause
- `F` — Toggle Live Face Swap
- `I` / `O` — Set In / Out export points
- `←` / `→` — Step 1 frame (`Shift` for larger step)

---

## Folder Layout

```text
FaceSwapPro/
├── main.py                      # App entry point
├── config.py                    # Typed dataclasses, presets & config persistence
├── run.bat                      # Launches via read-only venv & isolates caches
├── requirements.txt
├── core/                        # Headless engine (0 Qt imports)
│   ├── model_manager.py         # Lazy ORT/TRT registry, cache lock, LRU VRAM
│   ├── face_swapper.py          # IOBinding GPU swap, masks, LAB match, paste-back
│   ├── tracker.py               # IoU ROI tracker & scene-cut detection
│   ├── smoothing.py             # OneEuroFilter, EMAStatsSmoother, RobustLandmarkTracker
│   ├── realism.py               # Noise bank grain, fast relight, eye catchlight
│   ├── face_atlas.py            # Multi-photo yaw-indexed SLERP atlas
│   ├── embedding_cache.py       # SHA-256 disk embedding cache
│   ├── scene_scan.py            # Confidence Heatmap & 6 representative keyframes
│   ├── video_exporter.py        # NVENC probe, BT.709 lock, async writer
│   ├── worker_process.py        # Spawn export worker, 300-frame chunks, pause/resume
│   └── session_logger.py        # Per-session diagnostics log
└── ui/                          # Dark Premiere-inspired PySide6 GUI
    ├── main_window.py
    ├── timeline_widget.py
    ├── pipeline_strip.py
    ├── contact_sheet_dialog.py
    ├── export_dialog.py
    ├── queue_widget.py
    └── theme.py
```

---

## Planned Roadmap

- **B=4 TensorRT Export Micro-Batching** (`_b4_fp16` profiles `min=1, opt=4, max=8`) inside `core/worker_process.py`.
- **Optional NVDEC Decode** (`h264_cuvid` / `hevc_cuvid`) with fallback to `cv2.VideoCapture` to reduce the 4K CPU decode bottleneck.
- **16 GB RAM-safe bounded export queues** (`decode_q=6`, `writer_q=4`).
- **GPU-resident LAB / realism / ROI paste-back** + dual CUDA stream overlap for `gpen256` and `dfl_xseg`.
- **Clean `detect_frame_faces(frame_bgr, score_thresh)` helper** isolated from temporal export state.

---

## Setup & Launch

1. Place the required ONNX models in `models/` (`det_10g.onnx`, `w600k_r50.onnx`, `inswapper_128.fp16.onnx`, `GPEN-BFR-256.onnx`, `GPEN-BFR-512.onnx`, `GFPGANv1.4.onnx`, `dfl_xseg.onnx`, `occluder.onnx`, and `emap.npy`).
2. Double-click `run.bat` (or run with Python 3.12 + dependencies listed in `requirements.txt`).
