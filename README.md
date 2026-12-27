# FaceSwapPro

A modular, Premiere Pro–inspired desktop video face-swapping editor built with **Python + PySide6**, engineered for **6 GB laptop GPUs** using **TensorRT FP16**, **NV12-native Zero-Pipe GPU video I/O (`PyNvVideoCodec`)**, and overlapped `dfl_xseg` masking.

**Real 4K benchmark (`2160×3840 @ 25 fps`, 409 frames):** **33.9 FPS** peak steady-state (**faster than realtime 4K**) in **2,372 MB VRAM** on an **RTX 3060 Laptop GPU (6 GB)**.

![FaceSwapPro Interface](assets/screenshot.png)

> **Responsible Use Notice:** This software is provided strictly for legitimate creative, educational, VFX, and research workflows. Always obtain explicit consent from anyone whose likeness you process, clearly disclose synthetic media where appropriate, and comply with all applicable local laws and platform policies.

---

## Real Measured Benchmarks (4K Vertical `2160×3840 @ 25 fps`)

Hardware: **Intel Core i7-12700H** + **NVIDIA RTX 3060 Laptop GPU (6,144 MiB VRAM)** + **16 GB RAM** (Windows 11).
Active backends: `rf:TRT | swap:TRT | rest:TRT | xseg:TRT` (all TensorRT FP16).

| Metric | Phase 1 (FFmpeg Pipe + QSV) | **Phase 2 (Zero-Pipe NV12 GPU)** | Improvement |
| --- | ---: | ---: | ---: |
| `swap_frame` (CUDA-synced) | `49.11 ms` (`20.36 FPS`) | **`28.42 ms` (`35.19 FPS`)** | **+73% faster** |
| Full 4K export steady FPS | `16.8 – 17.9 FPS` | **`31.9 – 33.9 FPS`** | **~1.9× faster** |
| Worker time (409 4K frames / 16.36s video) | `31.87 s` | **`17.49 s`** (`P5 / CQ 18`) | **Almost 2× faster** |
| Peak VRAM | `3,641 MB` | **`2,372 MB`** | **`-1,269 MB` VRAM** |
| Output color metadata | `bt709/unknown/unknown` | **`yuv420p(tv, bt709, progressive)`** | Exact BT.709 |

### Per-Stage Breakdown (4K `2160×3840`, CUDA-synced)
| Stage | Phase 1 (CPU Post) | Phase 2 (NV12-GPU) | Speedup |
| --- | ---: | ---: | ---: |
| `detect` (`retinaface`) | `9.98 ms` | **`3.47 ms`** | 2.9× |
| `swap` (`inswapper_128`) | `12.13 ms` | **`11.11 ms`** | 1.1× |
| `restore` (`gpen256`) | `8.05 ms` | **`5.86 ms`** | 1.4× |
| `xseg` (overlapped behind `swap+restore`) | `5.71 ms` | **`0.56 ms`** | **10.2×** |
| `stabilize` (`DIS` → GPU deflicker) | `4.19 ms` | **`0.22 ms`** | **19.0×** |
| `realism` (GPU) | `3.02 ms` | **`0.95 ms`** | 3.2× |
| `color` (GPU LAB) | `1.69 ms` | `2.30 ms` | Zero CPU stall |
| `paste` (NV12-only-ROI) | `1.47 ms` | **`1.09 ms`** | 1.3× |

---

## Key Features

### Zero-Pipe GPU Video Engine (`core/`)
- **100% Qt-free `core/`:** Clean separation between headless GPU engine and PySide6 UI.
- **Zero-Pipe `PyNvVideoCodec 2.1` I/O (`core/zero_pipe_io.py`, `core/nvc_compat.py`):**
  - Decodes directly into CUDA NV12 tensors via DLPack (`decoder_cache_size=1`, saving **>3 GB VRAM** on 4K vs default cache size 4).
  - Automatic GPU rotation (`rotate_nv12_gpu`) for vertical phone clips with rotation metadata.
  - Encodes directly from GPU NV12 to NVENC H.264/HEVC with exact rational FPS and full BT.709 TV color metadata.
  - Safe Windows DLL import gateway (`core/nvc_compat.py` guarantees `torch` loads before `PyNvVideoCodec`).
  - Automatic fallback to FFmpeg (`_HwFrameReader` with QSV `hwdownload,format=nv12` / NVDEC / CPU + `BufferedVideoWriter`) for 10-bit 4:2:2, ProRes, or CPU-only modes.
- **NV12-Only-ROI Pipeline (`core/gpu_ops.py`, `core/gpu_session.py`):**
  - Keeps ~95% of 4K pixels untouched in NV12; converts only the face ROI (`NV12 → RGB → NV12`) with strict BT.709 TV clamps (`Y: 16..235`, `UV: 16..240`).
  - Fixed-address `StaticGpuSession` / `StaticMultiOutGpuSession` IOBinding buffers.
  - Dedicated executor thread overlaps `(inswapper → gpen256) ∥ dfl_xseg` to hide XSeg inference latency.
- **Visual Quality & Anti-Jitter (`core/face_swapper.py`, `core/temporal_stabilizer.py`, `core/realism.py`):**
  - Visually tuned natural defaults (`NAT-A`): `restorer_blend=0.45`, `mask_top=0.26` (prevents source-bangs forehead smudge), `mask_bottom=0.13`, `mask_erode=4`, `mask_blur_px=15` (seamless jaw/ear feather), `relight=0.35`, `grain=0.45`.
  - Morphological interior hole-fill on `dfl_xseg` masks (patches nose-bridge cutouts).
  - Automatic **closed-eye / blink guard** suppresses `GPEN-BFR-256`'s open-eye hallucination and specular eye catchlight on closed eyelids.
  - Zero-VRAM temporal anti-jitter: XSeg mask EMA + `TemporalFaceDeflickerGPU` (plus CPU `DISOpticalFlow` fallback).
  - Multi-photo yaw-indexed `FaceAtlas` with SLERP interpolation, 2-pass head-centered crop, `RobustLandmarkTracker` (PointGate + velocity-decay gap fill), and `Actor Lock` with per-frame `locked/borderline/none` status.

### Premiere-Style Desktop UI (`ui/`)
- **Active Panel Focus Borders (`#2D8CFF`)** around Media Bin, Program Monitor, and Timeline.
- **Live Full-Timeline Face Swap (`F`)** with latest-frame-only drop-stale preview worker and interactive clickable face-detection boxes & thumbnail chips.
- **Upgraded Timeline (`ui/timeline_widget.py`):** SMPTE/Frames blue timecode, render/confidence bar above clip (`#34C759` / `#FFCC00` / `#FF453A`), draggable `In → Out` work area with snapping, markers (`M`), horizontal zoom/pan scrollbar, and zero-wasted-repaint hover throttling.
- **Premiere-Style Preferences (`Ctrl+,`, `ui/preferences_dialog.py`):** Media (QSV/NVDEC/NVENC hardware probes + timecode mode), Media Cache (portable janitor protecting `cache/trt/` and `models/`), Timeline behavior, and AI/Masking defaults.
- **Export Queue (`ui/queue_widget.py`):** Isolated worker process, resumable chunks, lossless `-c:a copy` muxing, `Pause/Resume`, 8 Hz throttled progress/VRAM updates, minimized-window UI pause, and per-session logs (`logs/session_latest.log`).

---

## Quick Start (Windows 11 + NVIDIA GPU)

### 1. Clone & Install
```bat
git clone https://github.com/Arshakamalaian/FaceSwapPro.git
cd FaceSwapPro
install.bat
```
`install.bat` creates a portable `.venv`, installs **PyTorch (CUDA 12.8)**, and installs all dependencies from `requirements.txt`.

### 2. Model Setup
Place the required ONNX models inside the `models\` folder (model weights are **not** bundled in this repository due to size and third-party licensing):

| File | Purpose |
| --- | --- |
| `det_10g.onnx` | RetinaFace face detector (640×640) |
| `w600k_r50.onnx` | ArcFace face recognition embedder (112×112) |
| `emap.npy` | ArcFace → inswapper latent projection matrix |
| `inswapper_128.fp16.onnx` | Core 128×128 face swapper (FP16) |
| `GPEN-BFR-256.onnx` | Fast adaptive TRT FP16 face restorer |
| `dfl_xseg.onnx` | Occlusion mask (hair, glasses, hands) |
| `GPEN-BFR-512.onnx` *(optional)* | High-detail 512×512 restorer |
| `GFPGANv1.4.onnx` *(optional)* | Alternative 512×512 restorer |

> Optional: add a `models/models_manifest.json` mapping filenames to SHA-256 hashes — `core/model_manager.py` automatically verifies integrity before building TensorRT engines.

### 3. Launch
Double-click `run.bat` (or set `FACESWAPPRO_PYTHON` if you want to launch with a custom Python environment).
All temp files, TensorRT caches, preferences (`config/preferences.json`), media caches (`cache/media/`), and logs (`logs/`) are stored strictly inside the project folder.

---

## Reproducible Benchmarks & Diagnostics
```bat
:: Probe PyNvVideoCodec NVDEC/NVENC speed, tensor layout & rotation on your clip
.venv\Scripts\python.exe tools\probe_gpu_io.py path\to\video.mp4

:: Benchmark Phase 1 (FFmpeg pipe) vs Phase 2 (Zero-Pipe NV12 GPU)
.venv\Scripts\python.exe tools\bench_test_face.py --face path\to\face.jpg --video path\to\video.mp4
.venv\Scripts\python.exe tools\bench_test_face_p2.py --face path\to\face.jpg --video path\to\video.mp4
```

## Keyboard Shortcuts
- `Space` — Play / Pause monitor
- `F` — Toggle Live Face Swap
- `M` — Toggle marker at playhead
- `I` / `O` — Set Export In / Out points
- `←` / `→` — Step 1 frame (`Shift` + arrows for 10 frames)
- `Ctrl + ,` — Open Preferences

## License
Released under the [MIT License](LICENSE).
