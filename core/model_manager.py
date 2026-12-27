"""Smart ONNX/TensorRT model manager with keyed caches and LRU VRAM eviction.

Key improvements over legacy Rope:
1. Keyed TensorRT cache folders: each (model, input_size, batch) gets its own
   subdirectory so changing settings NEVER causes shape-mismatch crashes.
2. Fast FP16 execution: prefers TensorRT FP16 for core models (det_10g,
   w600k_r50, inswapper_128.fp16) and CUDA EP (with fast heuristic cuDNN
   search) for optional restorers/maskers so they load in < 1 second instead
   of stalling the UI for minutes building TRT engines.
3. Adaptive Restorer selector: picks skip / GPEN-256 / GFPGAN-512 based on
   actual face bounding-box width in pixels.
4. LRU VRAM budget: automatically unloads idle optional models when VRAM
   exceeds the configured budget (ideal for 6 GB laptop GPUs like RTX 3060).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.session_logger import log_info, log_warning

try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore


@contextmanager
def trt_cache_lock(cache_path: Path):
    """Windows-safe cross-process file lock preventing concurrent TRT cache corruption."""
    cache_path.mkdir(parents=True, exist_ok=True)
    lock_file = cache_path / ".trt_build.lock"
    fh = None
    locked = False
    try:
        fh = open(lock_file, "a+b")
        if msvcrt is not None:
            # Lock 1 byte from start of file (blocking until available)
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    locked = True
                    break
                except OSError:
                    time.sleep(0.2)
        yield
    finally:
        if fh is not None:
            if locked and msvcrt is not None:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            try:
                fh.close()
            except OSError:
                pass

os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

try:
    import tensorrt_libs  # type: ignore  # ensures TRT DLL dir is added on Windows
    trt_dir = os.path.dirname(tensorrt_libs.__file__)
    if os.path.isdir(trt_dir) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(trt_dir)
except Exception:
    pass

import onnxruntime as ort

ort.set_default_logger_severity(3)


def get_vram_usage_mb() -> tuple[int, int]:
    """Return (used_mb, total_mb) on CUDA device 0, or (0, 0) if unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return (total_b - free_b) // (1024 * 1024), total_b // (1024 * 1024)
    except Exception:
        pass
    return 0, 0


_VERIFIED_MODELS: set[str] = set()


def verify_model_integrity(model_path: Path, manifest_path: Path | None = None) -> tuple[bool, str]:
    """Lightweight pre-TRT integrity check: non-zero size, ONNX header sanity, optional SHA-256.

    If `models_manifest.json` exists alongside the model (or at `manifest_path`),
    compares the file's SHA-256 digest against the manifest entry.
    """
    p = Path(model_path)
    if not p.is_file():
        return False, f"Missing model file: {p}"
    try:
        size = p.stat().st_size
    except OSError as exc:
        return False, f"Unreadable model file {p.name}: {exc}"
    if size < 1024:
        return False, f"Model file {p.name} is suspiciously small ({size} bytes)"

    # Lightweight ONNX header sanity check (protobuf wire bytes; reject HTML/blank zeros)
    try:
        with p.open("rb") as fh:
            head = fh.read(64)
        if not head or all(b == 0 for b in head):
            return False, f"Model file {p.name} header is all zeros (corrupted)"
        head_low = head.lstrip().lower()
        if head_low.startswith((b"<!doctype", b"<html", b"version https://git-lfs")):
            return False, f"Model file {p.name} appears to be a text/pointer file, not ONNX weights"
    except OSError as exc:
        return False, f"Failed reading header of {p.name}: {exc}"

    mp = manifest_path or (p.parent / "models_manifest.json")
    if mp.is_file():
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            expected = manifest.get(p.name) if isinstance(manifest, dict) else None
            if isinstance(expected, str) and len(expected) == 64:
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    while True:
                        chunk = fh.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                actual = h.hexdigest()
                if actual.lower() != expected.lower():
                    return False, f"SHA-256 mismatch for {p.name}: expected {expected[:12]}…, got {actual[:12]}…"
                return True, f"SHA-256 OK ({p.name})"
        except Exception as exc:
            log_warning(f"Could not verify models_manifest.json for {p.name}: {exc}")

    return True, f"Header OK ({p.name}, {size // (1024 * 1024)} MB)"


class ModelManager:
    """Lazy-loading, LRU-managed ONNXRuntime session registry."""

    CORE_MODELS = ("retinaface", "arcface", "inswapper")
    OPTIONAL_MODELS = ("gfpgan512", "gpen256", "gpen512", "dfl_xseg", "occluder")

    MODEL_FILES = {
        "retinaface": "det_10g.onnx",
        "arcface": "w600k_r50.onnx",
        "inswapper": "inswapper_128.fp16.onnx",
        "gfpgan512": "GFPGANv1.4.onnx",
        "gpen256": "GPEN-BFR-256.onnx",
        "gpen512": "GPEN-BFR-512.onnx",
        "dfl_xseg": "dfl_xseg.onnx",
        "occluder": "occluder.onnx",
    }

    def __init__(
        self,
        models_dir: Path,
        trt_cache_dir: Path,
        *,
        use_trt: bool = True,
        vram_budget_mb: int = 4500,
        execution_provider: str = "auto",
        trt_opt_level: int = 2,
    ):
        self.models_dir = Path(models_dir)
        self.trt_cache_dir = Path(trt_cache_dir)
        self.trt_cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_trt = bool(use_trt)
        self.execution_provider = str(execution_provider or "auto").lower()
        self.vram_budget_mb = int(vram_budget_mb)
        self.trt_opt_level = max(0, min(5, int(trt_opt_level)))

        self._sessions: dict[str, ort.InferenceSession] = {}
        self._backends: dict[str, str] = {}
        self._last_used: dict[str, float] = {}
        self._emap: np.ndarray | None = None

        self._avail_providers = set(ort.get_available_providers())

    def _model_path(self, key: str) -> Path:
        p = self.models_dir / self.MODEL_FILES[key]
        if not p.is_file():
            raise FileNotFoundError(f"Model file missing: {p}")
        return p

    def _make_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.enable_cpu_mem_arena = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return opts

    def _cuda_provider(self) -> tuple[str, dict[str, Any]]:
        return (
            "CUDAExecutionProvider",
            {
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            },
        )

    def _trt_provider(
        self,
        cache_key: str,
        *,
        cuda_graph: bool = True,
        profile_shapes: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        cache_path = self.trt_cache_dir / cache_key
        cache_path.mkdir(parents=True, exist_ok=True)
        opts: dict[str, Any] = {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_path),
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": str(cache_path),
            "trt_builder_optimization_level": self.trt_opt_level,
        }
        if profile_shapes:
            opts.update(profile_shapes)
        if cuda_graph:
            opts["trt_cuda_graph_enable"] = True
        return ("TensorrtExecutionProvider", opts)

    @staticmethod
    def _batch_profile_shapes(key: str, opt_batch: int = 4, max_batch: int = 8) -> dict[str, str] | None:
        if key == "inswapper":
            # Inswapper ONNX has dynamic batch on `target` ['N',3,128,128] and fixed [1,512] on `source`.
            return {
                "trt_profile_min_shapes": "target:1x3x128x128,source:1x512",
                "trt_profile_opt_shapes": f"target:{opt_batch}x3x128x128,source:1x512",
                "trt_profile_max_shapes": f"target:{max_batch}x3x128x128,source:1x512",
            }
        if key == "dfl_xseg":
            return {
                "trt_profile_min_shapes": "xseg_input:0:1x256x256x3",
                "trt_profile_opt_shapes": f"xseg_input:0:{opt_batch}x256x256x3",
                "trt_profile_max_shapes": f"xseg_input:0:{max_batch}x256x256x3",
            }
        # GPEN-BFR-256.onnx has a fixed batch=1 input shape [1,3,256,256].
        return None

    def _evict_if_over_budget(self, keep_key: str) -> None:
        used_mb, total_mb = get_vram_usage_mb()
        if total_mb == 0 or used_mb <= self.vram_budget_mb:
            return
        candidates = [
            (self._last_used.get(k, 0.0), k)
            for k in list(self._sessions.keys())
            if k in self.OPTIONAL_MODELS and k != keep_key
        ]
        candidates.sort()  # oldest first (LRU)
        for _ts, victim in candidates:
            self.unload(victim)
            used_mb, _ = get_vram_usage_mb()
            if used_mb <= self.vram_budget_mb:
                break

    def unload(self, key: str) -> None:
        if key in self._sessions:
            del self._sessions[key]
            self._backends.pop(key, None)
            self._last_used.pop(key, None)
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def unload_all(self) -> None:
        self._sessions.clear()
        self._backends.clear()
        self._last_used.clear()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_emap(self) -> np.ndarray:
        if self._emap is None:
            emap_path = self.models_dir / "emap.npy"
            if not emap_path.is_file():
                raise FileNotFoundError(f"Missing emap.npy in {self.models_dir}")
            self._emap = np.load(emap_path).astype(np.float32)
        return self._emap

    def get_session(
        self,
        key: str,
        *,
        allow_trt: bool | None = None,
        input_tag: str = "default",
        batch_size: int = 1,
    ) -> ort.InferenceSession:
        """Load (or return cached) session for `key`, respecting LRU VRAM budget.

        When `batch_size > 1` (used only by export worker), builds/loads a separate
        dynamic-batch TRT profile cached under `<key>_<tag>_b<batch_size>_fp16`.
        """
        batch_size = max(1, int(batch_size))
        sess_key = key if batch_size == 1 else f"{key}_b{batch_size}"
        if sess_key in self._sessions:
            self._last_used[sess_key] = time.monotonic()
            return self._sessions[sess_key]

        self._evict_if_over_budget(keep_key=sess_key)
        model_path = self._model_path(key)
        mp_key = str(model_path.resolve())
        if mp_key not in _VERIFIED_MODELS:
            ok, msg = verify_model_integrity(model_path)
            if ok:
                _VERIFIED_MODELS.add(mp_key)
                log_info(f"Model integrity check passed: {msg}")
            else:
                log_warning(f"Model integrity warning before session init: {msg}")
        opts = self._make_session_options()

        ep = (self.execution_provider or "auto").lower()
        if ep == "cpu":
            providers: list = ["CPUExecutionProvider"]
            want_trt = False
            cache_path = None
            cache_key = ""
        elif ep == "cuda":
            providers = []
            if "CUDAExecutionProvider" in self._avail_providers:
                providers.append(self._cuda_provider())
            providers.append("CPUExecutionProvider")
            want_trt = False
            cache_path = None
            cache_key = ""
        else:
            # "auto", "tensorrt", or "tensorrt_nograph"
            if allow_trt is None:
                want_trt = self.use_trt and (key in self.CORE_MODELS)
            else:
                want_trt = self.use_trt and allow_trt
            if ep in ("tensorrt", "tensorrt_nograph"):
                want_trt = allow_trt is not False
            providers = []
            cache_path = None
            cache_key = ""
            if want_trt and "TensorrtExecutionProvider" in self._avail_providers:
                opt_tag = f"_o{self.trt_opt_level}" if self.trt_opt_level != 2 else ""
                cache_key = f"{key}_{input_tag}_b{batch_size}_fp16{opt_tag}"
                cache_path = self.trt_cache_dir / cache_key
                profile_shapes = self._batch_profile_shapes(key, opt_batch=batch_size, max_batch=max(8, batch_size)) if batch_size > 1 else None
                providers.append(self._trt_provider(cache_key, cuda_graph=False, profile_shapes=profile_shapes))
            if "CUDAExecutionProvider" in self._avail_providers:
                providers.append(self._cuda_provider())
            providers.append("CPUExecutionProvider")

        sess = None
        if want_trt and cache_path is not None:
            # Disable TensorRT CUDA Graphs by default: ORT's cudaGraphLaunch throws
            # `CUDA failure 400: invalid resource handle` when used with dynamic
            # PyTorch IOBinding buffer pointers across threads/streams.
            try_graph = False
            profile_shapes = self._batch_profile_shapes(key, opt_batch=batch_size, max_batch=max(8, batch_size)) if batch_size > 1 else None
            for cg_flag in ([True, False] if try_graph else [False]):
                try:
                    trt_prov = self._trt_provider(cache_key, cuda_graph=cg_flag, profile_shapes=profile_shapes)
                    p_list = [trt_prov] + [p for p in providers if not (isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider")]
                    with trt_cache_lock(cache_path):
                        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=p_list)
                    break
                except Exception as exc:
                    log_warning(f"TRT init attempt (b={batch_size}, cuda_graph={cg_flag}) failed for {key}: {exc}")
            if sess is None:
                log_warning(f"TRT init failed for {sess_key}; falling back to CUDA/CPU")
                fb_providers = [p for p in providers if not (isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider")]
                try:
                    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=fb_providers)
                except Exception as exc2:
                    log_warning(f"CUDA fallback failed for {sess_key} ({exc2}); falling back to CPU")
                    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        else:
            try:
                sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
            except Exception as exc:
                log_warning(f"Provider init failed for {sess_key} ({exc}); falling back to CPU")
                sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

        active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
        log_info(f"Loaded model {sess_key} -> {active} (ep={ep})")
        self._sessions[sess_key] = sess
        self._backends[sess_key] = active
        self._last_used[sess_key] = time.monotonic()
        return sess

    def active_backend(self, key: str) -> str:
        return self._backends.get(key, "unloaded")

    def choose_restorer(self, mode: str, face_width_px: float, mid_px: int = 90, high_px: int = 9999) -> str | None:
        """Pick the optimal restorer key.

        Adaptive mode stays strictly on fast TRT FP16 `gpen256` (avoiding the
        180-240ms CUDA FP32 `gfpgan512` trap). `gfpgan512`/`gpen512` are only
        used when explicitly selected by the user.
        """
        if mode == "none":
            return None
        if mode in ("gpen256", "gfpgan512", "gpen512"):
            return mode
        if face_width_px < mid_px:
            return None
        if face_width_px >= high_px:
            return "gfpgan512"
        return "gpen256"

    def backend_report(self) -> str:
        """Compact live backend summary for the monitor HUD (e.g. rf:TRT | swap:TRT | rest:TRT | xseg:TRT)."""
        def _short(key: str) -> str:
            b = self._backends.get(key) or self._backends.get(f"{key}_b4")
            if not b:
                return "—"
            if "Tensorrt" in b:
                return "TRT"
            if "CUDA" in b:
                return "CUDA"
            return "CPU"

        rest_key = "gpen256" if ("gpen256" in self._backends or "gpen256_b4" in self._backends) else (
            "gfpgan512" if "gfpgan512" in self._backends else (
                "gpen512" if "gpen512" in self._backends else "gpen256"
            )
        )
        return f"rf:{_short('retinaface')} | swap:{_short('inswapper')} | rest:{_short(rest_key)} | xseg:{_short('dfl_xseg')}"

    def status_summary(self) -> dict[str, Any]:
        used, total = get_vram_usage_mb()
        return {
            "loaded": dict(self._backends),
            "vram_used_mb": used,
            "vram_total_mb": total,
        }
