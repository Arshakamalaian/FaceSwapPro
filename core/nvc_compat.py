"""Single safe import gateway for PyNvVideoCodec on Windows (Qt-free).

On Windows, `PyNvVideoCodec 2.1.0` MUST be imported after `torch` so that
CUDA runtime DLLs are already loaded; otherwise it raises
`ImportError: DLL load failed while importing _PyNvVideoCodec`.
"""

from __future__ import annotations

try:
    import torch  # noqa: F401  # MUST precede PyNvVideoCodec on Windows
except Exception:
    torch = None  # type: ignore

try:
    import PyNvVideoCodec as nvc  # type: ignore
    NVC_OK = True
    NVC_IMPORT_ERROR = ""
except Exception as exc:
    nvc = None
    NVC_OK = False
    NVC_IMPORT_ERROR = repr(exc)
