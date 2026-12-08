"""One onnxruntime session helper: CUDA when it is there, CPU otherwise."""

from __future__ import annotations

from pathlib import Path

import onnxruntime

_WANTED = ("CUDAExecutionProvider", "CPUExecutionProvider")
_preloaded = False


def open_session(path: str | Path) -> onnxruntime.InferenceSession:
    """Open `path`; the provider actually in use is `session.get_providers()[0]`."""
    global _preloaded
    if not _preloaded:
        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
        _preloaded = True
    available = onnxruntime.get_available_providers()
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3  # the exported graphs log hundreds of unused-initializer warnings
    return onnxruntime.InferenceSession(str(path), options, providers=[p for p in _WANTED if p in available])
