"""Locate the system FFmpeg tools."""

import os
import shutil
import subprocess
import sys

from gotha.errors import GothaError


def locate(name: str) -> str:
    """Return the path of ``ffmpeg`` or ``ffprobe``, honouring GOTHA_FFMPEG / GOTHA_FFPROBE."""
    path = os.environ.get(f"GOTHA_{name.upper()}") or shutil.which(name)
    if not path:
        raise GothaError(
            "ffmpeg_missing",
            f"{name} was not found. Install FFmpeg or set GOTHA_{name.upper()} to its path.",
        )
    return path


def no_window() -> dict[str, int]:
    """Keyword arguments for ``subprocess`` that keep a console window from flashing up on Windows."""
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
