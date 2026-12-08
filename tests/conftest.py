import shutil
import subprocess
from pathlib import Path

import pytest

_SIZE = "size=320x180"


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are not on PATH")
    return path


@pytest.fixture(scope="session")
def clips(ffmpeg, tmp_path_factory) -> dict[str, Path]:
    """Tiny real clips: constant rate, rotated, variable rate and HEVC 10-bit HLG."""
    folder = tmp_path_factory.mktemp("clips")
    clips = {name: folder / f"{name}.mp4" for name in ("cfr", "rotated", "vfr", "hdr")}
    lavfi = ["-f", "lavfi", "-i"]
    _ffmpeg(*lavfi, f"testsrc2={_SIZE}:rate=25:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clips["cfr"]))
    _ffmpeg("-display_rotation", "90", "-i", str(clips["cfr"]), "-c", "copy", str(clips["rotated"]))
    _ffmpeg(
        *lavfi, f"testsrc2={_SIZE}:rate=30:duration=1", *lavfi, f"testsrc2={_SIZE}:rate=15:duration=1",
        "-filter_complex", "[0][1]concat=n=2:v=1[v]", "-map", "[v]", "-fps_mode", "vfr",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clips["vfr"]),
    )
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if "libx265" in encoders:
        _ffmpeg(
            *lavfi, f"testsrc2={_SIZE}:rate=25:duration=2", "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
            "-x265-params", "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc:log-level=error",
            str(clips["hdr"]),
        )
    return clips
