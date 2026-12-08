"""Read the facts of a video file with ffprobe."""

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from gotha.errors import GothaError
from gotha.ingest.tools import locate, no_window

_HDR_TRANSFERS = ("arib-std-b67", "smpte2084")


@dataclass(frozen=True)
class VideoInfo:
    codec: str
    pix_fmt: str
    width: int
    height: int
    rotation: int  # clockwise degrees a player applies to display the stored frame: 0, 90, 180 or 270
    display_width: int
    display_height: int
    r_frame_rate: Fraction
    avg_frame_rate: Fraction
    variable_frame_rate: bool
    color_transfer: str
    is_hdr: bool
    duration: float
    frame_count: int


def _fraction(text: str) -> Fraction:
    num, _, den = text.partition("/")
    return Fraction(int(num), int(den or 1)) if int(den or 1) else Fraction(0)


def probe(path: str | Path) -> VideoInfo:
    path = Path(path)
    if not path.is_file():
        raise GothaError("source_not_found", f"Video file not found: {path}")
    result = subprocess.run(
        [
            locate("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
            "-show_streams", "-show_format", "-of", "json", str(path),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", **no_window(),
    )
    if result.returncode != 0:
        raise GothaError("probe_failed", f"FFprobe could not read {path.name}: {result.stderr.strip()}")
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise GothaError("no_video_stream", f"{path.name} has no video stream.")
    stream = data["streams"][0]

    # The display matrix stores a counter-clockwise angle; players rotate the other way.
    rotation = 0
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            rotation = round(-float(side["rotation"])) % 360
    width, height = stream["width"], stream["height"]
    swapped = rotation in (90, 270)
    r_rate, avg_rate = _fraction(stream["r_frame_rate"]), _fraction(stream["avg_frame_rate"])
    transfer = stream.get("color_transfer", "unknown")
    return VideoInfo(
        codec=stream["codec_name"],
        pix_fmt=stream.get("pix_fmt", "unknown"),
        width=width,
        height=height,
        rotation=rotation,
        display_width=height if swapped else width,
        display_height=width if swapped else height,
        r_frame_rate=r_rate,
        avg_frame_rate=avg_rate,
        variable_frame_rate=bool(r_rate) and abs(r_rate - avg_rate) / r_rate > Fraction(1, 1000),
        color_transfer=transfer,
        is_hdr=transfer in _HDR_TRANSFERS,
        duration=float(data["format"].get("duration") or stream.get("duration") or 0),
        frame_count=int(stream["nb_read_packets"]),
    )
