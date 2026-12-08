"""Import a video into a take: untouched source copy plus a normalised proxy (ADR-0003)."""

import hashlib
import subprocess
import tempfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

from gotha.errors import GothaError
from gotha.ingest.probe import VideoInfo, probe
from gotha.ingest.tools import locate, no_window
from gotha.take import Camera, Take, rate_text

_STANDARD_RATES = (
    Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001),
    Fraction(30), Fraction(50), Fraction(60000, 1001), Fraction(60),
)
_HDR_TO_SDR = (
    "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
    "zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
)
_CHUNK = 1 << 20
_STDERR_TAIL = 2000


def proxy_frame_rate(info: VideoInfo) -> Fraction:
    """The source's average rate, snapped to a standard rate when within 1%."""
    rate = info.avg_frame_rate or info.r_frame_rate
    nearest = min(_STANDARD_RATES, key=lambda standard: abs(standard - rate))
    if abs(nearest - rate) / nearest <= Fraction(1, 100):
        return nearest
    return rate.limit_denominator(1001)


def _copy_with_hash(source: Path, target: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as reader, target.open("wb") as writer:
        while chunk := reader.read(_CHUNK):
            digest.update(chunk)
            writer.write(chunk)
    return digest.hexdigest()


def _encode_proxy(
    ffmpeg: str, source: Path, target: Path, info: VideoInfo, rate: Fraction,
    progress: Callable[[float], None] | None,
) -> None:
    filters = [_HDR_TO_SDR] if info.is_hdr else []
    filters += [
        f"fps={rate_text(rate)}",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2:out_color_matrix=bt709:out_range=tv",
        "format=yuv420p",
    ]
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", ",".join(filters),
        "-c:v", "libx264", "-crf", "14", "-g", "10", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(target),
    ]
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8", errors="replace",
            **no_window(),
        ) as process:
            try:
                for line in process.stdout:
                    key, _, value = line.strip().partition("=")
                    if progress and key == "out_time_us" and value.lstrip("-").isdigit() and info.duration > 0:
                        progress(min(max(int(value) / 1e6 / info.duration, 0.0), 1.0))
            except BaseException:
                process.terminate()
                raise
        if process.returncode != 0:
            errors.seek(0)
            tail = errors.read().decode("utf-8", errors="replace")[-_STDERR_TAIL:]
            raise GothaError("proxy_failed", f"FFmpeg could not write the proxy:\n{tail}")
    if progress:
        progress(1.0)


def _has_h264_encoder(ffmpeg: str) -> bool:
    result = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, **no_window())
    return "libx264" in result.stdout


def import_video(
    take: Take, source: str | Path, camera_id: str | None = None,
    progress: Callable[[float], None] | None = None,
) -> Camera:
    source = Path(source)
    ffmpeg = locate("ffmpeg")
    info = probe(source)
    if not _has_h264_encoder(ffmpeg):
        raise GothaError("h264_encoder_missing", "This FFmpeg has no libx264 encoder; install a full build.")
    camera_id = camera_id or take.next_camera_id()
    if any(camera.id == camera_id for camera in take.cameras):
        raise GothaError("camera_exists", f"Camera {camera_id} is already in this take.")
    rate = take.frame_rate or proxy_frame_rate(info)

    source_path = take.video_dir / f"{camera_id}.source{source.suffix}"
    proxy_path = take.video_dir / f"{camera_id}.mp4"
    take.video_dir.mkdir(parents=True, exist_ok=True)
    try:
        sha256 = _copy_with_hash(source, source_path)
        _encode_proxy(ffmpeg, source, proxy_path, info, rate, progress)
        proxy = probe(proxy_path)
    except BaseException:
        source_path.unlink(missing_ok=True)
        proxy_path.unlink(missing_ok=True)
        raise

    camera = Camera(
        id=camera_id,
        source_file=source_path.relative_to(take.folder).as_posix(),
        proxy_file=proxy_path.relative_to(take.folder).as_posix(),
        source_name=source.name,
        source_sha256=sha256,
        source={
            "codec": info.codec, "pix_fmt": info.pix_fmt, "width": info.width, "height": info.height,
            "rotation": info.rotation, "r_frame_rate": rate_text(info.r_frame_rate),
            "avg_frame_rate": rate_text(info.avg_frame_rate),
            "variable_frame_rate": info.variable_frame_rate, "color_transfer": info.color_transfer,
            "duration": info.duration,
        },
        width=proxy.width, height=proxy.height, frame_count=proxy.frame_count,
    )
    take.cameras.append(camera)
    take.frame_rate = rate
    take.save()
    return camera
