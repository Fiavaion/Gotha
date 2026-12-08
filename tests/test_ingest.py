import hashlib
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import pytest

from gotha.errors import GothaError
from gotha.ingest import import_video, probe
from gotha.ingest.importer import proxy_frame_rate
from gotha.take import Take


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _opencv_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    return count


def _import(tmp_path, clip, **kwargs):
    take = Take.create(tmp_path / "take", "t")
    camera = import_video(take, clip, **kwargs)
    return take, camera


def _check_proxy(take, camera, clip):
    source = take.folder / camera.source_file
    assert _sha256(source) == _sha256(clip) == camera.source_sha256
    assert camera.source_name == clip.name
    proxy = probe(take.folder / camera.proxy_file)
    assert proxy.pix_fmt == "yuv420p"
    assert proxy.rotation == 0
    assert proxy.r_frame_rate == proxy.avg_frame_rate == take.frame_rate
    assert proxy.width % 2 == 0 and proxy.height % 2 == 0
    assert (camera.width, camera.height) == (proxy.width, proxy.height)
    assert camera.frame_count == _opencv_frame_count(take.folder / camera.proxy_file)
    assert abs(camera.frame_count - proxy.duration * float(take.frame_rate)) <= 1
    assert Take.open(take.folder).cameras == [camera]
    return proxy


def test_probe_rotation_and_vfr(clips):
    assert probe(clips["cfr"]).rotation == 0
    rotated = probe(clips["rotated"])
    assert rotated.rotation in (90, 270)
    assert (rotated.width, rotated.height) == (320, 180)
    assert (rotated.display_width, rotated.display_height) == (180, 320)
    vfr = probe(clips["vfr"])
    assert vfr.r_frame_rate != vfr.avg_frame_rate and vfr.variable_frame_rate
    assert not probe(clips["cfr"]).variable_frame_rate


def test_import_constant_rate(tmp_path, clips):
    take, camera = _import(tmp_path, clips["cfr"])
    proxy = _check_proxy(take, camera, clips["cfr"])
    assert (camera.id, take.frame_rate) == ("cam01", Fraction(25))
    assert (proxy.width, proxy.height) == (320, 180)
    assert camera.source["variable_frame_rate"] is False


def test_import_rotated_is_upright(tmp_path, clips):
    take, camera = _import(tmp_path, clips["rotated"])
    proxy = _check_proxy(take, camera, clips["rotated"])
    assert proxy.width < proxy.height
    assert camera.source["rotation"] in (90, 270)


def test_import_variable_rate_becomes_constant(tmp_path, clips):
    take, camera = _import(tmp_path, clips["vfr"])
    assert camera.source["variable_frame_rate"] is True
    _check_proxy(take, camera, clips["vfr"])


def test_import_hdr_is_tonemapped_to_bt709(tmp_path, clips):
    if not clips["hdr"].exists():
        pytest.skip("this FFmpeg has no libx265 encoder")
    assert probe(clips["hdr"]).is_hdr
    take, camera = _import(tmp_path, clips["hdr"])
    proxy = _check_proxy(take, camera, clips["hdr"])
    assert proxy.color_transfer == "bt709" and not proxy.is_hdr


def test_camera_ids_and_progress(tmp_path, clips):
    take, first = _import(tmp_path, clips["cfr"])
    seen = []
    second = import_video(take, clips["cfr"], progress=seen.append)
    assert (first.id, second.id) == ("cam01", "cam02")
    assert seen and seen[-1] == 1.0 and all(0 <= value <= 1 for value in seen)
    with pytest.raises(GothaError) as error:
        import_video(take, clips["cfr"], camera_id="cam01")
    assert error.value.code == "camera_exists"


def test_missing_file(tmp_path, ffmpeg):
    take = Take.create(tmp_path / "t", "t")
    with pytest.raises(GothaError) as error:
        import_video(take, tmp_path / "nope.mp4")
    assert error.value.code == "source_not_found"


def test_text_file_is_not_a_video(tmp_path, ffmpeg):
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is not a video")
    take = Take.create(tmp_path / "t", "t")
    with pytest.raises(GothaError) as error:
        import_video(take, fake)
    assert error.value.code == "probe_failed"
    assert list(take.video_dir.iterdir()) == []


def test_audio_only_file_has_no_video_stream(tmp_path, ffmpeg):
    audio = tmp_path / "tone.m4a"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=duration=1", str(audio)],
        check=True,
    )
    with pytest.raises(GothaError) as error:
        probe(audio)
    assert error.value.code == "no_video_stream"


def test_failed_encode_leaves_no_files(tmp_path, clips, monkeypatch):
    take = Take.create(tmp_path / "t", "t")
    take.frame_rate = Fraction(-1)  # an invalid fps makes FFmpeg fail after the source is copied
    with pytest.raises(GothaError) as error:
        import_video(take, clips["cfr"])
    assert error.value.code == "proxy_failed"
    assert error.value.message
    assert list(take.video_dir.iterdir()) == []
    assert take.cameras == []


def test_missing_ffmpeg(tmp_path, clips, monkeypatch):
    monkeypatch.setenv("GOTHA_FFPROBE", "")
    monkeypatch.setenv("PATH", "")
    with pytest.raises(GothaError) as error:
        probe(clips["cfr"])
    assert error.value.code == "ffmpeg_missing"


def test_missing_h264_encoder(tmp_path, clips, monkeypatch):
    monkeypatch.setattr("gotha.ingest.importer._has_h264_encoder", lambda ffmpeg: False)
    take = Take.create(tmp_path / "t", "t")
    with pytest.raises(GothaError) as error:
        import_video(take, clips["cfr"])
    assert error.value.code == "h264_encoder_missing"


def test_proxy_frame_rate_snapping():
    def info(avg):
        return type("Info", (), {"avg_frame_rate": avg, "r_frame_rate": avg})()

    assert proxy_frame_rate(info(Fraction(2997, 100))) == Fraction(30000, 1001)
    assert proxy_frame_rate(info(Fraction(5, 1))) == Fraction(5)
    assert proxy_frame_rate(info(Fraction(22500000, 966667))) == Fraction(22500000, 966667).limit_denominator(1001)


def test_core_imports_without_pyside6():
    script = (
        "import sys; sys.modules['PySide6'] = None; "
        "import gotha.take, gotha.ingest, gotha.cli"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cancelled_encode_stops_ffmpeg_and_leaves_no_files(tmp_path, clips, monkeypatch):
    started = []

    class Spy(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    class Stop(Exception):
        pass

    def stop(fraction):
        raise Stop

    monkeypatch.setattr(subprocess, "Popen", Spy)
    take = Take.create(tmp_path / "t", "t")
    with pytest.raises(Stop):
        import_video(take, clips["cfr"], progress=stop)
    assert started and all(process.poll() is not None for process in started)
    assert list(take.video_dir.iterdir()) == []
    assert take.cameras == []
