import dataclasses
import subprocess
import sys

import numpy as np
import pytest

from gotha.video import VideoReader


def test_reader_reports_properties(reader):
    assert (reader.frame_count, reader.width, reader.height) == (60, 320, 180)
    assert reader.fps == pytest.approx(30.0)


@pytest.mark.parametrize("order", [[0, 1, 2, 3], [10, 11, 12], [5, 40, 3, 59, 0], [20, 20]])
def test_reader_returns_the_requested_frame(reader, order):
    for index in order:
        frame = reader.read(index)
        assert frame.shape == (180, 320, 3) and frame.dtype == np.uint8
        assert frame.mean() == pytest.approx(4 * index, abs=2)


def test_reader_returns_rgb(tmp_path):
    import cv2

    path = tmp_path / "red.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 64))
    writer.write(np.dstack([np.zeros((64, 64)), np.zeros((64, 64)), np.full((64, 64), 255)]).astype(np.uint8))
    writer.release()  # BGR red
    with VideoReader(path) as red:
        r, g, b = red.read(0).reshape(-1, 3).mean(axis=0)
    assert r > 200 and g < 50 and b < 50


@pytest.mark.parametrize("index", [-1, 60, 1000])
def test_reader_rejects_bad_index(reader, index):
    with pytest.raises(ValueError):
        reader.read(index)


def test_reader_rejects_unopenable_file(tmp_path):
    with pytest.raises(OSError):
        VideoReader(tmp_path / "missing.mp4")


def test_animation_accepts_valid_shapes(animation):
    assert animation.frame_count == 60


@pytest.mark.parametrize(
    "change",
    [
        {"parents": np.array([-1, 0])},
        {"positions": np.zeros((5, 14, 3), np.float32)},
        {"positions": np.zeros((5, 15, 2), np.float32)},
        {"positions": np.zeros((15, 3), np.float32)},
        {"positions": np.zeros((0, 15, 3), np.float32)},
        {"parents": np.full(15, 99)},
        {"fps": 0.0},
    ],
)
def test_animation_rejects_bad_data(animation, change):
    with pytest.raises(ValueError):
        dataclasses.replace(animation, **change)


def test_solver_modules_import_without_pyside6():
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'PySide6':\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import gotha.video, gotha.skeleton\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
