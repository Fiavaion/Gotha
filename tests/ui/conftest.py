import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QSettings

from gotha.skeleton import SkeletonAnimation
from gotha.ui.i18n import set_language
from gotha.video import VideoReader

FRAMES, WIDTH, HEIGHT = 60, 320, 180


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    yield
    set_language(qapp, "en")


@pytest.fixture
def video_path(tmp_path):
    """Frame i is a uniform grey of value 4 * i, so the frame index can be read back."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (WIDTH, HEIGHT))
    for i in range(FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), 4 * i, np.uint8))
    writer.release()
    return path


@pytest.fixture
def reader(video_path):
    with VideoReader(video_path) as reader:
        yield reader


@pytest.fixture
def keypoints():
    """A stick figure walking left to right across the frame. Returns (keypoints, scores)."""
    kp = np.full((FRAMES, 133, 2), np.nan, np.float32)
    scores = np.zeros((FRAMES, 133), np.float32)
    body = {
        0: (0, -70), 1: (-4, -74), 2: (4, -74), 3: (-8, -72), 4: (8, -72),
        5: (-20, -50), 6: (20, -50), 7: (-30, -25), 8: (30, -25), 9: (-34, 0), 10: (34, 0),
        11: (-12, 0), 12: (12, 0), 13: (-14, 35), 14: (14, 35), 15: (-16, 70), 16: (16, 70),
        17: (-20, 74), 20: (20, 74),
    }  # fmt: skip
    for t in range(FRAMES):
        origin = np.array([40 + 4 * t, 90])
        for i, offset in body.items():
            kp[t, i] = origin + offset
            scores[t, i] = 0.9
    scores[:, 10] = 0.1  # right wrist: below the draw threshold
    return kp, scores


@pytest.fixture
def animation():
    """A 15-joint figure raising its right arm over 60 frames."""
    names = (
        "pelvis spine chest neck head l_shoulder l_elbow l_hand r_shoulder r_elbow r_hand "
        "l_hip l_knee r_hip r_knee"
    ).split()
    parents = np.array([-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 0, 13])
    rest = np.array(
        [[0, 95, 0], [0, 110, 0], [0, 130, 0], [0, 145, 0], [0, 160, 0], [-20, 135, 0],
         [-45, 135, 0], [-70, 135, 0], [20, 135, 0], [45, 135, 0], [70, 135, 0], [-10, 90, 0],
         [-10, 50, 0], [10, 90, 0], [10, 50, 0]],
        np.float32,
    )  # fmt: skip
    positions = np.tile(rest, (FRAMES, 1, 1))
    for t in range(FRAMES):
        angle = np.pi / 2 * t / (FRAMES - 1)
        for joint, length in ((9, 25), (10, 50)):
            positions[t, joint] = rest[8] + length * np.array([np.cos(angle), np.sin(angle), 0])
    return SkeletonAnimation(tuple(names), parents, positions, 30.0)
