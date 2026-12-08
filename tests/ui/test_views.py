import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt

from gotha.skeleton import SkeletonAnimation
from gotha.ui.skeleton_view import SkeletonView
from gotha.ui.video_view import LEFT_COLOR, RIGHT_COLOR, VideoView


def count_color(image, center, color, radius=8):
    found = 0
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            pixel = image.pixelColor(int(center.x()) + dx, int(center.y()) + dy)
            if all(abs(a - b) <= 12 for a, b in zip(pixel.getRgb()[:3], color.getRgb()[:3])):
                found += 1
    return found


def keypoint_at(view, kp, frame, index):
    rect = view.image_rect()
    scale = rect.width() / 320
    x, y = kp[frame, index]
    return QPointF(rect.x() + x * scale, rect.y() + y * scale)


def test_video_view_draws_overlay_only_for_confident_points(qtbot, reader, keypoints):
    kp, scores = keypoints
    view = VideoView()
    qtbot.addWidget(view)
    view.resize(640, 480)
    view.set_source(reader, kp, scores)
    view.set_frame(10)
    image = view.grab().toImage()
    assert count_color(image, keypoint_at(view, kp, 10, 15), LEFT_COLOR) > 10  # left ankle
    assert count_color(image, keypoint_at(view, kp, 10, 16), RIGHT_COLOR) > 10  # right ankle
    assert count_color(image, keypoint_at(view, kp, 10, 10), RIGHT_COLOR) == 0  # score 0.1


def test_video_view_keeps_aspect_ratio(qtbot, reader):
    view = VideoView()
    qtbot.addWidget(view)
    view.resize(640, 480)
    view.set_source(reader)
    rect = view.image_rect()
    assert rect.width() / rect.height() == pytest.approx(320 / 180, rel=1e-3)
    assert rect.width() <= 640 and rect.height() <= 480


def test_video_view_follows_the_keypoints_between_frames(qtbot, reader, keypoints):
    kp, scores = keypoints
    view = VideoView()
    qtbot.addWidget(view)
    view.resize(640, 480)
    view.set_source(reader, kp, scores)
    view.set_frame(40)
    image = view.grab().toImage()
    assert count_color(image, keypoint_at(view, kp, 40, 15), LEFT_COLOR) > 10
    assert count_color(image, keypoint_at(view, kp, 5, 15), LEFT_COLOR) == 0


def test_video_view_rejects_bad_keypoint_shapes(qtbot, reader, keypoints):
    kp, scores = keypoints
    view = VideoView()
    qtbot.addWidget(view)
    with pytest.raises(ValueError):
        view.set_source(reader, kp[:, :17], scores[:, :17])
    with pytest.raises(ValueError):
        view.set_source(reader, kp, scores[:-1])
    with pytest.raises(ValueError):
        view.set_source(reader, kp, None)


def test_skeleton_view_changes_with_frame_and_keyboard_orbit(qtbot, animation):
    view = SkeletonView()
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.set_animation(animation)
    first = view.grab().toImage()
    assert first != SkeletonView().grab().toImage()  # not just the empty state
    view.set_frame(59)
    raised = view.grab().toImage()
    assert raised != first
    qtbot.keyClick(view, Qt.Key.Key_Left)
    orbited = view.grab().toImage()
    assert orbited != raised
    qtbot.keyClick(view, Qt.Key.Key_Home)
    qtbot.keyClick(view, Qt.Key.Key_Plus)
    zoomed = view.grab().toImage()
    assert zoomed != raised
    qtbot.keyClick(view, Qt.Key.Key_Minus)
    qtbot.keyClick(view, Qt.Key.Key_Home)
    assert view.grab().toImage() == raised


def test_skeleton_view_is_framed_inside_the_widget(qtbot, animation):
    view = SkeletonView()
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.set_animation(animation)
    image = view.grab().toImage()
    bone = (120, 220, 255)
    xs, ys = zip(
        *[
            (x, y)
            for x in range(400)
            for y in range(400)
            if image.pixelColor(x, y).getRgb()[:3] == bone
        ]
    )
    assert min(xs) > 10 and max(xs) < 390 and min(ys) > 10 and max(ys) < 390
    assert np.ptp(ys) > 100


def test_skeleton_view_mouse_drag_orbits(qtbot, animation):
    view = SkeletonView()
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.set_animation(animation)
    before = view.grab().toImage()
    qtbot.mousePress(view, Qt.MouseButton.LeftButton, pos=QPoint(200, 200))
    qtbot.mouseMove(view, QPoint(240, 210))
    qtbot.mouseRelease(view, Qt.MouseButton.LeftButton, pos=QPoint(240, 210))
    assert view.grab().toImage() != before


def test_skeleton_view_keeps_a_far_travelling_pose_in_the_middle(qtbot, animation):
    positions = animation.positions.copy()
    positions[:, :, 2] += np.linspace(0, 1000, len(positions))[:, None]  # walks 10 m away
    view = SkeletonView()
    qtbot.addWidget(view)
    view.resize(400, 400)
    view.set_animation(SkeletonAnimation(animation.joint_names, animation.parents, positions, animation.fps))
    view.set_frame(len(positions) - 1)
    image = view.grab().toImage()
    bone = (120, 220, 255)
    ys = [y for x in range(400) for y in range(400) if image.pixelColor(x, y).getRgb()[:3] == bone]
    assert ys and min(ys) > 10 and max(ys) < 390 and np.ptp(ys) > 100
