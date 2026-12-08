"""The solved skeleton drawn with QPainter through a numpy orbit camera."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QEvent, QLineF, QPointF, Qt
from PySide6.QtGui import QColor, QFocusEvent, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen, QWheelEvent
from PySide6.QtWidgets import QWidget

from gotha.skeleton import SkeletonAnimation

BACKGROUND = QColor(30, 30, 34)
GRID_COLOR = QColor(110, 110, 120)
BONE_COLOR = QColor(120, 220, 255)
JOINT_COLOR = QColor(255, 255, 255)
FOCUS_COLOR = QColor(255, 221, 0)

_FOV = math.radians(45)
_NEAR = 1.0  # cm
_HOME_YAW = math.radians(30)
_HOME_PITCH = math.radians(20)
_MAX_PITCH = math.radians(85)
_KEY_STEP = math.radians(5)
_GRID_STEP = 50.0  # cm
_UP = np.array([0.0, 1.0, 0.0])


class SkeletonView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._animation: SkeletonAnimation | None = None
        self._index = 0
        self._yaw, self._pitch = _HOME_YAW, _HOME_PITCH
        self._home_distance = self._distance = 100.0
        self._target = np.zeros(3)
        self._grid = np.zeros((0, 2, 3))
        self._drag_from: QPointF | None = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(160, 160)
        self.retranslate()

    def retranslate(self) -> None:
        self._empty_text = self.tr("No solve yet. The 3D skeleton appears here.")
        self.setAccessibleName(self.tr("3D skeleton"))
        self._update_description()
        self.update()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_animation(self, animation: SkeletonAnimation | None) -> None:
        self._animation = animation
        self._index = 0
        self._yaw, self._pitch = _HOME_YAW, _HOME_PITCH
        if animation is not None:
            self._frame_animation(animation)
            self._follow()
        self._update_description()
        self.update()

    def _frame_animation(self, animation: SkeletonAnimation) -> None:
        points = animation.positions.reshape(-1, 3)
        size = np.linalg.norm(animation.positions.max(axis=1) - animation.positions.min(axis=1), axis=1)
        radius = max(float(size.max()) / 2, 1.0)  # the largest pose, wherever it is
        self._home_distance = self._distance = radius / math.sin(_FOV / 2) * 1.1
        reach = max(np.abs(points[:, [0, 2]]).max(), 2 * _GRID_STEP)
        half = math.ceil(reach / _GRID_STEP) * _GRID_STEP
        lines = np.arange(-half, half + 1, _GRID_STEP)
        ends = np.array([-half, half])
        along_z = [[(x, 0, ends[0]), (x, 0, ends[1])] for x in lines]
        along_x = [[(ends[0], 0, z), (ends[1], 0, z)] for z in lines]
        self._grid = np.array(along_z + along_x, dtype=float)

    def set_frame(self, index: int) -> None:
        if self._animation is not None:
            index = min(index, self._animation.frame_count - 1)
        self._index = index
        self._follow()
        self._update_description()
        self.update()

    def _follow(self) -> None:
        """Keep the pose in the middle of the view, however far the performer has moved."""
        joints = self._animation.positions[self._index]
        self._target = (joints.min(axis=0) + joints.max(axis=0)) / 2

    def _update_description(self) -> None:
        if self._animation is None:
            self.setAccessibleDescription(self._empty_text)
            return
        text = self.tr(
            "Skeleton at frame {0} of {1}. Arrow keys orbit, plus and minus zoom, Home resets the view."
        )
        self.setAccessibleDescription(text.format(self._index + 1, self._animation.frame_count))

    def _basis(self) -> tuple[np.ndarray, np.ndarray]:
        """Eye position and the (right, up, forward) rows of the camera."""
        cp = math.cos(self._pitch)
        offset = np.array([cp * math.sin(self._yaw), math.sin(self._pitch), cp * math.cos(self._yaw)])
        forward = -offset
        right = np.cross(forward, _UP)
        right /= np.linalg.norm(right)
        return self._target + self._distance * offset, np.stack([right, np.cross(right, forward), forward])

    def _screen(self, camera: np.ndarray) -> np.ndarray:
        focal = min(self.width(), self.height()) / 2 / math.tan(_FOV / 2)
        z = camera[:, 2]
        return np.stack(
            [self.width() / 2 + focal * camera[:, 0] / z, self.height() / 2 - focal * camera[:, 1] / z],
            axis=1,
        )

    def _segments(self, a: np.ndarray, b: np.ndarray, eye: np.ndarray, basis: np.ndarray) -> np.ndarray:
        """Screen-space (N, 4) lines for world segments a->b, cut at the near plane."""
        ca, cb = (a - eye) @ basis.T, (b - eye) @ basis.T
        keep = (ca[:, 2] > _NEAR) | (cb[:, 2] > _NEAR)
        ca, cb = ca[keep], cb[keep]
        pull_a, pull_b = ca[:, 2] < _NEAR, cb[:, 2] < _NEAR
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (_NEAR - ca[:, 2]) / (cb[:, 2] - ca[:, 2])
            ca = np.where(pull_a[:, None], ca + t[:, None] * (cb - ca), ca)
            t = (_NEAR - cb[:, 2]) / (ca[:, 2] - cb[:, 2])
            cb = np.where(pull_b[:, None], cb + t[:, None] * (ca - cb), cb)
        return np.hstack([self._screen(ca), self._screen(cb)])

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), BACKGROUND)
        if self._animation is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(
                self.rect().adjusted(8, 8, -8, -8),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._empty_text,
            )
        else:
            self._draw_scene(painter, self._animation)
        if self.hasFocus():
            painter.setPen(QPen(FOCUS_COLOR, 3))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def _draw_scene(self, painter: QPainter, animation: SkeletonAnimation) -> None:
        eye, basis = self._basis()
        painter.setPen(QPen(GRID_COLOR, 1))
        for x0, y0, x1, y1 in self._segments(self._grid[:, 0], self._grid[:, 1], eye, basis):
            painter.drawLine(QLineF(x0, y0, x1, y1))
        joints = animation.positions[self._index].astype(float)
        has_parent = animation.parents >= 0
        painter.setPen(QPen(BONE_COLOR, 3))
        bones = self._segments(joints[has_parent], joints[animation.parents[has_parent]], eye, basis)
        for x0, y0, x1, y1 in bones:
            painter.drawLine(QLineF(x0, y0, x1, y1))
        camera = (joints - eye) @ basis.T
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(JOINT_COLOR)
        for x, y in self._screen(camera[camera[:, 2] > _NEAR]):
            painter.drawEllipse(QPointF(x, y), 3.5, 3.5)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_from = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_from is not None:
            delta = event.position() - self._drag_from
            self._drag_from = event.position()
            self._orbit(-delta.x() * 0.01, delta.y() * 0.01)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_from = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        self._zoom(0.9 ** (event.angleDelta().y() / 120))
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        orbit = {
            Qt.Key.Key_Left: (-_KEY_STEP, 0.0),
            Qt.Key.Key_Right: (_KEY_STEP, 0.0),
            Qt.Key.Key_Up: (0.0, _KEY_STEP),
            Qt.Key.Key_Down: (0.0, -_KEY_STEP),
        }
        if key in orbit:
            self._orbit(*orbit[key])
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._zoom(0.9)
        elif key == Qt.Key.Key_Minus:
            self._zoom(1 / 0.9)
        elif key == Qt.Key.Key_Home:
            self._yaw, self._pitch, self._distance = _HOME_YAW, _HOME_PITCH, self._home_distance
            self.update()
        else:
            super().keyPressEvent(event)

    def _orbit(self, d_yaw: float, d_pitch: float) -> None:
        self._yaw += d_yaw
        self._pitch = min(max(self._pitch + d_pitch, -_MAX_PITCH), _MAX_PITCH)
        self.update()

    def _zoom(self, factor: float) -> None:
        self._distance = min(max(self._distance * factor, self._home_distance / 10), self._home_distance * 10)
        self.update()

    def focusInEvent(self, event: QFocusEvent) -> None:
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        self.update()
