"""The video frame with the 2D keypoint overlay."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from gotha.video import VideoReader

KEYPOINT_COUNT = 133
MIN_SCORE = 0.3

LEFT_COLOR = QColor(0, 220, 255)
RIGHT_COLOR = QColor(255, 150, 0)
CENTER_COLOR = QColor(255, 255, 255)
OUTLINE_COLOR = QColor(0, 0, 0)

_CENTER, _LEFT, _RIGHT = 0, 1, 2

# COCO limb pairs over the 17 body points.
_LIMBS = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6),
)  # fmt: skip


def _side(index: int) -> int:
    if index == 0:
        return _CENTER
    if index < 17:
        return _LEFT if index % 2 else _RIGHT
    if index < 23:
        return _LEFT if index < 20 else _RIGHT
    return _LEFT if index < 112 else _RIGHT


def _limb_side(a: int, b: int) -> int:
    sides = {_side(a), _side(b)} - {_CENTER}
    return sides.pop() if len(sides) == 1 else _CENTER


# (keypoint index, marker radius): body, feet, then both hands. The face (23-90) is not drawn.
_MARKERS = (
    [(i, 4.0) for i in range(17)]
    + [(i, 3.0) for i in range(17, 23)]
    + [(i, 2.5) for i in range(91, 133)]
)


class VideoView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._reader: VideoReader | None = None
        self._keypoints: np.ndarray | None = None
        self._scores: np.ndarray | None = None
        self._index = 0
        self._frame: np.ndarray | None = None
        self.setMinimumSize(160, 90)
        self.retranslate()

    def retranslate(self) -> None:
        self._empty_text = self.tr("No video loaded. Use File > Import video or Open take.")
        self.setAccessibleName(self.tr("Video"))
        self._update_description()
        self.update()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_source(
        self,
        reader: VideoReader | None,
        keypoints: np.ndarray | None = None,
        scores: np.ndarray | None = None,
    ) -> None:
        if (keypoints is None) != (scores is None):
            raise ValueError("keypoints and scores must be given together")
        if keypoints is not None:
            if keypoints.ndim != 3 or keypoints.shape[1:] != (KEYPOINT_COUNT, 2):
                raise ValueError(
                    f"keypoints must have shape (T, {KEYPOINT_COUNT}, 2), got {keypoints.shape}"
                )
            if scores.shape != keypoints.shape[:2]:
                raise ValueError(f"scores must have shape {keypoints.shape[:2]}, got {scores.shape}")
        self._reader, self._keypoints, self._scores = reader, keypoints, scores
        self.set_frame(0)

    def set_frame(self, index: int) -> None:
        self._index = index
        self._frame = None if self._reader is None else self._reader.read(index)
        self._update_description()
        self.update()

    def _update_description(self) -> None:
        if self._reader is None:
            self.setAccessibleDescription(self._empty_text)
            return
        text = self.tr("Video frame {0} of {1}")
        if self._keypoints is not None:
            text = self.tr("Video frame {0} of {1} with 2D keypoints drawn over the body")
        self.setAccessibleDescription(text.format(self._index + 1, self._reader.frame_count))

    def image_rect(self) -> QRectF:
        """The area of the widget the frame occupies, aspect ratio kept."""
        if self._frame is None:
            return QRectF()
        height, width = self._frame.shape[:2]
        scale = min(self.width() / width, self.height() / height)
        w, h = width * scale, height * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _visible_points(self) -> dict[int, QPointF] | None:
        if self._frame is None or self._keypoints is None or self._index >= len(self._keypoints):
            return None
        rect = self.image_rect()
        scale = rect.width() / self._frame.shape[1]
        xy = self._keypoints[self._index]
        shown = (self._scores[self._index] >= MIN_SCORE) & np.isfinite(xy).all(axis=1)
        return {
            int(i): QPointF(rect.x() + xy[i, 0] * scale, rect.y() + xy[i, 1] * scale)
            for i in np.flatnonzero(shown)
        }

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if self._frame is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(
                self.rect().adjusted(8, 8, -8, -8),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._empty_text,
            )
            return
        height, width = self._frame.shape[:2]
        image = QImage(self._frame.data, width, height, 3 * width, QImage.Format.Format_RGB888)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.image_rect(), image)
        points = self._visible_points()
        if points:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._draw_overlay(painter, points)

    def _draw_overlay(self, painter: QPainter, points: dict[int, QPointF]) -> None:
        limbs = [
            (points[a], points[b], _limb_side(a, b)) for a, b in _LIMBS if a in points and b in points
        ]
        markers = [(points[i], _side(i), r) for i, r in _MARKERS if i in points]
        for outline in (True, False):
            for a, b, side in limbs:
                pen = QPen(OUTLINE_COLOR if outline else _color(side), 6 if outline else 3)
                if side == _RIGHT and not outline:
                    pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(a, b)
            for p, side, r in markers:
                _draw_marker(painter, p, side, r, outline)


def _color(side: int) -> QColor:
    return (CENTER_COLOR, LEFT_COLOR, RIGHT_COLOR)[side]


def _draw_marker(painter: QPainter, p: QPointF, side: int, r: float, outline: bool) -> None:
    """Left: circle. Right: square. Centre: diamond."""
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(OUTLINE_COLOR if outline else _color(side))
    r = r + 2 if outline else r
    if side == _LEFT:
        painter.drawEllipse(p, r, r)
    elif side == _RIGHT:
        painter.drawRect(QRectF(p.x() - r, p.y() - r, 2 * r, 2 * r))
    else:
        d = r * 1.3
        painter.drawPolygon(
            QPolygonF([p + QPointF(0, -d), p + QPointF(d, 0), p + QPointF(0, d), p + QPointF(-d, 0)])
        )
