"""Frame-accurate reading of a take's proxy video (constant rate, upright, 8-bit)."""

from __future__ import annotations

from pathlib import Path
from types import TracebackType

import cv2
import numpy as np


class VideoReader:
    def __init__(self, path: str | Path) -> None:
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            self._capture.release()
            raise OSError(f"Cannot open video file: {path}")
        self.frame_count = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))
        self.width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._next = 0

    def read(self, index: int) -> np.ndarray:
        """Return frame `index` as an RGB uint8 array of shape (H, W, 3)."""
        if not 0 <= index < self.frame_count:
            raise ValueError(f"Frame {index} is outside 0..{self.frame_count - 1}")
        if index != self._next:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, bgr = self._capture.read()
        if not ok:
            self._next = -1
            raise OSError(f"Cannot decode frame {index}")
        self._next = index + 1
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
