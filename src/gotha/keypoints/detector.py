"""RTMDet person detector (OpenMMLab SDK export with baked-in NMS: outputs `dets` and `labels`)."""

from __future__ import annotations

import cv2
import numpy as np

from gotha.errors import GothaError
from gotha.keypoints.session import open_session
from gotha.models import ModelStore

MODEL_ID = "rtmdet-m-person"
_FILE = "end2end.onnx"
_PAD_VALUE = 114
_MEAN_BGR = np.array([103.53, 116.28, 123.675], dtype=np.float32)  # the SDK pipeline normalises BGR, not RGB
_STD_BGR = np.array([57.375, 57.12, 58.395], dtype=np.float32)
_SCORE_THRESHOLD = 0.3


def letterbox_ratio(frame_size: tuple[int, int], input_size: tuple[int, int]) -> float:
    """Resize ratio that fits a (height, width) frame inside the (height, width) model input, keeping its shape."""
    return min(input_size[0] / frame_size[0], input_size[1] / frame_size[1])


class PersonDetector:
    def __init__(self, store: ModelStore) -> None:
        self.model_id = MODEL_ID
        self.sha256 = store.sha256(MODEL_ID, _FILE)
        self._session = open_session(store.verified_path(MODEL_ID, _FILE))
        self.provider = self._session.get_providers()[0]
        (input_meta,) = self._session.get_inputs()
        self._input_name = input_meta.name
        self._input_size = (int(input_meta.shape[2]), int(input_meta.shape[3]))
        if self._session.get_outputs()[0].shape[-1] != 5:
            raise GothaError("model_unsupported", f"{MODEL_ID} must output boxes with a score (x1, y1, x2, y2, score).")

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Person boxes (N, 4) as x1, y1, x2, y2 in frame pixels, and their scores (N,), from an RGB uint8 frame."""
        height, width = frame.shape[:2]
        ratio = letterbox_ratio((height, width), self._input_size)
        resized = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            (int(width * ratio + 0.5), int(height * ratio + 0.5)),
            interpolation=cv2.INTER_LINEAR,
        )
        canvas = np.full((*self._input_size, 3), _PAD_VALUE, dtype=np.uint8)  # padded at the bottom and right
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        tensor = ((canvas.astype(np.float32) - _MEAN_BGR) / _STD_BGR).transpose(2, 0, 1)[None]
        dets = self._session.run(["dets"], {self._input_name: tensor})[0][0]
        dets = dets[dets[:, 4] > _SCORE_THRESHOLD]
        boxes = dets[:, :4] / ratio
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
        return boxes.astype(np.float32), dets[:, 4].astype(np.float32)
