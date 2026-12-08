"""RTMW whole-body pose (SimCC head), 133 COCO-WholeBody keypoints: 0-16 body, 17-22 feet, 23-90 face, 91-111 left hand, 112-132 right hand."""

from __future__ import annotations

import cv2
import numpy as np

from gotha.keypoints.session import open_session
from gotha.models import ModelStore

MODEL_ID = "rtmw-l-wholebody-256x192"
_FILE = "end2end.onnx"
_BOX_PADDING = 1.25
_SIMCC_SPLIT_RATIO = 2.0
_MEAN_RGB = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD_RGB = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def box_to_center_scale(box: np.ndarray, input_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Centre and (width, height) of the region to crop: the box grown by 1.25, then widened or heightened to the model's aspect.

    `input_size` is the model input as (width, height)."""
    center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], dtype=np.float64)
    scale = np.array([box[2] - box[0], box[3] - box[1]], dtype=np.float64) * _BOX_PADDING
    aspect = input_size[0] / input_size[1]
    if scale[0] > scale[1] * aspect:
        scale[1] = scale[0] / aspect
    else:
        scale[0] = scale[1] * aspect
    return center, scale


def crop_matrix(center: np.ndarray, scale: np.ndarray, input_size: tuple[int, int]) -> np.ndarray:
    """2x3 affine matrix taking image pixels to model-input pixels (the crop region fills the input)."""
    factor = input_size[0] / scale[0]
    offset = np.array(input_size, dtype=np.float64) / 2 - center * factor
    return np.array([[factor, 0.0, offset[0]], [0.0, factor, offset[1]]])


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Peak position (K, 2) in model-input pixels and score (K,) from (K, W*2) and (K, H*2) SimCC vectors."""
    x_index, y_index = simcc_x.argmax(axis=-1), simcc_y.argmax(axis=-1)
    scores = np.minimum(simcc_x.max(axis=-1), simcc_y.max(axis=-1))
    return np.stack([x_index, y_index], axis=-1) / _SIMCC_SPLIT_RATIO, scores


class PoseEstimator:
    def __init__(self, store: ModelStore) -> None:
        self.model_id = MODEL_ID
        self.sha256 = store.sha256(MODEL_ID, _FILE)
        self._session = open_session(store.verified_path(MODEL_ID, _FILE))
        self.provider = self._session.get_providers()[0]
        (input_meta,) = self._session.get_inputs()
        self._input_name = input_meta.name
        self._input_size = (int(input_meta.shape[3]), int(input_meta.shape[2]))  # width, height

    def __call__(self, frame: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keypoints (133, 2) in frame pixels and scores (133,) for the person in `box`, from an RGB uint8 frame."""
        center, scale = box_to_center_scale(box, self._input_size)
        matrix = crop_matrix(center, scale, self._input_size)
        crop = cv2.warpAffine(frame, matrix, self._input_size, flags=cv2.INTER_LINEAR)
        tensor = ((crop.astype(np.float32) - _MEAN_RGB) / _STD_RGB).transpose(2, 0, 1)[None]
        simcc_x, simcc_y = self._session.run(["simcc_x", "simcc_y"], {self._input_name: tensor})
        points, scores = decode_simcc(simcc_x[0], simcc_y[0])
        keypoints = cv2.transform(points[None], cv2.invertAffineTransform(matrix))[0]
        return keypoints.astype(np.float32), scores.astype(np.float32)
