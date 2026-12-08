"""Run person detection and pose on every proxy frame of a take camera and store the result."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime

from gotha.errors import GothaError
from gotha.keypoints.detector import PersonDetector
from gotha.keypoints.pose import PoseEstimator
from gotha.models import ModelStore
from gotha.take import Take
from gotha.video import VideoReader

KEYPOINT_COUNT = 133


class Detector(Protocol):
    model_id: str
    sha256: str
    provider: str

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


class Pose(Protocol):
    model_id: str
    sha256: str
    provider: str

    def __call__(self, frame: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def _iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    overlap = (
        (np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])).clip(0)
        * (np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])).clip(0)
    )
    areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return overlap / ((box[2] - box[0]) * (box[3] - box[1]) + areas - overlap)


def choose_performer(boxes: np.ndarray, scores: np.ndarray, previous: np.ndarray | None) -> int | None:
    """Index of the performer among the detections, or None when there are none.

    The first time, the box with the largest score times area. Afterwards, the box that overlaps the
    previously chosen one most, falling back to the first rule when nothing overlaps."""
    if len(boxes) == 0:
        return None
    if previous is not None:
        overlaps = _iou(previous, boxes)
        if overlaps.max() > 0:
            return int(overlaps.argmax())
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return int((scores * areas).argmax())


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    temp = path.with_name(path.name + ".tmp")
    write(temp)
    os.replace(temp, path)


def detect_keypoints(
    take: Take, store: ModelStore, camera_id: str = "cam01",
    progress: Callable[[float], None] | None = None,
    detector: Detector | None = None, pose: Pose | None = None,
) -> None:
    """Write keypoints2d/<camera>.npz and .json for the one performer in the camera's proxy video.

    The wrappers are built from `store` unless given."""
    camera = next((c for c in take.cameras if c.id == camera_id), None)
    if camera is None:
        raise GothaError("camera_not_found", f"The take has no camera {camera_id}.")
    detector = detector or PersonDetector(store)
    pose = pose or PoseEstimator(store)
    started = time.perf_counter()
    count = camera.frame_count
    keypoints = np.full((count, KEYPOINT_COUNT, 2), np.nan, dtype=np.float32)
    scores = np.zeros((count, KEYPOINT_COUNT), dtype=np.float32)
    boxes = np.full((count, 4), np.nan, dtype=np.float32)
    box_scores = np.zeros(count, dtype=np.float32)
    previous = None
    with VideoReader(take.folder / camera.proxy_file) as reader:
        for index in range(count):
            frame = reader.read(index)
            found_boxes, found_scores = detector(frame)
            chosen = choose_performer(found_boxes, found_scores, previous)
            if chosen is not None:
                previous = boxes[index] = found_boxes[chosen]
                box_scores[index] = found_scores[chosen]
                keypoints[index], scores[index] = pose(frame, previous)
            if progress:
                progress((index + 1) / count)
    take.keypoints2d_dir.mkdir(exist_ok=True)
    base = take.keypoints2d_dir / camera_id
    arrays = {"keypoints": keypoints, "scores": scores, "boxes": boxes, "box_scores": box_scores}

    def save_arrays(path: Path) -> None:
        with path.open("wb") as stream:
            np.savez(stream, **arrays)

    def save_record(path: Path) -> None:
        record = {
            "camera": camera_id,
            "models": {
                role: {"id": model.model_id, "sha256": model.sha256, "provider": model.provider}
                for role, model in (("detector", detector), ("pose", pose))
            },
            "onnxruntime": onnxruntime.__version__,
            "frame_count": count,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    _write_atomic(base.with_suffix(".npz"), save_arrays)
    _write_atomic(base.with_suffix(".json"), save_record)
