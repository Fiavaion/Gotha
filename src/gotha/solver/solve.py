"""The single-camera solve of a take: SAM 3D Body per frame, temporal clean-up, world placement."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from gotha.errors import GothaError
from gotha.files import write_atomic
from gotha.models import ModelStore
from gotha.solver.temporal import DEFAULT_CUTOFF_HZ, SHAPE_SCORE_THRESHOLD, smooth_take
from gotha.solver.world import Skeleton, place_in_world, rest_pose
from gotha.take import Take
from gotha.video import VideoReader

JOINT_COUNT = 127
PARAM_COUNT = 204
SHAPE_COUNT = 45
_GIB = 1024**3
# cuDNN and cuBLAS report a failed allocation as a plain RuntimeError, not torch.OutOfMemoryError.
_ALLOCATION_FAILED = re.compile(r"out of memory|ALLOC_FAILED|NOT_ENOUGH_WORKSPACE")


class Backend(Protocol):
    model_ids: tuple[str, ...]
    precision: str
    hands: bool

    def infer(self, frame_rgb: np.ndarray, box: np.ndarray): ...


def solve_take(
    take: Take, store: ModelStore, camera_id: str = "cam01",
    progress: Callable[[float], None] | None = None, vram_limit_gb: float | None = None,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ, backend: Backend | None = None, skeleton: Skeleton | None = None,
) -> None:
    """Write solve/body.npz and solve/body.json for the performer seen by one camera.

    SAM 3D Body and the MHR skeleton are built from `store` unless given. `vram_limit_gb` caps this process's
    share of the graphics card, so a smaller card can be emulated on a larger one."""
    import torch  # here, so that the clean-up and placement modules stay importable without PyTorch

    from gotha.solver.body_model import MhrSkeleton
    from gotha.solver.sam3d import Sam3dBody

    camera = next((c for c in take.cameras if c.id == camera_id), None)
    if camera is None:
        raise GothaError("camera_not_found", f"The take has no camera {camera_id}.")
    keypoints_path = take.keypoints2d_dir / f"{camera_id}.npz"
    if not keypoints_path.is_file():
        raise GothaError("keypoints_missing", f"{keypoints_path} does not exist. Find the keypoints of {camera_id} first.")
    with np.load(keypoints_path) as keypoints:
        boxes, box_scores = keypoints["boxes"], keypoints["box_scores"]
    detected = np.isfinite(boxes).all(axis=1)
    if not detected.any():
        raise GothaError("performer_not_found", f"No person was found in any frame of {camera_id}.")
    cuda = torch.cuda.is_available()
    if vram_limit_gb is not None and not cuda:
        raise GothaError("gpu_required", "A VRAM limit needs an NVIDIA graphics card with CUDA.")
    if vram_limit_gb is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, vram_limit_gb * _GIB / total))
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    count = len(boxes)
    shape_params = np.full((count, SHAPE_COUNT), np.nan, dtype=np.float32)
    model_params = np.full((count, PARAM_COUNT), np.nan, dtype=np.float32)
    camera_translation = np.full((count, 3), np.nan, dtype=np.float32)
    focal_lengths = []
    # Whole-device figures, other programs included: unlike max_memory_reserved, they also count the CUDA
    # context and the cuDNN and cuBLAS workspaces, which an 8 GB card has to hold as well.
    device_used_before = device_used_peak = None
    if cuda:
        free, total = torch.cuda.mem_get_info()
        device_used_before = device_used_peak = total - free
    try:
        backend = backend or Sam3dBody(store)
        inference_started = time.perf_counter()
        with VideoReader(take.folder / camera.proxy_file) as reader:
            for index in np.flatnonzero(detected):
                prediction = backend.infer(reader.read(int(index)), boxes[index])
                shape_params[index] = prediction.shape_params
                model_params[index] = prediction.model_params
                camera_translation[index] = prediction.camera_translation
                focal_lengths.append(prediction.focal_length)
                if cuda:
                    free, total = torch.cuda.mem_get_info()
                    device_used_peak = max(device_used_peak, total - free)
                if progress:
                    progress(len(focal_lengths) / detected.sum())
        inference_seconds = time.perf_counter() - inference_started
        model_ids, precision, hands = backend.model_ids, backend.precision, backend.hands
        backend = None  # free the estimator before the skeleton is loaded
        if cuda:
            torch.cuda.empty_cache()
        motion = smooth_take(model_params, shape_params, camera_translation, box_scores, float(take.frame_rate), cutoff_hz)
        skeleton = skeleton or MhrSkeleton(store, "cuda" if cuda else "cpu")
        rotations, positions, levelling = place_in_world(
            skeleton, motion.shape_params, motion.model_params, motion.camera_translation, float(take.frame_rate),
        )
        rest_rotations, rest_positions = rest_pose(skeleton, motion.shape_params, motion.model_params)
    except RuntimeError as error:
        if isinstance(error, torch.OutOfMemoryError) or _ALLOCATION_FAILED.search(str(error)):
            raise GothaError("gpu_out_of_memory", f"The graphics card ran out of memory during the solve: {error}") from error
        raise
    finally:
        if vram_limit_gb is not None:
            torch.cuda.set_per_process_memory_fraction(1.0)
    elapsed = time.perf_counter() - started
    take.solve_dir.mkdir(exist_ok=True)
    arrays = {
        "joint_rotations": rotations.astype(np.float32),
        "joint_positions": positions.astype(np.float32),
        "rest_joint_rotations": rest_rotations.astype(np.float32),
        "rest_joint_positions": rest_positions.astype(np.float32),
        "model_params": motion.model_params.astype(np.float32),
        "raw_model_params": model_params,
        "shape_params": motion.shape_params.astype(np.float32),
        "camera_translation": motion.camera_translation.astype(np.float32),
        "focal_length": np.float32(np.median(focal_lengths)),
    }
    models = sorted({*model_ids, MhrSkeleton.model_id})  # the skeleton is MHR, whoever built it
    record = {
        "camera": camera_id,
        "models": {
            model_id: {f.path: f.stored_hash for f in store.model(model_id).files} for model_id in models
        },
        "settings": {
            "cutoff_hz": cutoff_hz, "precision": precision, "hands": hands,
            "shape_score_threshold": SHAPE_SCORE_THRESHOLD,
        },
        "levelling": asdict(levelling),
        "metrics": {
            "frame_count": count,
            "frames_solved": int(detected.sum()),
            "elapsed_seconds": round(elapsed, 3),
            "seconds_per_frame": round(inference_seconds / detected.sum(), 4),
            "max_memory_allocated": torch.cuda.max_memory_allocated() if cuda else None,
            "max_memory_reserved": torch.cuda.max_memory_reserved() if cuda else None,
            "device_memory_used_before_solve": device_used_before,
            "device_memory_used_peak": device_used_peak,
            "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
            "gpu_total_memory": torch.cuda.get_device_properties(0).total_memory if cuda else None,
            "vram_limit_gb": vram_limit_gb,
            "torch": torch.__version__,
        },
    }

    def save_arrays(path: Path) -> None:
        with path.open("wb") as stream:
            np.savez(stream, **arrays)

    # The record goes last, so a solve cut short between the two files leaves arrays without a record, never
    # new arrays with an old record.
    (take.solve_dir / "body.json").unlink(missing_ok=True)
    write_atomic(take.solve_dir / "body.npz", save_arrays)
    write_atomic(take.solve_dir / "body.json", lambda path: path.write_text(json.dumps(record, indent=2), encoding="utf-8"))
