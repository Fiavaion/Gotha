"""A take's solve, read for display: the skeleton animation and the recorded metrics."""

from __future__ import annotations

import json
import zipfile
from typing import NamedTuple

import numpy as np

from gotha import mhr
from gotha.errors import GothaError
from gotha.skeleton import SkeletonAnimation
from gotha.take import Take

BODY_ARRAYS = "body.npz"
BODY_RECORD = "body.json"
_GIB = 1024**3


class SolveFacts(NamedTuple):
    frames: int
    seconds: float
    memory_gb: float | None  # None when the solve ran without a graphics card


def has_solve(take: Take) -> bool:
    """Both files: the solver writes the record last, so arrays without it are from a solve that was cut short."""
    return (take.solve_dir / BODY_ARRAYS).is_file() and (take.solve_dir / BODY_RECORD).is_file()


def load_animation(take: Take) -> SkeletonAnimation:
    """The solved joints as an animation, without joint 0 (`body_world`, fixed at the origin).

    The children of joint 0 become roots, so no bone is drawn to the origin."""
    path = take.solve_dir / BODY_ARRAYS
    body = mhr.skeleton()
    try:
        with np.load(path) as data:
            positions = data["joint_positions"]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise GothaError("solve_invalid", f"{path} cannot be read: {error!r}") from error
    if positions.ndim != 3 or positions.shape[1:] != (len(body.names), 3) or not len(positions):
        raise GothaError("solve_invalid", f"{path} holds joint positions {positions.shape}, not (T, {len(body.names)}, 3).")
    if not np.isfinite(positions).all():
        raise GothaError("solve_invalid", f"{path} holds non-finite joint positions.")
    return SkeletonAnimation(body.names[1:], body.parents[1:] - 1, positions[:, 1:], float(take.frame_rate))


def load_facts(take: Take) -> SolveFacts:
    """The frames solved, the time taken and the peak graphics memory used on the whole card (other programs included, as the solver recorded it)."""
    path = take.solve_dir / BODY_RECORD
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        peak = metrics["device_memory_used_peak"]
        return SolveFacts(
            int(metrics["frames_solved"]), float(metrics["elapsed_seconds"]), None if peak is None else peak / _GIB
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise GothaError("solve_invalid", f"{path} cannot be read: {error!r}") from error
