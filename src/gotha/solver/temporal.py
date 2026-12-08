"""Temporal clean-up of per-frame MHR parameters: proportions lock, gap filling, low-pass.

The 3-DoF rotations are cleaned as rotations (quaternions), because their Euler angles jump to the other
branch near gimbal lock and blending two branches gives a wrong rotation. The 1-DoF angles are unwrapped.
Pure NumPy and SciPy, so a take can be re-smoothed without PyTorch.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from gotha.solver.parameters import EULER, PROPORTIONS, SINGLES, TRIPLES

SHAPE_SCORE_THRESHOLD = 0.5
DEFAULT_CUTOFF_HZ = 6.0


@dataclass(frozen=True)
class Motion:
    shape_params: np.ndarray  # (45,) one body shape for the take
    model_params: np.ndarray  # (T, 204) locked proportions, filled gaps, smoothed pose
    camera_translation: np.ndarray  # (T, 3) filled and smoothed


def lock_shape(shape_params: np.ndarray, proportions: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median shape and proportions over the frames detected with a score of at least 0.5.

    Rows of undetected frames are NaN. When no frame reaches 0.5, every detected frame is used."""
    detected = np.isfinite(shape_params).all(axis=1) & np.isfinite(proportions).all(axis=1)
    confident = detected & (scores >= SHAPE_SCORE_THRESHOLD)
    chosen = confident if confident.any() else detected
    return np.median(shape_params[chosen], axis=0), np.median(proportions[chosen], axis=0)


def fill_gaps(values: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN rows of (T, N) from the nearest detected rows; the ends hold their value."""
    present = np.isfinite(values).all(axis=1)
    frames = np.arange(len(values))
    return np.stack([np.interp(frames, frames[present], column[present]) for column in values.T], axis=1)


def unwrap_detected(angles: np.ndarray) -> np.ndarray:
    """Unwrap (T, N) angles along time over the detected rows, leaving NaN rows in place."""
    present = np.isfinite(angles).all(axis=1)
    result = angles.copy()
    result[present] = np.unwrap(angles[present], axis=0)
    return result


def low_pass(values: np.ndarray, frame_rate: float, cutoff_hz: float = DEFAULT_CUTOFF_HZ) -> np.ndarray:
    """Zero-phase second-order Butterworth low-pass along axis 0.

    Returned unchanged when the take is shorter than the filter's padding, or when the cut-off is at or
    above the Nyquist frequency (nothing to remove)."""
    nyquist = frame_rate / 2
    if cutoff_hz >= nyquist:
        return values
    sos = butter(2, cutoff_hz / nyquist, output="sos")
    padding = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))  # sosfiltfilt's default
    if len(values) <= padding:
        return values
    return sosfiltfilt(sos, values, axis=0)


def continuous_euler(eulers: np.ndarray) -> np.ndarray:
    """(T, G, 3) EULER triples for the same rotations, with angles that change least from frame to frame.

    Each frame takes whichever of its two equal triples, (x, y, z) or (x + pi, pi - y, z + pi), each angle
    moved by whole turns, is nearer the previous frame's. MHR's procedural twist joints follow the angle
    values, not only the rotation, so a jump of a whole turn or a branch would flick them."""
    result = eulers.copy()
    other = eulers * [1.0, -1.0, 1.0] + np.pi
    for k in range(1, len(result)):
        options = np.stack([eulers[k], other[k]])  # (2, G, 3)
        options += 2 * np.pi * np.round((result[k - 1] - options) / (2 * np.pi))
        nearer = np.abs(options - result[k - 1]).sum(axis=-1).argmin(axis=0)  # (G,)
        result[k] = options[nearer, np.arange(len(nearer))]
    return result


def smooth_rotations(
    eulers: np.ndarray, frame_rate: float, cutoff_hz: float = DEFAULT_CUTOFF_HZ,
) -> np.ndarray:
    """Clean (T, G, 3) EULER triples as rotations; rows of undetected frames are NaN, at least one is not.

    The rotations become quaternions in one hemisphere from frame to frame, so that gap filling goes the
    short way round and the low-pass blends neighbouring rotations, then return as continuous angles."""
    frames, groups, _ = eulers.shape
    present = np.isfinite(eulers).all(axis=(1, 2))
    quaternions = Rotation.from_euler(EULER, eulers[present].reshape(-1, 3)).as_quat().reshape(-1, groups, 4)
    for k in range(1, len(quaternions)):
        quaternions[k] *= np.where(np.sum(quaternions[k] * quaternions[k - 1], axis=-1) < 0, -1.0, 1.0)[:, None]
    flat = np.full((frames, groups * 4), np.nan)
    flat[present] = quaternions.reshape(-1, groups * 4)
    flat = low_pass(fill_gaps(flat), frame_rate, cutoff_hz)
    rotations = Rotation.from_quat(flat.reshape(-1, 4))  # normalised again here
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # gimbal lock: the angles returned still give the rotation
        return continuous_euler(rotations.as_euler(EULER).reshape(frames, groups, 3))


def smooth_take(
    model_params: np.ndarray, shape_params: np.ndarray, camera_translation: np.ndarray,
    scores: np.ndarray, frame_rate: float, cutoff_hz: float = DEFAULT_CUTOFF_HZ,
) -> Motion:
    """Clean up one take's raw per-frame parameters. Rows of undetected frames are NaN; at least one is not."""
    shape, proportions = lock_shape(shape_params, model_params[:, PROPORTIONS], scores)
    params = model_params.copy()
    params[:, SINGLES] = unwrap_detected(params[:, SINGLES])
    rotations = smooth_rotations(params[:, TRIPLES], frame_rate, cutoff_hz)
    params = fill_gaps(params)
    params[:, SINGLES] = low_pass(params[:, SINGLES], frame_rate, cutoff_hz)
    params[:, TRIPLES] = rotations
    params[:, PROPORTIONS] = proportions
    translation = low_pass(fill_gaps(camera_translation), frame_rate, cutoff_hz)
    return Motion(shape, params, translation)
