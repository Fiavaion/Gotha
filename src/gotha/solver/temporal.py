"""Temporal clean-up of per-frame MHR parameters: shape lock, gap filling, unwrapping, low-pass.

Pure NumPy and SciPy, so a take can be re-smoothed without PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

POSE = slice(3, 136)  # global rotation (XYZ Euler) and the body joint parameters, hands merged in
SCALES = slice(136, 204)
SHAPE_SCORE_THRESHOLD = 0.5
DEFAULT_CUTOFF_HZ = 6.0


@dataclass(frozen=True)
class Motion:
    shape_params: np.ndarray  # (45,) one body shape for the take
    model_params: np.ndarray  # (T, 204) locked scales, filled gaps, smoothed pose
    camera_translation: np.ndarray  # (T, 3) filled and smoothed


def lock_shape(shape_params: np.ndarray, scales: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median shape and scales over the frames detected with a score of at least 0.5.

    Rows of undetected frames are NaN. When no frame reaches 0.5, every detected frame is used."""
    detected = np.isfinite(shape_params).all(axis=1) & np.isfinite(scales).all(axis=1)
    confident = detected & (scores >= SHAPE_SCORE_THRESHOLD)
    chosen = confident if confident.any() else detected
    return np.median(shape_params[chosen], axis=0), np.median(scales[chosen], axis=0)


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


def smooth_take(
    model_params: np.ndarray, shape_params: np.ndarray, camera_translation: np.ndarray,
    scores: np.ndarray, frame_rate: float, cutoff_hz: float = DEFAULT_CUTOFF_HZ,
) -> Motion:
    """Clean up one take's raw per-frame parameters. Rows of undetected frames are NaN; at least one is not."""
    shape, scales = lock_shape(shape_params, model_params[:, SCALES], scores)
    params = model_params.copy()
    params[:, POSE] = unwrap_detected(params[:, POSE])
    params = fill_gaps(params)
    params[:, POSE] = low_pass(params[:, POSE], frame_rate, cutoff_hz)
    params[:, SCALES] = scales
    translation = low_pass(fill_gaps(camera_translation), frame_rate, cutoff_hz)
    return Motion(shape, params, translation)
