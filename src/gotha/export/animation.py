"""Export a solved take as an FBX animation for a MetaHuman in Unreal Engine (ADR-0004)."""

from __future__ import annotations

import zipfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from gotha import mhr
from gotha.errors import GothaError
from gotha.export.fbx import fbx_text, write_fbx
from gotha.retarget import METAHUMAN, TargetSkeleton, retarget
from gotha.take import Take

BODY_FILE = "body.npz"
RECORD_FILE = "body.json"  # the solver writes it last, so a solve without it was cut short


def unreal_frame_rate(rate: Fraction) -> Fraction:
    """The nearest whole rate: Unreal 5.8 keeps an FBX file's frame rate as a whole number, so any other
    rate (NTSC, or the average rate of a variable-rate phone clip) is resampled."""
    return Fraction(max(1, round(rate)))


def resample_times(frames: int, rate: Fraction, new_rate: Fraction) -> np.ndarray:
    """Source frame positions of the new frames. The clip keeps its length, frames / rate."""
    count = max(1, round(frames * new_rate / rate))
    return np.minimum(np.arange(count) * float(rate / new_rate), frames - 1)


def resample(rotations: np.ndarray, translation: np.ndarray, rate: Fraction, new_rate: Fraction) -> tuple[np.ndarray, np.ndarray]:
    """Rotations (T, B, 4) by slerp and a translation (T, 3) linearly, from `rate` to `new_rate`."""
    frames = len(rotations)
    times = resample_times(frames, rate, new_rate)
    if frames == 1:
        return rotations[[0] * len(times)], translation[[0] * len(times)]
    keys = np.arange(frames)
    new_rotations = np.stack(
        [Slerp(keys, Rotation.from_quat(rotations[:, bone]))(times).as_quat() for bone in range(rotations.shape[1])], axis=1)
    new_translation = np.stack([np.interp(times, keys, translation[:, axis]) for axis in range(3)], axis=1)
    return new_rotations, new_translation


def load_body(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The solve's global joint rotations (T, J, 4) and positions (T, J, 3), and the performer's rest
    joint rotations (J, 4) and positions (J, 3)."""
    if not path.is_file():
        raise GothaError("solve_missing", f"The take has not been solved: {path} does not exist.")
    joints = len(mhr.skeleton().names)
    try:
        with np.load(path) as data:
            rotations = data["joint_rotations"].astype(np.float64)
            positions = data["joint_positions"].astype(np.float64)
            rest_rotations = data["rest_joint_rotations"].astype(np.float64)
            rest_positions = data["rest_joint_positions"].astype(np.float64)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise GothaError("solve_invalid", f"{path} cannot be read: {error!r}") from error
    if rotations.shape[1:] != (joints, 4) or positions.shape != rotations.shape[:2] + (3,) or not len(rotations):
        raise GothaError("solve_invalid", f"{path} holds rotations {rotations.shape} and positions {positions.shape}, not (T, {joints}, 4) and (T, {joints}, 3).")
    if rest_rotations.shape != (joints, 4) or rest_positions.shape != (joints, 3):
        raise GothaError(
            "solve_invalid",
            f"{path} holds rest rotations {rest_rotations.shape} and positions {rest_positions.shape}, not ({joints}, 4) and ({joints}, 3).",
        )
    norms = np.linalg.norm(np.concatenate([rotations.reshape(-1, 4), rest_rotations]), axis=-1)
    if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(rest_positions)) and np.all(np.abs(norms - 1) < 1e-3)):
        raise GothaError("solve_invalid", f"{path} holds non-finite positions or non-unit quaternions.")
    return rotations, positions, rest_rotations, rest_positions


def export_take(take: Take, skeleton: TargetSkeleton, progress: Callable[[float], None] | None = None) -> Path:
    """Retarget the take's solve to `skeleton` and write `export/<take name>.fbx`."""
    if take.frame_rate is None:
        raise GothaError("solve_missing", f"The take in {take.folder} has no video, so it has no solve.")
    if not take.name or Path(take.name).name != take.name:
        raise GothaError("take_invalid", f"The take name {take.name!r} cannot be used as a file name.")
    if not (take.solve_dir / RECORD_FILE).is_file():
        raise GothaError("solve_missing", f"The take has not been solved: {take.solve_dir / RECORD_FILE} does not exist.")
    rotations, positions, rest_rotations, rest_positions = load_body(take.solve_dir / BODY_FILE)
    if progress:
        progress(0.1)
    motion = retarget(skeleton, METAHUMAN, mhr.skeleton(), rest_rotations, rest_positions, rotations, positions)
    if progress:
        progress(0.6)
    rate = unreal_frame_rate(take.frame_rate)
    local_rotations, pelvis_translation = motion.rotations, motion.pelvis_translation
    if rate != take.frame_rate:
        local_rotations, pelvis_translation = resample(local_rotations, pelvis_translation, take.frame_rate, rate)
    pelvis = skeleton.index(METAHUMAN.pelvis)
    root = skeleton.index(METAHUMAN.root)
    translations = np.repeat(skeleton.translations[None], len(local_rotations), axis=0)
    translations[:, pelvis] = pelvis_translation
    keyed_rotations = {root} | {skeleton.index(rule.bone) for rule in METAHUMAN.rules}
    text = fbx_text(skeleton.names, skeleton.parents, translations, local_rotations, rate, keyed_rotations, {root, pelvis})
    if progress:
        progress(0.9)
    take.export_dir.mkdir(parents=True, exist_ok=True)
    path = take.export_dir / f"{take.name}.fbx"
    write_fbx(path, text)
    if progress:
        progress(1.0)
    return path
