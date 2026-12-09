"""Place the solved body in the app's world frame: MHR's own frame, centimetres, performer on the floor.

MHR's frame (right-handed, +Y up, +Z forward) is the app's world frame (docs/adr/0003). The estimator's
camera frame is that frame with y and z negated. With one camera the camera's up is not the world's up, so
the world is levelled from the floor the feet stand on, in each horizontal direction whose slope the planted feet
pin down.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from gotha.mhr import skeleton as mhr_skeleton
from gotha.solver.parameters import PROPORTIONS

# (shape (B, 45), model parameters (B, 204)) -> skeleton state (B, 127, 8): translation in cm, xyzw quaternion, scale
Skeleton = Callable[[np.ndarray, np.ndarray], np.ndarray]

WORLD_JOINT = 0  # MHR's body_world: fixed at the origin, not part of the body
ROOT_JOINT = 1
CAMERA_TO_WORLD = np.array([1.0, -1.0, -1.0])
FLOOR_PERCENTILE = 5
SOLE_HEIGHT = 2.0821  # cm: how far MHR's lowest body joint (the ball of the foot) is above the sole, at neutral scales
BATCH = 256
UP = np.array([0.0, 1.0, 0.0])
CONTACT_JOINTS = ("l_ball", "r_ball")
CONTACT_WINDOW = 0.2  # s: shorter than the 0.4 s or so a walking step keeps the ball planted, so it is still across the window
CONTACT_SPEED = 25.0  # cm/s: a swinging foot moves at over 1 m/s; this leaves room for the smoothed estimate's jitter
FLOOR_TOLERANCE = 2.0  # cm: a planted ball's distance from the floor stays within this; a lifted foot is well above it
FLOOR_ROUNDS = 256  # random three-point floors tried; with most contacts on the floor, one of them is all but sure to be
FLOOR_SEED = 0  # fixed, so a take always levels the same way
MIN_CONTACTS = 30  # one planted foot for a second at 30 fps; fewer, and one bad stretch can carry the fit
# planted stretches on the floor: a stretch's frames share its errors, so the slope error is measured between
# stretches, and leaving one out at a time needs more of them than the three parameters of the floor
MIN_STRETCHES = 4
MAX_SLOPE_ERROR = 1.5  # degrees: a direction's slope is corrected only when known to within this; a guess would add tilt


@dataclass(frozen=True)
class Levelling:
    """What `place_in_world` did to level the world, for the solve record."""

    applied: bool  # either direction corrected
    tilt_degrees: float  # the tilt corrected, 0 when not applied
    contacts: int  # ball positions found planted, on the floor or not
    stretches: int  # runs of frames with one ball planted, among the contacts on the floor; 0 when too few contacts
    directions: list[list[float]] | None  # along, across: the contacts' longest horizontal direction and its normal (x, z)
    slope_degrees: list[float] | None  # the floor's rise along each direction
    error_degrees: list[float] | None  # each slope's standard error, from leaving out one stretch at a time
    corrected: list[bool]  # which of the two directions were levelled
    # why a direction was not levelled: "too_few_contacts" (on one plane), "too_few_stretches", or
    # "floor_too_uncertain" (its slope error is MAX_SLOPE_ERROR or more); None when both were
    reason: str | None


def skeleton_states(skeleton: Skeleton, shape: np.ndarray, model_params: np.ndarray) -> np.ndarray:
    """Run `skeleton` on every frame in batches, with the same shape for all of them."""
    parts = [
        skeleton(np.tile(shape, (len(chunk), 1)), chunk)
        for chunk in np.array_split(model_params, max(1, -(-len(model_params) // BATCH)))
    ]
    return np.concatenate(parts)


def _stand(positions: np.ndarray, height: float) -> np.ndarray:
    """Raise or lower the body joints by one amount so `height` becomes SOLE_HEIGHT; the world joint stays at the origin."""
    positions = positions.copy()
    positions[..., WORLD_JOINT + 1:, 1] += SOLE_HEIGHT - height
    positions[..., WORLD_JOINT, :] = 0.0
    return positions


def _contacts(positions: np.ndarray, frame_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """The ball-of-foot positions (N, 3) of frames where that ball is planted: it moves slower than
    CONTACT_SPEED across a CONTACT_WINDOW centred on the frame; and each one's stretch (N,), a number shared by
    a run of consecutive frames in which that ball stays planted."""
    balls = positions[:, [mhr_skeleton().index(name) for name in CONTACT_JOINTS]]
    half = max(1, round(CONTACT_WINDOW * frame_rate / 2))
    count = len(balls)
    if count <= 2 * half:  # a take shorter than the window has no speed to measure
        return np.empty((0, 3)), np.empty(0, dtype=int)
    speed = np.linalg.norm(balls[2 * half:] - balls[:count - 2 * half], axis=-1) * frame_rate / (2 * half)
    planted = speed < CONTACT_SPEED
    starts = planted & ~np.vstack([np.zeros((1, len(CONTACT_JOINTS)), dtype=bool), planted[:-1]])
    stretches = np.cumsum(starts.T).reshape(planted.T.shape).T  # numbered one ball after the other
    return balls[half:count - half][planted], stretches[planted]


def _plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares plane through `points`: its centre and its principal axes, the normal last."""
    centre = points.mean(axis=0)
    return centre, np.linalg.svd(points - centre, full_matrices=False)[2]


def _floor(contacts: np.ndarray) -> np.ndarray:
    """Which contacts are on the floor (N,): the most that lie within FLOOR_TOLERANCE of a plane through three of them
    (RANSAC), then those within it of the least-squares plane through that set, so a jump, a foot held off
    the floor or a stretch of bad estimates does not tilt the fit."""
    triples = contacts[np.random.default_rng(FLOOR_SEED).integers(len(contacts), size=(FLOOR_ROUNDS, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    with np.errstate(invalid="ignore", divide="ignore"):  # a repeated or collinear triple has no plane and no inliers
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        distances = np.abs(contacts @ normals.T - np.sum(triples[:, 0] * normals, axis=1))  # (N, rounds)
    best = distances[:, np.argmax((distances < FLOOR_TOLERANCE).sum(axis=0))] < FLOOR_TOLERANCE
    if best.sum() < MIN_CONTACTS:
        return best
    centre, axes = _plane(contacts[best])
    return np.abs((contacts - centre) @ axes[2]) < FLOOR_TOLERANCE


def _slopes(heights: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """The least-squares slopes (2,) of `heights` (N,) over horizontal `coordinates` (N, 2)."""
    design = np.column_stack([coordinates, np.ones(len(coordinates))])
    return np.linalg.lstsq(design, heights, rcond=None)[0][:2]


def _level(positions: np.ndarray, frame_rate: float) -> tuple[Rotation | None, Levelling]:
    """The smallest rotation that levels the floor under the feet in each horizontal direction whose slope the
    planted stretches pin down to within MAX_SLOPE_ERROR, its axis horizontal so it adds no turn about the
    vertical; None when no direction is pinned down.

    The floor's height is fitted over the contacts' horizontal principal directions, the long one first; each
    slope's error is the leave-one-stretch-out jackknife's, since a stretch's frames share their errors."""
    contacts, stretches = _contacts(positions, frame_rate)
    on_floor = _floor(contacts) if len(contacts) >= MIN_CONTACTS else np.ones(len(contacts), dtype=bool)
    floor, stretches = contacts[on_floor], stretches[on_floor]
    if len(floor) < MIN_CONTACTS:
        return None, Levelling(False, 0.0, len(contacts), 0, None, None, None, [False, False], "too_few_contacts")
    groups = np.unique(stretches)
    if len(groups) < MIN_STRETCHES:
        return None, Levelling(False, 0.0, len(contacts), len(groups), None, None, None, [False, False], "too_few_stretches")
    horizontal = floor[:, [0, 2]] - floor[:, [0, 2]].mean(axis=0)
    axes = np.linalg.svd(horizontal, full_matrices=False)[2]  # (along, across) rows, in world (x, z)
    coordinates = horizontal @ axes.T
    slopes = _slopes(floor[:, 1], coordinates)
    left_out = np.array([_slopes(floor[stretches != g, 1], coordinates[stretches != g]) for g in groups])
    count = len(groups)
    errors = np.sqrt((count - 1) / count * ((left_out - left_out.mean(axis=0)) ** 2).sum(axis=0))
    slope_degrees = np.degrees(np.arctan(slopes))
    error_degrees = np.degrees(np.arctan(errors))
    corrected = error_degrees < MAX_SLOPE_ERROR
    kept = np.where(corrected, slopes, 0.0)
    downhill = -kept @ axes  # world (x, z)
    normal = np.array([downhill[0], 1.0, downhill[1]])
    normal /= np.linalg.norm(normal)
    tilt = float(np.degrees(np.arccos(min(1.0, normal @ UP))))  # 0 when no direction is corrected
    levelling = Levelling(
        bool(corrected.any()), tilt, len(contacts), count, axes.tolist(), slope_degrees.tolist(), error_degrees.tolist(),
        corrected.tolist(), None if corrected.all() else "floor_too_uncertain")
    return (Rotation.align_vectors([UP], [normal])[0] if corrected.any() else None), levelling


def place_in_world(
    skeleton: Skeleton, shape: np.ndarray, model_params: np.ndarray, camera_translation: np.ndarray,
    frame_rate: float,
) -> tuple[np.ndarray, np.ndarray, Levelling]:
    """Global joint rotations (T, 127, 4) xyzw and positions (T, 127, 3) in centimetres, the floor at y = 0,
    and how the world was levelled.

    Body joints move by the camera translation; the world is levelled from the foot contacts when they
    allow it (the levelling rotation turns every body joint's position and global rotation); the first
    frame's root is put at x = 0, z = 0; and the height is set so that the 5th percentile over frames of the
    lowest body joint is SOLE_HEIGHT."""
    states = skeleton_states(skeleton, shape, model_params)
    positions = states[..., :3] + (camera_translation * CAMERA_TO_WORLD * 100.0)[:, None, :]
    rotations = states[..., 3:7]
    body = slice(WORLD_JOINT + 1, None)
    turn, levelling = _level(positions, frame_rate)
    if turn is not None:
        positions = positions @ turn.as_matrix().T
        rotations[:, body] = (turn * Rotation.from_quat(rotations[:, body].reshape(-1, 4))).as_quat().reshape(
            rotations[:, body].shape)
    positions[:, body, [0, 2]] -= positions[0, ROOT_JOINT, [0, 2]]
    floor = np.percentile(positions[:, body, 1].min(axis=1), FLOOR_PERCENTILE)
    return rotations, _stand(positions, floor), levelling


def rest_pose(skeleton: Skeleton, shape: np.ndarray, model_params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The performer's rest skeleton, standing on the floor of the world `place_in_world` uses: global joint
    rotations (127, 4) xyzw and positions (127, 3) in centimetres. It is the model with the take's shape and
    locked proportions (bone lengths and scales) and every other parameter zero, raised or lowered so its
    lowest body joint is SOLE_HEIGHT."""
    params = np.zeros_like(model_params[:1])
    params[:, PROPORTIONS] = model_params[:1, PROPORTIONS]  # locked, so every frame's are the take's
    state = skeleton(shape[None], params)[0]
    return state[:, 3:7], _stand(state[:, :3], state[WORLD_JOINT + 1:, 1].min())
