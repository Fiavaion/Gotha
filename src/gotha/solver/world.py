"""Place the solved body in the app's world frame: MHR's own frame, centimetres, performer on the floor.

MHR's frame (right-handed, +Y up, +Z forward) is the app's world frame (docs/adr/0003). The estimator's
camera frame is that frame with y and z negated.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# (shape (B, 45), model parameters (B, 204)) -> skeleton state (B, 127, 8): translation in cm, xyzw quaternion, scale
Skeleton = Callable[[np.ndarray, np.ndarray], np.ndarray]

WORLD_JOINT = 0  # MHR's body_world: fixed at the origin, not part of the body
ROOT_JOINT = 1
CAMERA_TO_WORLD = np.array([1.0, -1.0, -1.0])
FLOOR_PERCENTILE = 5
BATCH = 256


def skeleton_states(skeleton: Skeleton, shape: np.ndarray, model_params: np.ndarray) -> np.ndarray:
    """Run `skeleton` on every frame in batches, with the same shape for all of them."""
    parts = [
        skeleton(np.tile(shape, (len(chunk), 1)), chunk)
        for chunk in np.array_split(model_params, max(1, -(-len(model_params) // BATCH)))
    ]
    return np.concatenate(parts)


def place_in_world(
    skeleton: Skeleton, shape: np.ndarray, model_params: np.ndarray, camera_translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Global joint rotations (T, 127, 4) xyzw and positions (T, 127, 3) in centimetres.

    Body joints move by the camera translation; the first frame's root is put at x = 0, z = 0; and the
    height is set so that the 5th percentile over frames of the lowest body joint equals the lowest body
    joint of MHR's zero pose. The world joint stays at the origin."""
    states = skeleton_states(skeleton, shape, model_params)
    rotations = states[..., 3:7]
    positions = states[..., :3] + (camera_translation * CAMERA_TO_WORLD * 100.0)[:, None, :]
    body = slice(WORLD_JOINT + 1, None)
    zero_pose = skeleton(np.zeros((1, len(shape))), np.zeros((1, model_params.shape[1])))[0]
    lowest = positions[:, body, 1].min(axis=1)
    offset = np.array([
        -positions[0, ROOT_JOINT, 0],
        zero_pose[body, 1].min() - np.percentile(lowest, FLOOR_PERCENTILE),
        -positions[0, ROOT_JOINT, 2],
    ])
    positions[:, body] += offset
    positions[:, WORLD_JOINT] = 0.0
    return rotations, positions
