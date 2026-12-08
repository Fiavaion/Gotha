"""Place the solved body in the app's world frame: MHR's own frame, centimetres, performer on the floor.

MHR's frame (right-handed, +Y up, +Z forward) is the app's world frame (docs/adr/0003). The estimator's
camera frame is that frame with y and z negated.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gotha.solver.parameters import PROPORTIONS

# (shape (B, 45), model parameters (B, 204)) -> skeleton state (B, 127, 8): translation in cm, xyzw quaternion, scale
Skeleton = Callable[[np.ndarray, np.ndarray], np.ndarray]

WORLD_JOINT = 0  # MHR's body_world: fixed at the origin, not part of the body
ROOT_JOINT = 1
CAMERA_TO_WORLD = np.array([1.0, -1.0, -1.0])
FLOOR_PERCENTILE = 5
SOLE_HEIGHT = 2.0821  # cm: how far MHR's lowest body joint (the ball of the foot) is above the sole, at neutral scales
BATCH = 256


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


def place_in_world(
    skeleton: Skeleton, shape: np.ndarray, model_params: np.ndarray, camera_translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Global joint rotations (T, 127, 4) xyzw and positions (T, 127, 3) in centimetres, the floor at y = 0.

    Body joints move by the camera translation; the first frame's root is put at x = 0, z = 0; and the
    height is set so that the 5th percentile over frames of the lowest body joint is SOLE_HEIGHT."""
    states = skeleton_states(skeleton, shape, model_params)
    positions = states[..., :3] + (camera_translation * CAMERA_TO_WORLD * 100.0)[:, None, :]
    body = slice(WORLD_JOINT + 1, None)
    positions[:, body, [0, 2]] -= positions[0, ROOT_JOINT, [0, 2]]
    return states[..., 3:7], _stand(positions, np.percentile(positions[:, body, 1].min(axis=1), FLOOR_PERCENTILE))


def rest_pose(skeleton: Skeleton, shape: np.ndarray, model_params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The performer's rest skeleton, standing on the floor of the world `place_in_world` uses: global joint
    rotations (127, 4) xyzw and positions (127, 3) in centimetres. It is the model with the take's shape and
    locked proportions (bone lengths and scales) and every other parameter zero, raised or lowered so its
    lowest body joint is SOLE_HEIGHT."""
    params = np.zeros_like(model_params[:1])
    params[:, PROPORTIONS] = model_params[:1, PROPORTIONS]  # locked, so every frame's are the take's
    state = skeleton(shape[None], params)[0]
    return state[:, 3:7], _stand(state[:, :3], state[WORLD_JOINT + 1:, 1].min())
