import numpy as np

from gotha.solver.world import ROOT_JOINT, WORLD_JOINT, place_in_world

JOINTS = 127


def fake_mhr(shape: np.ndarray, params: np.ndarray) -> np.ndarray:
    """A stand-in skeleton: joint i hangs 0.5 cm below joint i - 1; params[:, 6] raises the body (cm / 10)."""
    count = len(params)
    state = np.zeros((count, JOINTS, 8))
    joints = np.arange(1, JOINTS)
    state[:, 1:, 0] = 3.0 + shape[:, :1]
    state[:, 1:, 1] = 100.0 - 0.5 * joints + 10.0 * params[:, 6:7]
    state[:, 1:, 2] = 0.1 * joints
    quaternion = params[:, 3:7] + np.array([0.0, 0.0, 0.0, 1.0])
    state[:, :, 3:7] = (quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True))[:, None, :]
    state[:, :, 7] = 1.0
    return state


def _take(frames: int = 60):
    rng = np.random.default_rng(2)
    params = np.zeros((frames, 204))
    params[:, 3:7] = rng.normal(0, 0.2, (frames, 4))
    params[:, 6] = rng.normal(0, 0.5, frames)
    camera = np.column_stack([np.linspace(0.2, 1.2, frames), np.full(frames, 0.3), np.full(frames, 4.0)])
    return np.ones(45), params, camera


def test_rotations_pass_through_unchanged():
    shape, params, camera = _take()
    rotations, _ = place_in_world(fake_mhr, shape, params, camera)
    np.testing.assert_array_equal(rotations, fake_mhr(np.tile(shape, (len(params), 1)), params)[..., 3:7])


def test_the_root_starts_at_the_origin_in_x_and_z():
    shape, params, camera = _take()
    _, positions = place_in_world(fake_mhr, shape, params, camera)
    np.testing.assert_allclose(positions[0, ROOT_JOINT, [0, 2]], [0.0, 0.0], atol=1e-9)
    np.testing.assert_array_equal(positions[:, WORLD_JOINT], 0.0)


def test_the_floor_rule_holds():
    shape, params, camera = _take()
    _, positions = place_in_world(fake_mhr, shape, params, camera)
    zero_pose_lowest = 100.0 - 0.5 * (JOINTS - 1)
    lowest = positions[:, 1:, 1].min(axis=1)
    np.testing.assert_allclose(np.percentile(lowest, 5), zero_pose_lowest)


def test_camera_translation_moves_the_body_in_centimetres_with_y_and_z_negated():
    shape, params, camera = _take()
    params[:, 6] = 0.0
    camera[1] += [1.0, 0.5, -2.0]  # metres, camera frame
    _, positions = place_in_world(fake_mhr, shape, params, camera)
    step = positions[1, ROOT_JOINT] - positions[0, ROOT_JOINT]
    expected = 100.0 * (camera[1] - camera[0]) * np.array([1.0, -1.0, -1.0])
    np.testing.assert_allclose(step, expected, atol=1e-9)


def test_long_takes_are_run_in_batches():
    calls = []

    def counting(shape, params):
        calls.append(len(params))
        return fake_mhr(shape, params)

    shape, params, camera = _take(600)
    place_in_world(counting, shape, params, camera)
    assert sum(calls) == 601 and max(calls) <= 256  # the frames, then the zero pose
