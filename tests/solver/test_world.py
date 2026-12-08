import numpy as np
import pytest

from gotha.solver.world import ROOT_JOINT, SOLE_HEIGHT, WORLD_JOINT, place_in_world, rest_pose

JOINTS = 127


def fake_mhr(shape: np.ndarray, params: np.ndarray) -> np.ndarray:
    """A stand-in skeleton: joint i hangs 0.5 cm below joint i - 1; params[:, 6] raises the body (cm / 10), and
    the first bone length, params[:, 130], and the first scale, params[:, 136], stretch it (each joint hangs
    0.5 cm more per unit)."""
    count = len(params)
    state = np.zeros((count, JOINTS, 8))
    joints = np.arange(1, JOINTS)
    state[:, 1:, 0] = 3.0 + shape[:, :1]
    state[:, 1:, 1] = 100.0 - 0.5 * joints * (1.0 + params[:, 130:131] + params[:, 136:137]) + 10.0 * params[:, 6:7]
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


def test_the_rest_pose_is_the_locked_shape_and_proportions_with_a_zero_pose_standing_on_the_floor():
    shape, params, camera = _take()
    params[:, 130:] = 0.4
    rotations, positions = rest_pose(fake_mhr, shape, params)
    expected = np.zeros((1, 204))
    expected[0, 130:] = 0.4  # bone lengths and scales, nothing else
    model = fake_mhr(shape[None], expected)[0]
    assert rotations.shape == (JOINTS, 4) and positions.shape == (JOINTS, 3)
    np.testing.assert_array_equal(rotations, model[:, 3:7])
    np.testing.assert_array_equal(positions[1:, [0, 2]], model[1:, [0, 2]])  # the shape is the take's; horizontal untouched
    np.testing.assert_allclose(positions[1:, 1] - positions[1:, 1].min(), model[1:, 1] - model[1:, 1].min())
    assert positions[1:, 1].min() == pytest.approx(SOLE_HEIGHT)  # the lowest body joint stands where a sole puts it
    np.testing.assert_array_equal(positions[WORLD_JOINT], 0.0)


def test_the_floor_rule_stands_the_lowest_body_joint_at_the_sole_height():
    shape, params, camera = _take()
    for scale in (0.0, 0.4):  # a neutral body and a longer one, whose joints hang lower in MHR's frame
        params[:, 136:] = scale
        _, positions = place_in_world(fake_mhr, shape, params, camera)
        np.testing.assert_allclose(np.percentile(positions[:, 1:, 1].min(axis=1), 5), SOLE_HEIGHT)


def test_standing_at_rest_puts_every_joint_where_the_rest_pose_has_it():
    shape, params, camera = _take(1)
    params[:, 3:] = 0.0
    params[:, 136:] = 0.4
    _, positions = place_in_world(fake_mhr, shape, params, camera)
    _, rest = rest_pose(fake_mhr, shape, params)
    np.testing.assert_allclose(positions[0, 1:, 1], rest[1:, 1])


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
    assert sum(calls) == 600 and max(calls) <= 256
