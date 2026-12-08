import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from gotha.solver.parameters import EULER, SINGLES, TRIPLES
from gotha.solver.temporal import continuous_euler, fill_gaps, lock_shape, low_pass, smooth_take, unwrap_detected

RATE = 30.0


def test_shape_lock_ignores_low_score_frames():
    shapes = np.array([[1.0, 2.0], [1.2, 2.2], [50.0, 50.0], [np.nan, np.nan], [0.8, 1.8]])
    scales = shapes * 10
    scores = np.array([0.9, 0.8, 0.3, 0.0, 0.7])
    shape, scale = lock_shape(shapes, scales, scores)
    np.testing.assert_allclose(shape, [1.0, 2.0])
    np.testing.assert_allclose(scale, [10.0, 20.0])


def test_shape_lock_uses_every_detected_frame_when_none_is_confident():
    shapes = np.array([[1.0], [3.0], [np.nan]])
    shape, _ = lock_shape(shapes, shapes, np.array([0.2, 0.4, 0.0]))
    np.testing.assert_allclose(shape, [2.0])


def test_a_gap_is_interpolated_and_the_ends_held():
    values = np.array([[np.nan], [1.0], [np.nan], [np.nan], [4.0], [np.nan]])
    np.testing.assert_allclose(fill_gaps(values)[:, 0], [1.0, 1.0, 2.0, 3.0, 4.0, 4.0])


def test_a_single_angle_wrapping_through_pi_is_smoothed_without_a_jump():
    frames = np.arange(120)
    true = np.pi - 0.2 + 0.01 * frames  # crosses +pi at frame 20
    wrapped = (true + np.pi) % (2 * np.pi) - np.pi
    params = np.zeros((len(frames), 204))
    single = SINGLES[0]
    params[:, single] = wrapped
    params[50] = np.nan  # an undetected frame inside the take
    motion = smooth_take(params, np.ones((len(frames), 45)), np.ones((len(frames), 3)), np.ones(len(frames)), RATE)
    assert np.abs(np.diff(motion.model_params[:, single])).max() < 0.05
    np.testing.assert_allclose(motion.model_params[:, single], true, atol=1e-3)


def _as_estimated(rotations: Rotation) -> np.ndarray:
    """Euler angles as the estimator gives them: one canonical triple per frame, so they jump at gimbal lock."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return rotations.as_euler(EULER)


def _smoothed(triples: np.ndarray, group: int) -> Rotation:
    params = np.zeros((len(triples), 204))
    params[:, TRIPLES[group]] = triples
    frames = len(triples)
    motion = smooth_take(params, np.ones((frames, 45)), np.ones((frames, 3)), np.ones(frames), RATE)
    return Rotation.from_euler(EULER, motion.model_params[:, TRIPLES[group]])


def _degrees_between(a: Rotation, b: Rotation) -> np.ndarray:
    return np.degrees((a * b.inv()).magnitude())


def test_a_global_turn_through_gimbal_lock_keeps_its_rotation():
    true = Rotation.from_rotvec(np.outer(np.radians(np.linspace(0, 200, 61)), [0, 1, 0]))  # 0 to 200 degrees in 2 s
    assert _degrees_between(_smoothed(_as_estimated(true), 0), true).max() < 1


def test_a_shoulder_driven_through_its_gimbal_region_keeps_its_rotation():
    angles = np.radians(np.linspace(60, 120, 45))
    true = Rotation.from_rotvec(np.outer(angles, [0, 1, 0])) * Rotation.from_rotvec(np.outer(0.4 * np.sin(4 * angles), [1, 0, 0]))
    shoulder = [tuple(group) for group in TRIPLES].index((43, 44, 45))  # the left upper arm
    assert _degrees_between(_smoothed(_as_estimated(true), shoulder), true).max() < 1


def test_a_gap_across_a_turn_is_filled_the_short_way_round():
    true = Rotation.from_rotvec(np.outer(np.radians(np.linspace(150, 210, 31)), [0, 0, 1]))
    triples = _as_estimated(true)
    triples[10:21] = np.nan  # undetected while the angle passes 180 degrees
    assert _degrees_between(_smoothed(triples, 0), true).max() < 1


def test_jitter_on_a_rotation_near_gimbal_lock_is_reduced():
    true = Rotation.from_euler(EULER, [0.3, np.radians(88), -0.5])
    noise = Rotation.from_rotvec(np.radians(2.0) * np.random.default_rng(4).normal(size=(300, 3)))
    noisy = noise * true
    smoothed = _smoothed(_as_estimated(noisy), 0)
    assert _degrees_between(smoothed, true).mean() < 0.6 * _degrees_between(noisy, true).mean()


def test_continuous_angles_give_the_same_rotations_without_jumps():
    true = Rotation.from_rotvec(np.outer(np.radians(np.linspace(0, 400, 81)), [0.1, 0.05, 1]))  # past +-180 twice
    canonical = _as_estimated(true)[:, None, :]
    continuous = continuous_euler(canonical)
    assert np.abs(np.diff(canonical, axis=0)).max() > 3  # the estimator's angles jump
    assert np.abs(np.diff(continuous, axis=0)).max() < 0.5
    assert _degrees_between(Rotation.from_euler(EULER, continuous[:, 0]), true).max() < 1e-6


def test_unwrap_leaves_undetected_rows_as_nan():
    angles = np.array([[3.1], [np.nan], [-3.1]])
    result = unwrap_detected(angles)
    assert np.isnan(result[1, 0]) and result[2, 0] > np.pi


def test_noise_is_reduced_and_a_1hz_motion_keeps_its_amplitude():
    rng = np.random.default_rng(0)
    time = np.arange(600) / RATE
    motion = np.sin(2 * np.pi * 1.0 * time)
    noise = rng.normal(0, 0.1, len(time))
    filtered = low_pass((motion + noise)[:, None], RATE)[:, 0]
    middle = slice(60, -60)
    assert np.std(filtered[middle] - motion[middle]) < 0.7 * np.std(noise[middle])  # a 6 Hz cut-off at 30 fps keeps 40% of white noise's power
    clean = low_pass(motion[:, None], RATE)[:, 0]
    assert np.ptp(clean[middle]) / np.ptp(motion[middle]) >= 0.95


def test_a_very_short_take_passes_through():
    values = np.arange(5, dtype=float)[:, None]
    np.testing.assert_array_equal(low_pass(values, RATE), values)
    motion = smooth_take(np.ones((3, 204)), np.ones((3, 45)), np.ones((3, 3)), np.ones(3), RATE)
    np.testing.assert_allclose(motion.model_params, np.ones((3, 204)), atol=1e-12)


def test_the_proportions_bone_lengths_and_scales_are_locked_and_missing_frames_filled():
    params = np.random.default_rng(1).normal(size=(40, 204))
    params[10:13] = np.nan
    scores = np.full(40, 0.9)
    scores[:5] = 0.1  # not confident, so not part of the lock
    motion = smooth_take(params, np.ones((40, 45)), np.zeros((40, 3)), scores, RATE)
    assert np.isfinite(motion.model_params).all()
    locked = np.nanmedian(params[5:, 130:], axis=0)
    np.testing.assert_allclose(motion.model_params[:, 130:], np.tile(locked, (40, 1)))
    assert np.ptp(motion.model_params[:, 129]) > 0.1  # the last joint angle is still per frame
