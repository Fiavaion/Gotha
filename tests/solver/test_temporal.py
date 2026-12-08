import numpy as np

from gotha.solver.temporal import fill_gaps, lock_shape, low_pass, smooth_take, unwrap_detected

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


def test_an_angle_wrapping_through_pi_is_smoothed_without_a_jump():
    frames = np.arange(120)
    true = np.pi - 0.2 + 0.01 * frames  # crosses +pi at frame 20
    wrapped = (true + np.pi) % (2 * np.pi) - np.pi
    params = np.zeros((len(frames), 204))
    params[:, 3] = wrapped
    params[50] = np.nan  # an undetected frame inside the take
    motion = smooth_take(params, np.ones((len(frames), 45)), np.ones((len(frames), 3)), np.ones(len(frames)), RATE)
    assert np.abs(np.diff(motion.model_params[:, 3])).max() < 0.05
    np.testing.assert_allclose(motion.model_params[:, 3], true, atol=1e-3)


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
    np.testing.assert_array_equal(motion.model_params, np.ones((3, 204)))


def test_scales_are_locked_and_missing_frames_filled():
    params = np.random.default_rng(1).normal(size=(40, 204))
    params[10:13] = np.nan
    scores = np.full(40, 0.9)
    motion = smooth_take(params, np.ones((40, 45)), np.zeros((40, 3)), scores, RATE)
    assert np.isfinite(motion.model_params).all()
    np.testing.assert_allclose(motion.model_params[:, 136:], np.tile(np.nanmedian(params[:, 136:], axis=0), (40, 1)))
