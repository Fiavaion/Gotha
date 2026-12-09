import json
from dataclasses import asdict

import numpy as np
import pytest
from mhr_motion import _subtree, about, zero_pose
from scipy.spatial.transform import Rotation

from gotha.mhr import skeleton
from gotha.solver.world import ROOT_JOINT, SOLE_HEIGHT, WORLD_JOINT, _contacts, place_in_world, rest_pose

JOINTS = 127
FRAME_RATE = 30.0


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
    rotations, _, _ = place_in_world(fake_mhr, shape, params, camera, FRAME_RATE)
    np.testing.assert_array_equal(rotations, fake_mhr(np.tile(shape, (len(params), 1)), params)[..., 3:7])


def test_the_root_starts_at_the_origin_in_x_and_z():
    shape, params, camera = _take()
    _, positions, _ = place_in_world(fake_mhr, shape, params, camera, FRAME_RATE)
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
        _, positions, _ = place_in_world(fake_mhr, shape, params, camera, FRAME_RATE)
        np.testing.assert_allclose(np.percentile(positions[:, 1:, 1].min(axis=1), 5), SOLE_HEIGHT)


def test_standing_at_rest_puts_every_joint_where_the_rest_pose_has_it():
    shape, params, camera = _take(1)
    params[:, 3:] = 0.0
    params[:, 136:] = 0.4
    _, positions, _ = place_in_world(fake_mhr, shape, params, camera, FRAME_RATE)
    _, rest = rest_pose(fake_mhr, shape, params)
    np.testing.assert_allclose(positions[0, 1:, 1], rest[1:, 1])


def test_camera_translation_moves_the_body_in_centimetres_with_y_and_z_negated():
    shape, params, camera = _take()
    params[:, 6] = 0.0
    camera[1] += [1.0, 0.5, -2.0]  # metres, camera frame
    _, positions, _ = place_in_world(fake_mhr, shape, params, camera, FRAME_RATE)
    step = positions[1, ROOT_JOINT] - positions[0, ROOT_JOINT]
    expected = 100.0 * (camera[1] - camera[0]) * np.array([1.0, -1.0, -1.0])
    np.testing.assert_allclose(step, expected, atol=1e-9)


def test_long_takes_are_run_in_batches():
    calls = []

    def counting(shape, params):
        calls.append(len(params))
        return fake_mhr(shape, params)

    shape, params, camera = _take(600)
    place_in_world(counting, shape, params, camera, FRAME_RATE)
    assert sum(calls) == 600 and max(calls) <= 256


# A synthetic walk on a level floor, seen by a camera that may be tilted.

STEP = 15  # frames a foot takes to swing: half a second at FRAME_RATE
UP = np.array([0.0, 1.0, 0.0])
BALLS = [skeleton().index("l_ball"), skeleton().index("r_ball")]
PITCH_AND_ROLL = about((1, 0, 0), 10) * about((0, 0, 1), 5)


def _walk(steps: int = 8, stride: float = 20.0, weave: float = 20.0, track: float | None = None, hold: float = 0.0):
    """Rotations (T, J, 4), positions (T, J, 3) and which ball is planted (T, 2) of a performer who stands,
    walks forward `stride` cm per step while weaving `weave` cm sideways, and stands again; then, if `hold`,
    rises with both feet `hold` cm off the floor, stays there for a second and comes down. `track` sets the
    distance between the feet in cm (the zero pose's otherwise)."""
    rest_rotations, rest = zero_pose()
    feet = [_subtree(skeleton().index(name)) for name in ("l_foot", "r_foot")]
    sideways = np.zeros(2) if track is None else np.array([track / 2, -track / 2]) - rest[BALLS, 0]
    forward = np.zeros(2)  # each ball's forward distance from where it starts
    frames = [(forward.copy(), np.zeros(2), 0.0)] * STEP  # (forward, lift, body raised) per frame
    for step in range(steps):
        side = step % 2
        start = forward[side]
        for f in range(1, STEP + 1):
            forward[side] = start + stride * (1 if step == 0 else 2) * f / STEP
            lift = np.zeros(2)
            lift[side] = 10.0 * np.sin(np.pi * f / STEP)
            frames.append((forward.copy(), lift, 0.0))
    frames += [(forward.copy(), np.zeros(2), 0.0)] * STEP
    if hold:
        rise = [hold * np.sin(np.pi / 2 * f / 6) for f in range(1, 7)]
        for raised in rise + [hold] * int(FRAME_RATE) + rise[::-1][1:] + [0.0] * STEP:
            frames.append((forward.copy(), np.zeros(2), raised))
    positions = np.empty((len(frames), *rest.shape))
    planted = np.empty((len(frames), 2), dtype=bool)
    for t, (ahead, lift, raised) in enumerate(frames):
        balls = rest[BALLS] + np.column_stack([sideways + weave * np.sin(2 * np.pi * (rest[BALLS, 2] + ahead) / 200.0), lift, ahead])
        offsets = balls - rest[BALLS]
        positions[t] = rest + [offsets[:, 0].mean(), 0.0, offsets[:, 2].mean()]
        for foot, offset in zip(feet, offsets):
            positions[t, foot] = rest[foot] + offset
        positions[t, 1:, 1] += raised
        positions[t, WORLD_JOINT] = 0.0
        planted[t] = (lift == 0.0) & (raised == 0.0)
    return np.tile(rest_rotations, (len(frames), 1, 1)), positions, planted


def _seen(rotations, positions, tilt=Rotation.identity()):
    """The skeleton states a camera 4 m from the performer and turned by `tilt` sees, and what `place_in_world`
    makes of them."""
    states = np.zeros((*positions.shape[:2], 8))
    states[:, 1:, :3] = tilt.apply((positions[:, 1:] + [0.0, 0.0, 400.0]).reshape(-1, 3)).reshape(-1, JOINTS - 1, 3)
    states[:, 1:, 3:7] = (tilt * Rotation.from_quat(rotations[:, 1:].reshape(-1, 4))).as_quat().reshape(-1, JOINTS - 1, 4)
    states[:, 0, 6] = 1.0
    states[..., 7] = 1.0
    params = np.zeros((len(states), 204))
    params[:, 0] = np.arange(len(states))
    recorded = states.copy()

    def replay(shape, chunk):
        return recorded[chunk[:, 0].astype(int)].copy()

    return states, place_in_world(replay, np.zeros(45), params, np.zeros((len(states), 3)), FRAME_RATE)


def _unlevelled(states):
    """Positions as the world was placed before levelling: root at the origin, lowest joint on the floor."""
    positions = states[..., :3].copy()
    positions[:, 1:, [0, 2]] -= positions[0, ROOT_JOINT, [0, 2]]
    positions[:, 1:, 1] += SOLE_HEIGHT - np.percentile(positions[:, 1:, 1].min(axis=1), 5)
    positions[:, WORLD_JOINT] = 0.0
    return positions


def _degrees(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1.0, 1.0))))


def _normal(points) -> np.ndarray:
    normal = np.linalg.svd(points - points.mean(axis=0))[2][2]
    return normal if normal[1] > 0 else -normal


def test_the_synthetic_walk_covers_the_floor_in_two_directions():
    _, positions, planted = _walk()
    stance = positions[:, BALLS][planted]
    assert np.ptp(stance[:, 2]) >= 100.0 and np.ptp(stance[:, 0]) >= 30.0
    assert planted[:, 0].sum() < len(planted) and planted[:, 1].sum() < len(planted)  # each foot also swings
    assert np.ptp(stance[:, 1]) < 1e-6  # every planted ball is on one level floor
    assert np.ptp(positions[:, BALLS, 1]) > 5.0  # and the swinging ones lift off it


@pytest.mark.parametrize("tilt", [PITCH_AND_ROLL, about((1, 0, 0), 20)], ids=["pitch10_roll5", "pitch20"])
def test_a_tilted_camera_is_levelled_from_the_floor(tilt):
    rotations, positions, planted = _walk()
    _, (_, placed, levelling) = _seen(rotations, positions, tilt)
    assert levelling.applied and levelling.reason is None and levelling.corrected == [True, True]
    assert levelling.tilt_degrees == pytest.approx(_degrees(tilt.apply(UP), UP), abs=1.0)
    stance = placed[:, BALLS][planted]
    assert _degrees(_normal(stance), UP) < 1.0
    assert np.ptp(stance[:, 1]) < 1.0  # no rise or sink as the performer walks towards the camera
    np.testing.assert_allclose(np.percentile(placed[:, 1:, 1].min(axis=1), 5), SOLE_HEIGHT)


def test_an_untilted_camera_is_left_as_it_was():
    rotations, positions, _ = _walk()
    states, (placed_rotations, placed, levelling) = _seen(rotations, positions)
    assert levelling.applied and levelling.corrected == [True, True] and levelling.tilt_degrees < 0.1
    np.testing.assert_allclose(placed_rotations, states[..., 3:7], atol=1e-7)
    np.testing.assert_allclose(placed, _unlevelled(states), atol=1e-6)


def test_levelling_turns_about_a_horizontal_axis_only():
    rotations, positions, _ = _walk()
    states, (placed_rotations, _, _) = _seen(rotations, positions, PITCH_AND_ROLL)
    turn = Rotation.from_quat(placed_rotations[:, 1:].reshape(-1, 4)) * Rotation.from_quat(states[:, 1:, 3:7].reshape(-1, 4)).inv()
    axes = turn.as_rotvec()
    np.testing.assert_allclose(axes, np.tile(axes[0], (len(axes), 1)), atol=1e-9)  # one rotation for every joint
    assert abs(axes[0, 1]) < 1e-9 and np.linalg.norm(axes[0]) > np.radians(5)
    _, (_, untilted, _) = _seen(rotations, positions)
    _, (_, pitched, _) = _seen(rotations, positions, about((1, 0, 0), 20))
    np.testing.assert_allclose(pitched, untilted, atol=1e-6)  # a pure pitch is undone exactly, with no turn added


def test_a_jump_held_off_the_floor_and_noisy_joints_do_not_tilt_the_fit():
    rotations, positions, planted = _walk(hold=35.0)
    noisy = positions + np.random.default_rng(5).normal(0.0, 1.0 / np.sqrt(3.0), positions.shape)  # 1 cm RMS
    noisy[:, WORLD_JOINT] = 0.0
    seen, (_, placed, levelling) = _seen(rotations, noisy, PITCH_AND_ROLL)
    contacts, _ = _contacts(seen[..., :3], FRAME_RATE)
    assert _degrees(_normal(contacts), PITCH_AND_ROLL.apply(UP)) > 1.0  # the held feet are contacts and would tilt a plain fit
    assert levelling.applied and levelling.corrected == [True, True]
    assert levelling.tilt_degrees == pytest.approx(_degrees(PITCH_AND_ROLL.apply(UP), UP), abs=1.0)
    assert _degrees(_normal(placed[:, BALLS][planted]), UP) < 1.0


def _noisy(positions, spread: float, seed: int):
    noisy = positions + np.random.default_rng(seed).normal(0.0, spread, positions.shape)
    noisy[:, WORLD_JOINT] = 0.0
    return noisy


def _slope(points, direction) -> float:
    """The least-squares slope in degrees of `points` (N, 3) along the horizontal unit `direction` (x, z)."""
    horizontal = points[:, [0, 2]]
    design = np.column_stack([horizontal @ direction, horizontal @ [-direction[1], direction[0]], np.ones(len(points))])
    return float(np.degrees(np.arctan(np.linalg.lstsq(design, points[:, 1], rcond=None)[0][0])))


def _left_as_it_was(states, placed_rotations, placed):
    np.testing.assert_array_equal(placed_rotations, states[..., 3:7])
    np.testing.assert_allclose(placed, _unlevelled(states), atol=1e-9)


def test_standing_in_one_spot_leaves_the_world_as_it_was():
    rotations, positions, _ = _walk(steps=0)
    states, (placed_rotations, placed, levelling) = _seen(rotations, _noisy(positions, 0.3, 3), PITCH_AND_ROLL)
    assert levelling.contacts >= 30 and levelling.stretches == 2  # each foot planted throughout
    assert (levelling.applied, levelling.tilt_degrees, levelling.reason) == (False, 0.0, "too_few_stretches")
    _left_as_it_was(states, placed_rotations, placed)


def test_a_straight_narrow_track_is_levelled_along_the_walk_only():
    rotations, positions, planted = _walk(steps=8, weave=0.0, track=5.0)
    states, (_, placed, levelling) = _seen(rotations, _noisy(positions, 1.0, 3), PITCH_AND_ROLL)
    assert levelling.corrected == [True, False] and levelling.reason == "floor_too_uncertain"
    assert levelling.applied and levelling.tilt_degrees > 5.0
    walk, side = np.array([0.0, 1.0]), np.array([1.0, 0.0])  # the performer walks along z, the feet side by side in x
    assert abs(np.array(levelling.directions[0]) @ walk) > 0.99  # the record names the walk as the along direction
    stance = placed[:, BALLS][planted]
    assert abs(_slope(stance, walk)) < 1.0
    camera_stance = _unlevelled(states)[:, BALLS][planted]
    assert _slope(stance, side) == pytest.approx(_slope(camera_stance, side), abs=0.2)  # across: as the camera gave it


def test_a_few_stretches_that_disagree_about_the_floor_leave_the_world_as_it_was():
    rotations, positions, planted = _walk(steps=2)
    _, (_, _, sound) = _seen(rotations, positions, PITCH_AND_ROLL)
    assert sound.corrected == [True, True]  # the same steps on a true floor are levelled
    for side, name in enumerate(("l_foot", "r_foot")):  # each foot's planted stretches 1.5 cm high, then low, ...
        stretch = np.cumsum(np.diff(planted[:, side].astype(int), prepend=0) == 1) - 1
        positions[:, _subtree(skeleton().index(name)), 1] += np.where(stretch % 2 == 0, 1.5, -1.5)[:, None]
    states, (placed_rotations, placed, levelling) = _seen(rotations, positions, PITCH_AND_ROLL)
    assert levelling.stretches >= 4
    assert min(levelling.error_degrees) >= 1.5
    assert (levelling.applied, levelling.corrected, levelling.reason) == (False, [False, False], "floor_too_uncertain")
    _left_as_it_was(states, placed_rotations, placed)


@pytest.mark.parametrize("motion", [dict(), dict(steps=0), dict(steps=8, weave=0.0, track=5.0)],
                         ids=["levelled", "too_few_stretches", "one_direction"])
def test_the_levelling_record_is_plain_json(motion):
    rotations, positions, _ = _walk(**motion)
    _, (_, _, levelling) = _seen(rotations, _noisy(positions, 1.0, 3), PITCH_AND_ROLL)
    record = json.loads(json.dumps(asdict(levelling), allow_nan=False))
    assert record == asdict(levelling)


@pytest.mark.parametrize("frames", [60, 5], ids=["moving_feet", "shorter_than_the_contact_window"])
def test_a_take_with_no_still_feet_is_not_levelled(frames):
    shape, params, camera = _take(frames)
    _, _, levelling = place_in_world(fake_mhr, shape, params, camera, FRAME_RATE)
    assert (levelling.applied, levelling.reason) == (False, "too_few_contacts")
