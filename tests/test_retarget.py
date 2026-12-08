import numpy as np
import pytest
from mhr_motion import (
    NEUTRAL_REST, NEUTRAL_ROTATIONS, UNREAL, about, build_target, direction, ground, long_legs, metahuman_spec,
    pose_set, rotate, small_mapping, small_spec, segment_angles, stack, translate, walk, zero_pose,
)
from scipy.spatial.transform import Rotation

from gotha.mhr import skeleton
from gotha.retarget import METAHUMAN, METAHUMAN_BONES, retarget
from gotha.solver.world import SOLE_HEIGHT

WORLD = np.array(UNREAL)


@pytest.fixture(scope="module")
def small():
    return build_target(small_spec()), small_mapping()


def _run(target, mapping, poses, rest=None):
    rotations, positions = stack(poses)
    rest_rotations, rest_positions = rest or zero_pose()
    return retarget(target, mapping, skeleton(), rest_rotations, rest_positions, rotations, positions), positions


def _posed(target, mapping, motion):
    translations = np.repeat(target.translations[None], len(motion.rotations), axis=0)
    translations[:, target.index(mapping.pelvis)] = motion.pelvis_translation
    return target.globals(motion.rotations, translations)


def _angle(u, v):
    return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


def _perpendicular(v, axis):
    axis = axis / np.linalg.norm(axis)
    return v - (v @ axis) * axis


def test_the_metahuman_mapping_names_real_bones_and_joints():
    assert len(METAHUMAN_BONES) == len(set(METAHUMAN_BONES)) == 64
    joints = set(skeleton().names)
    for rule in METAHUMAN.rules:
        assert rule.bone in METAHUMAN_BONES and rule.joint in joints
        for name in (rule.chord or ()) + (rule.source_chord or ()):
            assert not isinstance(name, str) or name in METAHUMAN_BONES or name in joints
    assert set(METAHUMAN.spine[0]) <= set(METAHUMAN_BONES) and set(METAHUMAN.spine[1]) <= joints


def test_the_mhr_skeleton_is_parent_first_and_in_an_a_pose():
    mhr = skeleton()
    assert len(mhr.names) == 127 and all(p < i for i, p in enumerate(mhr.parents))
    arm = NEUTRAL_REST[mhr.index("l_lowarm")] - NEUTRAL_REST[mhr.index("l_uparm")]
    assert 20 < np.degrees(np.arctan2(-arm[1], arm[0])) < 70  # left arm out and down


def test_the_sole_height_is_the_neutral_zero_poses_lowest_body_joint():
    assert NEUTRAL_REST[1:, 1].min() == pytest.approx(SOLE_HEIGHT, abs=1e-4)


def test_at_the_zero_pose_every_chord_and_secondary_lies_along_the_source(small):
    target, mapping = small
    motion, _ = _run(target, mapping, [zero_pose()])
    rest_R, rest_p = target.rest_globals()
    posed_R, _ = _posed(target, mapping, motion)
    source_p = NEUTRAL_REST @ WORLD.T
    spine = set(mapping.spine[0][1:-1])

    def target_vector(points):
        p = [rest_p[target.index(n)] for n in points]
        return p[1] - p[0] if len(p) == 2 else np.cross(p[1] - p[0], p[2] - p[1])

    def source_vector(points):
        p = [source_p[skeleton().index(n)] for n in points]
        return p[1] - p[0] if len(p) == 2 else np.cross(p[1] - p[0], p[2] - p[1])

    checked = 0
    for rule in mapping.rules:
        b = target.index(rule.bone)
        turn = posed_R[0, b] @ rest_R[b].T  # how the retarget turned the bone from its rest pose
        if rule.chord is None:
            assert np.allclose(turn, np.eye(3), atol=1e-6), rule.bone  # float32 input
            continue
        if rule.bone in spine:
            continue  # these follow the spine curve; covered by the segment test
        start, end = rule.chord
        chord = target_vector((start, end)) if isinstance(end, str) else rest_R[target.index(start)] @ np.array(end)
        source_chord = source_vector(rule.source_chord)
        if isinstance(rule.secondary, str):
            secondary = source_secondary = np.array(getattr(mapping, rule.secondary))
        else:
            secondary, source_secondary = target_vector(rule.secondary[0]), source_vector(rule.secondary[1])
        assert _angle(turn @ chord, source_chord) < 1e-4, rule.bone
        assert _angle(_perpendicular(turn @ secondary, source_chord), _perpendicular(source_secondary, source_chord)) < 1e-4, rule.bone
        checked += 1
    assert checked == 15


@pytest.mark.parametrize("name", ["small", "metahuman"])
def test_every_segment_follows_the_source_in_every_motion(small, name):
    target, mapping = small if name == "small" else (build_target(metahuman_spec()), METAHUMAN)
    poses = list(pose_set().values()) + walk()
    motion, positions = _run(target, mapping, poses)
    worst = segment_angles(target, mapping, motion, positions)
    assert len(worst) >= (12 if name == "small" else 30)
    assert max(worst.values()) < 0.5, worst


def _bone_turn(target, mapping, before, after, bone):
    """The world rotation that takes `bone` from its pose in `before` to its pose in `after`."""
    motion, _ = _run(target, mapping, [before, after])
    R, _ = _posed(target, mapping, motion)
    i = target.index(bone)
    return Rotation.from_matrix(R[1, i] @ R[0, i].T), R


@pytest.mark.parametrize("joint, turned, still", [("l_lowarm", "lowerarm_l", None), ("l_wrist_twist", "hand_l", "lowerarm_l")])
def test_forearm_twist_shows_up_as_the_same_twist_on_the_target(small, joint, turned, still):
    target, mapping = small
    bent = pose_set()["elbow90"]
    forearm = bent[1][skeleton().index("l_wrist")] - bent[1][skeleton().index("l_lowarm")]
    twisted = rotate(bent, joint, about(forearm, 70))
    turn, R = _bone_turn(target, mapping, bent, twisted, turned)
    assert np.degrees(turn.magnitude()) == pytest.approx(70, abs=1e-3)
    # The axis swap to the target's space changes handedness, so the same twist reads as -70 degrees.
    assert _angle(turn.as_rotvec(), -(WORLD @ forearm)) < 1e-3
    if still:
        i = target.index(still)
        assert np.allclose(R[1, i], R[0, i], atol=1e-6)


def test_the_pelvis_moves_with_the_source_root_scaled_by_hip_height(small):
    target, mapping = small
    offset = np.array([5.0, -10.0, 20.0])
    motion, _ = _run(target, mapping, [zero_pose(), translate(zero_pose(), offset)])
    _, rest_p = target.rest_globals()
    ratio = rest_p[target.index("thigh_l")][2] / NEUTRAL_REST[skeleton().index("l_upleg")][1]
    assert ratio == pytest.approx(0.9)  # the synthetic target is MHR at nine tenths
    moved = motion.pelvis_translation[1] - motion.pelvis_translation[0]
    assert np.allclose(moved, ratio * (WORLD @ offset), atol=1e-6)  # the root bone is at the origin, unturned


def test_unmapped_bones_and_the_root_stay_at_rest(small):
    target, mapping = small
    motion, _ = _run(target, mapping, walk(12))
    for name in ("root", "twist_l", "index_r", "pinky_l", "ball_r"):
        i = target.index(name)
        assert np.allclose(np.abs(motion.rotations[:, i] @ target.rotations[i]), 1, atol=1e-9), name


def test_a_twisted_spine_still_follows_the_curve(small):
    target, mapping = small
    bent = rotate(rotate(zero_pose(), "c_spine1", Rotation.from_euler("x", 35, degrees=True)), "c_spine3", Rotation.from_euler("z", 25, degrees=True))
    motion, positions = _run(target, mapping, [bent])
    assert segment_angles(target, mapping, motion, positions)["spine"] < 0.5


def test_bad_shapes_are_refused(small):
    target, mapping = small
    rotations, positions = stack([zero_pose()])
    with pytest.raises(ValueError):
        retarget(target, mapping, skeleton(), NEUTRAL_ROTATIONS, NEUTRAL_REST, rotations[:, :10], positions[:, :10])
    with pytest.raises(ValueError):
        retarget(target, mapping, skeleton(), NEUTRAL_ROTATIONS, NEUTRAL_REST[:10], rotations, positions)
    with pytest.raises(ValueError):
        retarget(target, mapping, skeleton(), NEUTRAL_ROTATIONS[:10], NEUTRAL_REST, rotations, positions)


@pytest.fixture(scope="module")
def tall():
    """The rest pose of a performer whose legs are a tenth longer than MHR's neutral ones, on the floor."""
    return long_legs(zero_pose())


def _pelvis_and_feet(target, mapping, motion):
    _, posed_p = _posed(target, mapping, motion)
    return posed_p[:, target.index(mapping.pelvis), 2], posed_p[:, [target.index(f"{b}_{s}") for b in ("foot", "ball") for s in "lr"], 2]


def test_a_long_legged_performer_standing_at_rest_stands_the_target_at_its_own_rest(small, tall):
    target, mapping = small
    hip = skeleton().index("l_upleg")
    assert tall[1][hip, 1] - NEUTRAL_REST[hip, 1] > 5  # standing on the floor, the hips are more than 5 cm higher
    pelvis, feet = _pelvis_and_feet(target, mapping, _run(target, mapping, [tall], rest=tall)[0])
    _, rest_p = target.rest_globals()
    assert abs(pelvis[0] - rest_p[target.index(mapping.pelvis), 2]) < 0.01
    _, neutral_feet = _pelvis_and_feet(target, mapping, _run(target, mapping, [zero_pose()])[0])
    assert np.abs(feet - neutral_feet).max() < 0.5  # the feet are as high above the floor as a neutral performer's


def test_a_long_legged_squat_lowers_the_pelvis_by_the_drop_times_the_ratio_of_hip_heights(small, tall):
    target, mapping = small
    squat = long_legs(pose_set()["squat"])
    pelvis, _ = _pelvis_and_feet(target, mapping, _run(target, mapping, [tall, squat], rest=tall)[0])
    root, hip = skeleton().index("root"), skeleton().index("l_upleg")
    _, rest_p = target.rest_globals()
    ratio = rest_p[target.index("thigh_l")][2] / tall[1][hip, 1]  # both hip heights are above the floor
    assert ratio < 0.85  # the target is 0.9 of neutral MHR, so shorter still beside this performer
    drop = squat[1][root, 1] - tall[1][root, 1]
    assert drop < -20
    assert pelvis[1] - pelvis[0] == pytest.approx(ratio * drop, abs=1e-6)


@pytest.mark.parametrize("name", ["small", "metahuman"])
def test_a_long_legged_performers_segments_follow_the_source(small, tall, name):
    target, mapping = small if name == "small" else (build_target(metahuman_spec()), METAHUMAN)
    poses = [long_legs(pose) for pose in list(pose_set().values()) + walk()]
    motion, positions = _run(target, mapping, poses, rest=tall)
    worst = segment_angles(target, mapping, motion, positions)
    assert max(worst.values()) < 0.5, worst


def turned(pose, joint: str, local: Rotation):
    """The pose with one joint's frame turned by a fixed rotation in its own frame, its position unchanged:
    how a performer's scales can change a joint's rest rotation."""
    rotations = pose[0].copy()
    j = skeleton().index(joint)
    rotations[j] = (Rotation.from_quat(rotations[j]) * local).as_quat()
    return rotations, pose[1].copy()


def test_a_performer_whose_rest_turns_a_leg_joint_still_has_every_segment_follow(small):
    target, mapping = small
    knee = Rotation.from_quat(NEUTRAL_ROTATIONS[skeleton().index("l_lowleg")])
    local = knee.inv() * about((1, 0, 0), 17) * knee  # 17 degrees about the knee's hinge axis, in the joint's frame
    poses = [turned(pose, "l_lowleg", local) for pose in list(pose_set().values()) + walk()]
    motion, positions = _run(target, mapping, poses, rest=turned(zero_pose(), "l_lowleg", local))
    worst = segment_angles(target, mapping, motion, positions)
    assert max(worst.values()) < 0.5, worst


@pytest.mark.parametrize("name", ["small", "metahuman"])
def test_a_foot_whose_chord_turns_past_its_joint_points_along_the_source_and_keeps_its_twist(small, name):
    target, mapping = small if name == "small" else (build_target(metahuman_spec()), METAHUMAN)
    still = pose_set()["arms_down"]
    sideways = _perpendicular(np.array([1.0, 0.0, 0.0]), direction(still, "l_foot", "l_ball"))  # across the foot
    bent = rotate(still, "l_transversetarsal", about(sideways, 30))  # moves l_ball; l_subtalar keeps its rotation
    assert np.array_equal(bent[0][skeleton().index("l_subtalar")], still[0][skeleton().index("l_subtalar")])
    motion, positions = _run(target, mapping, [still, bent])
    R, p = _posed(target, mapping, motion)
    foot, ball = target.index("foot_l"), target.index("ball_l")
    chords = WORLD @ (positions[:, skeleton().index("l_ball")] - positions[:, skeleton().index("l_foot")]).T
    assert _angle(p[1, ball] - p[1, foot], chords[:, 1]) < 0.5
    # The turn axis is across the foot in both frames, so a foot that has not twisted about its length keeps the
    # same angle between that axis and its "left" axis, measured across the chord.
    rest_R, _ = target.rest_globals()
    left = rest_R[foot].T @ np.array(mapping.left)
    twist = [_angle(_perpendicular(R[k, foot] @ left, chords[:, k]), WORLD @ sideways) for k in (0, 1)]
    assert abs(twist[1] - twist[0]) < 0.5, twist
