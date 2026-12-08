"""Synthetic MHR motion and synthetic target skeletons, made without any model.

A motion starts from the MHR zero pose and turns a joint's whole subtree about that joint by a
world-space rotation, so every pose is a valid MHR skeleton state. MHR world: +Y up, +Z
forward, +X the character's left.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gotha.mhr import skeleton
from gotha.retarget import BoneRule, Mapping, TargetSkeleton
from gotha.solver.world import SOLE_HEIGHT

Pose = tuple[np.ndarray, np.ndarray]  # global xyzw rotations (J, 4), positions (J, 3)
UNREAL = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))
# MHR's zero pose at neutral shape and scales, written by tools/derive_mhr_skeleton.py: the rest
# skeleton of a neutral performer, global xyzw rotations (J, 4) and positions (J, 3) in cm.
with np.load(Path(__file__).with_name("mhr_neutral_rest.npz")) as _neutral:
    NEUTRAL_ROTATIONS, NEUTRAL_REST = _neutral["rotations"], _neutral["positions"]


def zero_pose() -> Pose:
    return NEUTRAL_ROTATIONS.copy(), NEUTRAL_REST.copy()


def _subtree(joint: int) -> np.ndarray:
    parents = skeleton().parents
    inside = np.zeros(len(parents), dtype=bool)
    inside[joint] = True
    for i in range(joint + 1, len(parents)):
        inside[i] = parents[i] >= 0 and inside[parents[i]]
    return inside


def rotate(pose: Pose, joint: str, rotation: Rotation) -> Pose:
    """Turn `joint` and everything below it about the joint by a world rotation."""
    rotations, positions = pose[0].copy(), pose[1].copy()
    j = skeleton().index(joint)
    inside = _subtree(j)
    pivot = positions[j].copy()
    rotations[inside] = (rotation * Rotation.from_quat(rotations[inside])).as_quat()
    positions[inside] = pivot + rotation.apply(positions[inside] - pivot)
    return rotations, positions


def about(axis, degrees: float) -> Rotation:
    return Rotation.from_rotvec(np.radians(degrees) * np.asarray(axis, dtype=float) / np.linalg.norm(axis))


def direction(pose: Pose, a: str, b: str) -> np.ndarray:
    v = pose[1][skeleton().index(b)] - pose[1][skeleton().index(a)]
    return v / np.linalg.norm(v)


def aim(pose: Pose, joint: str, child: str, target) -> Pose:
    """Turn the subtree of `joint` so that the joint-to-child direction becomes `target`."""
    current = direction(pose, joint, child)
    target = np.asarray(target, dtype=float) / np.linalg.norm(target)
    axis = np.cross(current, target)
    angle = np.degrees(np.arctan2(np.linalg.norm(axis), current @ target))
    return rotate(pose, joint, about(axis, angle))


def twist(pose: Pose, joint: str, child: str, degrees: float) -> Pose:
    """Turn the subtree of `joint` about its own joint-to-child axis."""
    return rotate(pose, joint, about(direction(pose, joint, child), degrees))


def translate(pose: Pose, offset) -> Pose:
    return pose[0].copy(), pose[1] + np.asarray(offset, dtype=float)


def ground(pose: Pose) -> Pose:
    """Stand the pose on the floor as the solve does: its lowest body joint at SOLE_HEIGHT."""
    return translate(pose, (0.0, SOLE_HEIGHT - pose[1][1:, 1].min(), 0.0))  # joint 0 is not part of the body


def long_legs(pose: Pose, factor: float = 1.1) -> Pose:
    """The same pose for a performer whose leg segments are `factor` times as long, standing on the
    floor. Every segment below each hip keeps its direction, so the rotations do not change."""
    parents = skeleton().parents
    positions = pose[1].copy()
    for hip in ("l_upleg", "r_upleg"):
        for j in np.flatnonzero(_subtree(skeleton().index(hip)))[1:]:  # parents come first
            positions[j] = positions[parents[j]] + factor * (pose[1][j] - pose[1][parents[j]])
    return ground((pose[0].copy(), positions))


def pose_set() -> dict[str, Pose]:
    x, y = (1, 0, 0), (0, 1, 0)
    rest = zero_pose()
    poses = {"rest": rest}
    poses["arms_down"] = aim(aim(rest, "l_uparm", "l_lowarm", (0.17, -0.985, 0)), "r_uparm", "r_lowarm", (-0.17, -0.985, 0))
    poses["arm_forward90"] = aim(rest, "l_uparm", "l_lowarm", (0, 0, 1))
    poses["elbow90"] = rotate(poses["arm_forward90"], "l_lowarm", about(y, -90))
    poses["arm_up"] = aim(rest, "l_uparm", "l_lowarm", (0.1, 0.995, 0))
    squat = rest
    for s in "lr":
        squat = rotate(squat, f"{s}_upleg", about(x, -100))
        squat = rotate(squat, f"{s}_lowleg", about(x, 120))
        squat = aim(squat, f"{s}_uparm", f"{s}_lowarm", (0.1 if s == "l" else -0.1, 0, 1))
    poses["squat"] = ground(rotate(squat, "c_spine0", about(x, 20)))
    poses["torso_twist45"] = rotate(rest, "c_spine0", about(y, 45))
    poses["head_turn60"] = rotate(rest, "c_neck", about(y, 60))
    poses["forearm_twist80"] = twist(poses["elbow90"], "l_lowarm", "l_wrist", 80)
    return poses


def walk(frames: int = 60) -> list[Pose]:
    """One stride: legs, knees and arms swing, the torso twists, and the body moves forward."""
    x, y = (1, 0, 0), (0, 1, 0)
    cycle = []
    for f in range(frames):
        phase = 2 * np.pi * f / frames
        swing = np.sin(phase)
        pose = zero_pose()
        pose = rotate(pose, "l_upleg", about(x, -25 * swing))
        pose = rotate(pose, "r_upleg", about(x, 25 * swing))
        pose = rotate(pose, "l_lowleg", about(x, 5 + 40 * max(0.0, np.sin(phase - 1.2))))
        pose = rotate(pose, "r_lowleg", about(x, 5 + 40 * max(0.0, np.sin(phase + np.pi - 1.2))))
        pose = rotate(pose, "l_uparm", about(x, 20 * swing))
        pose = rotate(pose, "r_uparm", about(x, -20 * swing))
        pose = rotate(pose, "l_lowarm", about(x, -(20 + 15 * max(0.0, swing))))
        pose = rotate(pose, "r_lowarm", about(x, -(20 + 15 * max(0.0, -swing))))
        pose = rotate(pose, "c_spine0", about(y, 6 * swing))
        cycle.append(translate(ground(pose), (0, 0, 40.0 * f / frames)))
    return cycle


def stack(poses: list[Pose]) -> tuple[np.ndarray, np.ndarray]:
    """Poses as the solve stage writes them: float32 (T, J, 4) rotations and (T, J, 3) positions."""
    return (np.array([p[0] for p in poses], dtype=np.float32), np.array([p[1] for p in poses], dtype=np.float32))


def write_body(path, poses: list[Pose], rest: Pose | None = None) -> None:
    """The arrays of `solve/body.npz` that the export reads, for a performer whose rest pose is `rest`
    (by default the neutral zero pose), and beside it the `body.json` that marks the solve as complete."""
    rotations, positions = stack(poses)
    rest_rotations, rest_positions = rest or zero_pose()
    np.savez(
        path, joint_rotations=rotations, joint_positions=positions,
        rest_joint_rotations=rest_rotations.astype(np.float32), rest_joint_positions=rest_positions.astype(np.float32),
    )
    Path(path).with_suffix(".json").write_text("{}", encoding="utf-8")


# Synthetic targets. A spec row is (bone, parent, point, tip): the point is an MHR joint, or
# (joint, joint, weight) for a point between two; with a tip (joint, sign) the bone's x axis,
# times sign, points at that joint, as in a MetaHuman bone that has no child.

def _point(pose: Pose, point) -> np.ndarray:
    if point is None:
        return np.zeros(3)
    if isinstance(point, str):
        return pose[1][skeleton().index(point)]
    a, b, w = point
    return (1 - w) * _point(pose, a) + w * _point(pose, b)


def build_target(spec, seed: int = 7, scale: float = 0.9) -> TargetSkeleton:
    """A target in Unreal-like space (+Z up, +Y forward), arms in a T-pose, scaled, with a random
    rest orientation for every bone but the top one."""
    pose = aim(aim(zero_pose(), "l_uparm", "l_lowarm", (1, 0, 0)), "r_uparm", "r_lowarm", (-1, 0, 0))
    world = np.array(UNREAL)
    random = np.random.default_rng(seed)
    names = [row[0] for row in spec]
    positions = np.array([scale * world @ _point(pose, row[2]) for row in spec])
    rotations = []
    for (_, parent, point, tip), position in zip(spec, positions):
        if parent is None:
            rotations.append(Rotation.identity())
        elif tip is None:
            rotations.append(Rotation.from_quat(random.normal(size=4)))
        else:
            joint, sign = tip
            along = sign * (scale * world @ _point(pose, joint) - position)
            frame = Rotation.align_vectors([along], [[1.0, 0.0, 0.0]])[0]
            rotations.append(frame * Rotation.from_rotvec([random.uniform(-np.pi, np.pi), 0, 0]))
    parents = tuple(-1 if row[1] is None else names.index(row[1]) for row in spec)
    translations, locals_ = [], []
    for bone, parent in enumerate(parents):
        if parent < 0:
            translations.append(positions[bone])
            locals_.append(rotations[bone])
        else:
            translations.append(rotations[parent].inv().apply(positions[bone] - positions[parent]))
            locals_.append(rotations[parent].inv() * rotations[bone])
    return TargetSkeleton(tuple(names), parents, np.array(translations), np.array([r.as_quat() for r in locals_]))


def small_spec() -> list:
    """A small humanoid with an extra spine joint, an unmapped forearm bone and finger bones."""
    spec = [
        ("root", None, None, None),
        ("pelvis", "root", "root", None),
        ("spine_a", "pelvis", "c_spine0", None),
        ("spine_b", "spine_a", ("c_spine0", "c_spine1", 0.5), None),
        ("spine_c", "spine_b", "c_spine1", None),
        ("spine_d", "spine_c", "c_spine2", None),
        ("spine_e", "spine_d", "c_spine3", None),
        ("neck", "spine_e", "c_neck", None),
        ("head", "neck", "c_head", None),
    ]
    for s in "lr":
        sign = 1 if s == "l" else -1
        spec += [
            (f"clavicle_{s}", "spine_e", f"{s}_clavicle", None),
            (f"upperarm_{s}", f"clavicle_{s}", f"{s}_uparm", None),
            (f"lowerarm_{s}", f"upperarm_{s}", f"{s}_lowarm", None),
            (f"twist_{s}", f"lowerarm_{s}", (f"{s}_lowarm", f"{s}_wrist", 0.5), None),
            (f"hand_{s}", f"lowerarm_{s}", f"{s}_wrist", None),
            (f"index_{s}", f"hand_{s}", f"{s}_index1", None),
            (f"middle_{s}", f"hand_{s}", f"{s}_middle1", (f"{s}_middle2", sign)),
            (f"pinky_{s}", f"hand_{s}", f"{s}_pinky1", None),
            (f"thigh_{s}", "pelvis", f"{s}_upleg", None),
            (f"calf_{s}", f"thigh_{s}", f"{s}_lowleg", None),
            (f"foot_{s}", f"calf_{s}", f"{s}_foot", None),
            (f"ball_{s}", f"foot_{s}", f"{s}_ball", None),
        ]
    return spec


def small_mapping() -> Mapping:
    rules = [
        BoneRule("pelvis", "root"),
        BoneRule("spine_a", "c_spine0", ("spine_a", "spine_c"), ("c_spine0", "c_spine1"), "forward"),
        BoneRule("spine_b", "c_spine0", ("spine_a", "spine_c"), ("c_spine0", "c_spine1"), "forward"),
        BoneRule("spine_c", "c_spine1", ("spine_c", "spine_d"), ("c_spine1", "c_spine2"), "forward"),
        BoneRule("spine_d", "c_spine2", ("spine_d", "spine_e"), ("c_spine2", "c_spine3"), "forward"),
        BoneRule("spine_e", "c_spine3", ("spine_e", "neck"), ("c_spine3", "c_neck"), "forward"),
        BoneRule("neck", "c_neck", ("neck", "head"), ("c_neck", "c_head"), "forward"),
        BoneRule("head", "c_head"),
    ]
    for s in "lr":
        elbow = ((f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}"), (f"{s}_uparm", f"{s}_lowarm", f"{s}_wrist"))
        palm = ((f"pinky_{s}", f"index_{s}"), (f"{s}_pinky1", f"{s}_index1"))
        rules += [
            BoneRule(f"clavicle_{s}", f"{s}_clavicle"),
            BoneRule(f"upperarm_{s}", f"{s}_uparm", (f"upperarm_{s}", f"lowerarm_{s}"), (f"{s}_uparm", f"{s}_lowarm"), elbow),
            BoneRule(f"lowerarm_{s}", f"{s}_lowarm", (f"lowerarm_{s}", f"hand_{s}"), (f"{s}_lowarm", f"{s}_wrist"), elbow),
            BoneRule(f"hand_{s}", f"{s}_wrist", (f"hand_{s}", f"middle_{s}"), (f"{s}_wrist", f"{s}_middle1"), palm),
            BoneRule(f"middle_{s}", f"{s}_middle1", (f"middle_{s}", (1.0 if s == "l" else -1.0, 0.0, 0.0)), (f"{s}_middle1", f"{s}_middle2"), palm),
            BoneRule(f"thigh_{s}", f"{s}_upleg", (f"thigh_{s}", f"calf_{s}"), (f"{s}_upleg", f"{s}_lowleg"), "forward"),
            BoneRule(f"calf_{s}", f"{s}_lowleg", (f"calf_{s}", f"foot_{s}"), (f"{s}_lowleg", f"{s}_foot"), "forward"),
            BoneRule(f"foot_{s}", f"{s}_foot", (f"foot_{s}", f"ball_{s}"), (f"{s}_foot", f"{s}_ball"), "left"),
        ]
    return Mapping(
        world_from_source=UNREAL, up=(0.0, 0.0, 1.0), forward=(0.0, 1.0, 0.0), left=(1.0, 0.0, 0.0),
        root="root", pelvis="pelvis", source_root="root", hip=("thigh_l", "l_upleg"),
        spine=(("pelvis", "spine_a", "spine_b", "spine_c", "spine_d", "spine_e", "neck"),
               ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck")),
        rules=tuple(rules),
    )


def metahuman_spec() -> list:
    """The 64 MetaHuman bones Gotha writes, with the MetaHuman hierarchy, placed on MHR joints."""
    spec = [
        ("root", None, None, None),
        ("pelvis", "root", "root", None),
        ("spine_01", "pelvis", "c_spine0", None),
        ("spine_02", "spine_01", ("c_spine0", "c_spine1", 0.5), None),
        ("spine_03", "spine_02", "c_spine1", None),
        ("spine_04", "spine_03", "c_spine2", None),
        ("spine_05", "spine_04", "c_spine3", None),
        ("neck_01", "spine_05", "c_neck", None),
        ("neck_02", "neck_01", ("c_neck", "c_head", 0.5), None),
        ("head", "neck_02", "c_head", None),
    ]
    for s in "lr":
        sign = 1 if s == "l" else -1
        spec += [
            (f"clavicle_{s}", "spine_05", f"{s}_clavicle", None),
            (f"upperarm_{s}", f"clavicle_{s}", f"{s}_uparm", None),
            (f"lowerarm_{s}", f"upperarm_{s}", f"{s}_lowarm", None),
            (f"hand_{s}", f"lowerarm_{s}", f"{s}_wrist", None),
        ]
        for finger in ("pinky", "ring", "middle", "index"):
            metacarpal = f"{s}_pinky0" if finger == "pinky" else (f"{s}_wrist", f"{s}_{finger}1", 0.5)
            spec += [
                (f"{finger}_metacarpal_{s}", f"hand_{s}", metacarpal, None),
                (f"{finger}_01_{s}", f"{finger}_metacarpal_{s}", f"{s}_{finger}1", None),
                (f"{finger}_02_{s}", f"{finger}_01_{s}", f"{s}_{finger}2", None),
                (f"{finger}_03_{s}", f"{finger}_02_{s}", f"{s}_{finger}3", (f"{s}_{finger}_null", sign)),
            ]
        spec += [
            (f"thumb_01_{s}", f"hand_{s}", f"{s}_thumb1", None),
            (f"thumb_02_{s}", f"thumb_01_{s}", f"{s}_thumb2", None),
            (f"thumb_03_{s}", f"thumb_02_{s}", f"{s}_thumb3", (f"{s}_thumb_null", sign)),
            (f"thigh_{s}", "pelvis", f"{s}_upleg", None),
            (f"calf_{s}", f"thigh_{s}", f"{s}_lowleg", None),
            (f"foot_{s}", f"calf_{s}", f"{s}_foot", None),
            (f"ball_{s}", f"foot_{s}", f"{s}_ball", None),
        ]
    return spec


def segment_angles(target: TargetSkeleton, mapping: Mapping, motion, positions: np.ndarray) -> dict[str, float]:
    """The worst angle in degrees, over frames, between each retargeted segment and its source."""
    translations = np.repeat(target.translations[None], len(motion.rotations), axis=0)
    translations[:, target.index(mapping.pelvis)] = motion.pelvis_translation
    _, posed = target.globals(motion.rotations, translations)
    source = np.asarray(positions, dtype=np.float64) @ np.array(mapping.world_from_source).T
    worst = {}
    for name, ((a, b), (x, y)) in mapping.segments().items():
        u = posed[:, target.index(b)] - posed[:, target.index(a)]
        v = source[:, skeleton().index(y)] - source[:, skeleton().index(x)]
        cosine = np.sum(u * v, axis=-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1)
        worst[name] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).max())
    return worst
