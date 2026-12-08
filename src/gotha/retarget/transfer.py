"""MHR motion to a target skeleton's local rotations, by global rotation transfer (ADR-0004).

For a bone b mapped to source joint s, with every rotation in target model space:

    G_b(t) = S_b(t) @ R_s(t) @ C_b,    C_b = R_s(rest)^T @ A_b @ G_b(rest)

R_s(rest) is the joint's rotation in the performer's own rest skeleton, which the solve stores
with the take, because the performer's scales change both its joint positions and some of its
rotations. A_b turns the rest bone so that its chord and secondary vector lie along the
source's in that rest skeleton. From there the bone turns rigidly with its source joint, and
S_b(t), the smallest rotation that does so, swings it so that its chord points along the source
chord in that frame: the direction comes from the solved joint positions and the twist from the
joint's rotation. A source chord need not be rigid with the joint the bone follows (the foot
follows the subtalar joint, but its chord ends past the transverse tarsal joint). S_b is the
identity for a bone whose chord ends at an axis of its own frame, for a bone that shares its
chord with an earlier bone but follows another joint (the toes), and where the source chord has
almost no length. The interior spine bones instead swing so that each one points at the place
the same fraction of the way along the source spine curve, because the two spines have
different joint counts and spacing. The pelvis moves with the source root's motion away from the performer's rest, scaled
by the ratio of the two rest hip heights so the feet stay on the floor. Every other translation,
and every unmapped bone, keeps the target rest pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from gotha.mhr import Skeleton
from gotha.retarget.mapping import BoneRule, Mapping, Points
from gotha.retarget.skeleton import TargetSkeleton


@dataclass(frozen=True)
class TargetMotion:
    rotations: np.ndarray  # (T, B, 4) local xyzw for every target bone
    pelvis_translation: np.ndarray  # (T, 3) local translation of the pelvis bone


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _matrices(quaternions: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quaternions.reshape(-1, 4)).as_matrix().reshape(quaternions.shape[:-1] + (3, 3))


def _frame(primary: np.ndarray, secondary: np.ndarray, bone: str) -> np.ndarray:
    first = _unit(primary)
    second = secondary - (secondary @ first) * first
    if np.linalg.norm(second) < 1e-6 * np.linalg.norm(secondary):
        raise ValueError(f"{bone}: the secondary vector is parallel to the chord")
    second = _unit(second)
    return np.column_stack([first, second, np.cross(first, second)])


def _points_vector(points: Points, position) -> np.ndarray:
    if len(points) == 2:
        return position(points[1]) - position(points[0])
    a, b, c = (position(name) for name in points)
    return np.cross(b - a, c - b)


def _alignment(rule: BoneRule, mapping: Mapping, target: TargetSkeleton, rest_R, rest_p, source: Skeleton, source_rest_p) -> np.ndarray:
    if rule.chord is None:
        return np.eye(3)
    def target_at(name: str) -> np.ndarray:
        return rest_p[target.index(name)]

    def source_at(name: str) -> np.ndarray:
        return source_rest_p[source.index(name)]

    start, end = rule.chord
    target_chord = target_at(end) - target_at(start) if isinstance(end, str) else rest_R[target.index(start)] @ np.array(end)
    source_chord = source_at(rule.source_chord[1]) - source_at(rule.source_chord[0])
    if isinstance(rule.secondary, str):
        target_secondary = source_secondary = np.array(getattr(mapping, rule.secondary))
    else:
        target_secondary = _points_vector(rule.secondary[0], target_at)
        source_secondary = _points_vector(rule.secondary[1], source_at)
    return _frame(source_chord, source_secondary, rule.bone) @ _frame(target_chord, target_secondary, rule.bone).T


def _along(curve: np.ndarray, fraction: float) -> np.ndarray:
    """The point at `fraction` of the arc length of each frame's polyline: (T, N, 3) to (T, 3)."""
    lengths = np.linalg.norm(np.diff(curve, axis=1), axis=-1)
    cumulative = np.concatenate([np.zeros((len(curve), 1)), np.cumsum(lengths, axis=1)], axis=1)
    cumulative /= cumulative[:, -1:]
    k = np.clip((cumulative <= fraction).sum(axis=1) - 1, 0, curve.shape[1] - 2)
    frames = np.arange(len(curve))
    weight = (fraction - cumulative[frames, k]) / (cumulative[frames, k + 1] - cumulative[frames, k])
    return curve[frames, k] + weight[:, None] * (curve[frames, k + 1] - curve[frames, k])


def _swing(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The smallest rotations taking each u onto each v: (T, 3) twice to (T, 3, 3)."""
    u, v = _unit(u), _unit(v)
    axis = np.cross(u, v)
    sine = np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = np.arctan2(sine, np.sum(u * v, axis=-1, keepdims=True))
    rotvec = np.where(sine > 1e-12, axis / np.maximum(sine, 1e-12) * angle, 0.0)
    return Rotation.from_rotvec(rotvec).as_matrix()


def retarget(
    target: TargetSkeleton, mapping: Mapping, source: Skeleton, rest_rotations: np.ndarray, rest_positions: np.ndarray,
    rotations: np.ndarray, positions: np.ndarray,
) -> TargetMotion:
    """Source global rotations (T, J, 4) xyzw and positions (T, J, 3), in the source world, to the
    target's local rotations and pelvis translation, in the target's own space. `rest_rotations`
    (J, 4) and `rest_positions` (J, 3) are the performer's rest skeleton standing on the floor
    (y = 0 in the source world), in the same world as `positions`."""
    joints = len(source.names)
    if rotations.ndim != 3 or rotations.shape[1:] != (joints, 4) or positions.shape != rotations.shape[:2] + (3,) or not len(rotations):
        raise ValueError(f"expected rotations (T, {joints}, 4) and positions (T, {joints}, 3) with T >= 1")
    if np.shape(rest_rotations) != (joints, 4) or np.shape(rest_positions) != (joints, 3):
        raise ValueError(f"expected rest rotations ({joints}, 4) and positions ({joints}, 3)")
    frames = len(rotations)
    world = np.array(mapping.world_from_source)
    source_R = world @ _matrices(np.asarray(rotations, dtype=np.float64)) @ world.T
    source_p = np.asarray(positions, dtype=np.float64) @ world.T
    source_rest_R = world @ _matrices(np.asarray(rest_rotations, dtype=np.float64)) @ world.T
    source_rest_p = np.asarray(rest_positions, dtype=np.float64) @ world.T
    rest_R, rest_p = target.rest_globals()
    rest_local_R = _matrices(target.rotations)

    offsets = {}
    for rule in mapping.rules:
        bone = target.index(rule.bone)
        joint = source.index(rule.joint)
        align = _alignment(rule, mapping, target, rest_R, rest_p, source, source_rest_p)
        offsets[bone] = joint, source_rest_R[joint].T @ align @ rest_R[bone]

    up = np.array(mapping.up)
    hip_bone, hip_joint = mapping.hip
    scale = (rest_p[target.index(hip_bone)] @ up) / (source_rest_p[source.index(hip_joint)] @ up)
    pelvis = target.index(mapping.pelvis)
    root = source.index(mapping.source_root)
    pelvis_world = rest_p[pelvis] + scale * (source_p[:, root] - source_rest_p[root])

    chain = [target.index(name) for name in mapping.spine[0]]
    source_chain = [source.index(name) for name in mapping.spine[1]]
    lengths = np.linalg.norm(np.diff(rest_p[chain], axis=0), axis=1)
    fractions = np.concatenate([[0.0], np.cumsum(lengths)]) / lengths.sum()
    spine_scale = lengths.sum() / np.linalg.norm(np.diff(source_rest_p[source_chain], axis=0), axis=1).sum()
    curve = source_p[:, source_chain]
    bent = set(mapping.spine[0][1:-1])
    followers = {}  # chord -> the joint of the first bone with that chord
    chords = {}  # bone -> (its chord's direction in its own frame, the source chord, which of its frames to swing)
    for rule in mapping.rules:
        if rule.chord is None or not isinstance(rule.chord[1], str) or rule.bone in bent:
            continue
        if followers.setdefault(rule.chord, rule.joint) != rule.joint:
            continue
        bone = target.index(rule.bone)
        start, end = (source.index(name) for name in rule.source_chord)
        source_chord = source_p[:, end] - source_p[:, start]
        rest_length = np.linalg.norm(source_rest_p[end] - source_rest_p[start])
        chords[bone] = (
            _unit(rest_R[bone].T @ (rest_p[target.index(rule.chord[1])] - rest_p[target.index(rule.chord[0])])),
            source_chord, np.linalg.norm(source_chord, axis=-1) > 1e-3 * rest_length,
        )
    aims = {}  # bone -> (its direction to the next spine bone in its own frame, where that bone should be, from the pelvis)
    for k in range(1, len(chain) - 1):
        bone, child = chain[k], chain[k + 1]
        aims[bone] = (
            _unit(rest_R[bone].T @ (rest_p[child] - rest_p[bone])),
            spine_scale * (_along(curve, fractions[k + 1]) - curve[:, 0]),
        )

    bones = len(target.names)
    global_R = np.empty((frames, bones, 3, 3))
    global_p = np.empty((frames, bones, 3))
    local_R = np.empty((frames, bones, 3, 3))
    pelvis_translation = None
    for bone, parent in enumerate(target.parents):
        parent_R = global_R[:, parent] if parent >= 0 else np.eye(3)
        parent_p = global_p[:, parent] if parent >= 0 else np.zeros(3)
        if bone == pelvis:
            global_p[:, bone] = pelvis_world
            pelvis_translation = np.einsum("...ji,...j->...i", parent_R, pelvis_world - parent_p)
        else:
            global_p[:, bone] = parent_p + parent_R @ target.translations[bone]
        if bone in offsets:
            joint, offset = offsets[bone]
            global_R[:, bone] = source_R[:, joint] @ offset
            if bone in chords:
                direction, chord, long_enough = chords[bone]
                swing = _swing(global_R[long_enough, bone] @ direction, chord[long_enough])
                global_R[long_enough, bone] = swing @ global_R[long_enough, bone]
            if bone in aims:
                direction, point = aims[bone]
                swing = _swing(global_R[:, bone] @ direction, global_p[:, pelvis] + point - global_p[:, bone])
                global_R[:, bone] = swing @ global_R[:, bone]
            local_R[:, bone] = np.swapaxes(parent_R, -1, -2) @ global_R[:, bone]
        else:
            local_R[:, bone] = rest_local_R[bone]
            global_R[:, bone] = parent_R @ rest_local_R[bone]
    quaternions = Rotation.from_matrix(local_R.reshape(-1, 3, 3)).as_quat().reshape(frames, bones, 4)
    return TargetMotion(quaternions, pelvis_translation)
