"""ASCII FBX 7.4 skeletal animation, written without an SDK (ADR-0004).

Input is in Unreal's convention (left-handed, +Z up, centimetres): per bone a parent and, per
frame, a local translation and an xyzw quaternion as Unreal stores bone locals. The file
declares a right-handed, +Z up, front -Y axis system in centimetres, so Unreal's importer
converts nothing; the writer mirrors the Y axis itself, positions (x, y, z) -> (x, -y, z) and
quaternions (x, y, z, w) -> (-x, y, -z, w). Rotations are written as XYZ Euler degrees with
R = Rz @ Ry @ Rx, each channel kept continuous from frame to frame, with no pre-rotation and no
bind pose.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

KTIME_PER_SECOND = 46186158000
STACK = "Take 001"
# FBX FbxTime::EMode values for whole frame rates; anything else is written as custom (14).
_TIME_MODES = {120: 1, 100: 2, 60: 3, 50: 4, 48: 5, 30: 6, 25: 10, 24: 11, 1000: 12, 96: 15, 72: 16}


def unreal_to_fbx_positions(positions: np.ndarray) -> np.ndarray:
    return np.asarray(positions, dtype=np.float64) * np.array([1.0, -1.0, 1.0])


def unreal_to_fbx_quaternions(quaternions: np.ndarray) -> np.ndarray:
    return np.asarray(quaternions, dtype=np.float64) * np.array([-1.0, 1.0, -1.0, 1.0])


def euler_xyz_degrees(quaternions: np.ndarray) -> np.ndarray:
    """(F, B, 4) xyzw to (F, B, 3) Euler XYZ degrees, choosing per frame the equivalent angles
    nearest the previous frame's, so no channel jumps by 360 degrees."""
    frames, bones = quaternions.shape[:2]
    raw = Rotation.from_quat(quaternions.reshape(-1, 4)).as_euler("xyz", degrees=True).reshape(frames, bones, 3)
    angles = raw.copy()
    for i in range(1, frames):
        previous = angles[i - 1]
        a = raw[i]
        candidates = [
            c + 360.0 * np.round((previous - c) / 360.0)
            for c in (a, np.stack([a[:, 0] + 180.0, 180.0 - a[:, 1], a[:, 2] + 180.0], axis=1))
        ]
        nearer = np.abs(candidates[1] - previous).sum(axis=1) < np.abs(candidates[0] - previous).sum(axis=1)
        angles[i] = np.where(nearer[:, None], candidates[1], candidates[0])
    return angles


def key_times(frames: int, fps: Fraction) -> list[int]:
    return [round(KTIME_PER_SECOND * i / fps) for i in range(frames)]


def _numbers(values) -> str:
    return ",".join(repr(float(value)) for value in values)


def fbx_text(
    names: Sequence[str], parents: Sequence[int], translations: np.ndarray, rotations: np.ndarray, fps: Fraction,
    keyed_rotations: Collection[int], keyed_translations: Collection[int],
) -> str:
    """translations (F, B, 3) and rotations (F, B, 4) in Unreal's convention. Keyed bones get a
    curve per channel; the others keep their first-frame value."""
    frames, bones = translations.shape[:2]
    fps = Fraction(fps)
    times = key_times(frames, fps)
    stop = times[-1]
    mode = _TIME_MODES.get(int(fps), 14) if fps.denominator == 1 else 14
    position = unreal_to_fbx_positions(translations)
    euler = euler_xyz_degrees(unreal_to_fbx_quaternions(rotations))

    ids = iter(range(1_000_000, 10_000_000_000))
    model_ids = [next(ids) for _ in range(bones)]
    attribute_ids = [next(ids) for _ in range(bones)]
    stack_id, layer_id = next(ids), next(ids)
    curve_nodes = [
        (next(ids), bone, "T", position[:, bone]) for bone in range(bones) if bone in keyed_translations
    ] + [
        (next(ids), bone, "R", euler[:, bone]) for bone in range(bones) if bone in keyed_rotations
    ]

    lines = [
        "; FBX 7.4.0 project file",
        "; Written by Gotha",
        "FBXHeaderExtension:  {",
        "\tFBXHeaderVersion: 1003",
        "\tFBXVersion: 7400",
        '\tCreator: "Gotha"',
        "}",
        "GlobalSettings:  {",
        "\tVersion: 1000",
        "\tProperties70:  {",
    ]
    for key, value in (("UpAxis", 2), ("UpAxisSign", 1), ("FrontAxis", 1), ("FrontAxisSign", -1), ("CoordAxis", 0),
                       ("CoordAxisSign", 1), ("OriginalUpAxis", 2), ("OriginalUpAxisSign", 1)):
        lines.append(f'\t\tP: "{key}", "int", "Integer", "",{value}')
    lines += [
        '\t\tP: "UnitScaleFactor", "double", "Number", "",1',
        '\t\tP: "OriginalUnitScaleFactor", "double", "Number", "",1',
        f'\t\tP: "TimeMode", "enum", "", "",{mode}',
        '\t\tP: "TimeSpanStart", "KTime", "Time", "",0',
        f'\t\tP: "TimeSpanStop", "KTime", "Time", "",{stop}',
        f'\t\tP: "CustomFrameRate", "double", "Number", "",{float(fps)!r}',
        "\t}",
        "}",
        "Definitions:  {",
        "\tVersion: 100",
        f"\tCount: {1 + 2 * bones + 2 + 4 * len(curve_nodes)}",
    ]
    for kind, count in (("GlobalSettings", 1), ("Model", bones), ("NodeAttribute", bones), ("AnimationStack", 1),
                        ("AnimationLayer", 1), ("AnimationCurveNode", len(curve_nodes)),
                        ("AnimationCurve", 3 * len(curve_nodes))):
        lines += [f'\tObjectType: "{kind}" {{', f"\t\tCount: {count}", "\t}"]
    lines += ["}", "Objects:  {"]
    for bone in range(bones):
        lines += [
            f'\tNodeAttribute: {attribute_ids[bone]}, "NodeAttribute::{names[bone]}", "LimbNode" {{',
            '\t\tTypeFlags: "Skeleton"',
            "\t}",
        ]
    for bone in range(bones):
        lines += [
            f'\tModel: {model_ids[bone]}, "Model::{names[bone]}", "LimbNode" {{',
            "\t\tVersion: 232",
            "\t\tProperties70:  {",
            '\t\t\tP: "RotationOrder", "enum", "", "",0',
            '\t\t\tP: "InheritType", "enum", "", "",1',
            f'\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",{_numbers(position[0, bone])}',
            f'\t\t\tP: "Lcl Rotation", "Lcl Rotation", "", "A",{_numbers(euler[0, bone])}',
            '\t\t\tP: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1',
            "\t\t}",
            "\t\tShading: Y",
            '\t\tCulling: "CullingOff"',
            "\t}",
        ]
    lines += [
        f'\tAnimationStack: {stack_id}, "AnimStack::{STACK}", "" {{',
        "\t\tProperties70:  {",
        f'\t\t\tP: "LocalStop", "KTime", "Time", "",{stop}',
        f'\t\t\tP: "ReferenceStop", "KTime", "Time", "",{stop}',
        "\t\t}",
        "\t}",
        f'\tAnimationLayer: {layer_id}, "AnimLayer::BaseLayer", "" {{',
        "\t}",
    ]
    curves = []  # (curve id, curve node id, axis)
    key_time_text = ",".join(str(time) for time in times)
    for node_id, _, kind, values in curve_nodes:
        lines += [f'\tAnimationCurveNode: {node_id}, "AnimCurveNode::{kind}", "" {{', "\t\tProperties70:  {"]
        lines += [f'\t\t\tP: "d|{axis}", "Number", "", "A",{float(value)!r}' for axis, value in zip("XYZ", values[0])]
        lines += ["\t\t}", "\t}"]
        for axis in range(3):
            curve_id = next(ids)
            curves.append((curve_id, node_id, "XYZ"[axis]))
            lines += [
                f'\tAnimationCurve: {curve_id}, "AnimCurve::", "" {{',
                f"\t\tDefault: {float(values[0, axis])!r}",
                "\t\tKeyVer: 4009",
                f"\t\tKeyTime: *{frames} {{",
                "\t\t\ta: " + key_time_text,
                "\t\t}",
                f"\t\tKeyValueFloat: *{frames} {{",
                "\t\t\ta: " + ",".join(f"{value:.9g}" for value in values[:, axis]),
                "\t\t}",
                "\t\tKeyAttrFlags: *1 {",
                "\t\t\ta: 8452",  # linear interpolation, auto tangents
                "\t\t}",
                "\t\tKeyAttrDataFloat: *4 {",
                "\t\t\ta: 0,0,218434821,0",
                "\t\t}",
                "\t\tKeyAttrRefCount: *1 {",
                f"\t\t\ta: {frames}",
                "\t\t}",
                "\t}",
            ]
    lines += ["}", "Connections:  {"]
    for bone, parent in enumerate(parents):
        lines.append(f'\tC: "OO",{model_ids[bone]},{0 if parent < 0 else model_ids[parent]}')
        lines.append(f'\tC: "OO",{attribute_ids[bone]},{model_ids[bone]}')
    lines.append(f'\tC: "OO",{layer_id},{stack_id}')
    for node_id, bone, kind, _ in curve_nodes:
        lines.append(f'\tC: "OO",{node_id},{layer_id}')
        lines.append(f'\tC: "OP",{node_id},{model_ids[bone]}, "Lcl {"Translation" if kind == "T" else "Rotation"}"')
    lines += [f'\tC: "OP",{curve_id},{node_id}, "d|{axis}"' for curve_id, node_id, axis in curves]
    lines += [
        "}",
        "Takes:  {",
        f'\tCurrent: "{STACK}"',
        f'\tTake: "{STACK}" {{',
        f"\t\tLocalTime: 0,{stop}",
        f"\t\tReferenceTime: 0,{stop}",
        "\t}",
        "}",
    ]
    return "\n".join(lines) + "\n"


def write_fbx(path: Path, text: str) -> None:
    """Write `text` to `path` through a temporary file, so a reader never sees half a file."""
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
