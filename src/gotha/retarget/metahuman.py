"""The MetaHuman body skeleton as a retarget target (ADR-0004).

Unreal mesh space is left-handed with +Z up; a MetaHuman faces +Y with its left at +X. From
MHR's world (+Y up, +Z forward, +X left) that is a swap of the Y and Z axes.
"""

from gotha.retarget.mapping import BoneRule, Mapping

_FINGERS = ("index", "middle", "ring", "pinky")


def _side(s: str) -> list[BoneRule]:
    """Rules for one side. MetaHuman bones end in _l or _r, MHR joints start with l_ or r_."""
    tip = (1.0, 0.0, 0.0) if s == "l" else (-1.0, 0.0, 0.0)  # MetaHuman bone x runs to the child on the left, from it on the right
    elbow = ((f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}"), (f"{s}_uparm", f"{s}_lowarm", f"{s}_wrist"))
    palm = ((f"pinky_01_{s}", f"index_01_{s}"), (f"{s}_pinky1", f"{s}_index1"))
    rules = [
        # The MHR clavicle starts at the sternum and the MetaHuman one near the spine; matching
        # chords would pull the shoulder back, so the clavicle takes the rotation change only.
        BoneRule(f"clavicle_{s}", f"{s}_clavicle"),
        BoneRule(f"upperarm_{s}", f"{s}_uparm", (f"upperarm_{s}", f"lowerarm_{s}"), (f"{s}_uparm", f"{s}_lowarm"), elbow),
        BoneRule(f"lowerarm_{s}", f"{s}_lowarm", (f"lowerarm_{s}", f"hand_{s}"), (f"{s}_lowarm", f"{s}_wrist"), elbow),
        BoneRule(f"hand_{s}", f"{s}_wrist", (f"hand_{s}", f"middle_01_{s}"), (f"{s}_wrist", f"{s}_middle1"), palm),
        BoneRule(f"thigh_{s}", f"{s}_upleg", (f"thigh_{s}", f"calf_{s}"), (f"{s}_upleg", f"{s}_lowleg"), "forward"),
        BoneRule(f"calf_{s}", f"{s}_lowleg", (f"calf_{s}", f"foot_{s}"), (f"{s}_lowleg", f"{s}_foot"), "forward"),
        BoneRule(f"foot_{s}", f"{s}_subtalar", (f"foot_{s}", f"ball_{s}"), (f"{s}_foot", f"{s}_ball"), "left"),
        BoneRule(f"ball_{s}", f"{s}_ball", (f"foot_{s}", f"ball_{s}"), (f"{s}_foot", f"{s}_ball"), "left"),
        BoneRule(f"pinky_metacarpal_{s}", f"{s}_pinky0", (f"pinky_metacarpal_{s}", f"pinky_01_{s}"), (f"{s}_pinky0", f"{s}_pinky1"), palm),
        BoneRule(f"thumb_01_{s}", f"{s}_thumb1", (f"thumb_01_{s}", f"thumb_02_{s}"), (f"{s}_thumb1", f"{s}_thumb2"), palm),
        BoneRule(f"thumb_02_{s}", f"{s}_thumb2", (f"thumb_02_{s}", f"thumb_03_{s}"), (f"{s}_thumb2", f"{s}_thumb3"), palm),
        BoneRule(f"thumb_03_{s}", f"{s}_thumb3", (f"thumb_03_{s}", tip), (f"{s}_thumb3", f"{s}_thumb_null"), palm),
    ]
    for finger in _FINGERS:
        rules += [
            BoneRule(f"{finger}_01_{s}", f"{s}_{finger}1", (f"{finger}_01_{s}", f"{finger}_02_{s}"), (f"{s}_{finger}1", f"{s}_{finger}2"), palm),
            BoneRule(f"{finger}_02_{s}", f"{s}_{finger}2", (f"{finger}_02_{s}", f"{finger}_03_{s}"), (f"{s}_{finger}2", f"{s}_{finger}3"), palm),
            BoneRule(f"{finger}_03_{s}", f"{s}_{finger}3", (f"{finger}_03_{s}", tip), (f"{s}_{finger}3", f"{s}_{finger}_null"), palm),
        ]
    return rules


METAHUMAN = Mapping(
    world_from_source=((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    up=(0.0, 0.0, 1.0),
    forward=(0.0, 1.0, 0.0),
    left=(1.0, 0.0, 0.0),
    root="root",
    pelvis="pelvis",
    source_root="root",
    hip=("thigh_l", "l_upleg"),
    spine=(
        ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01"),
        ("root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck"),
    ),
    rules=(
        BoneRule("pelvis", "root"),
        BoneRule("spine_01", "c_spine0", ("spine_01", "spine_03"), ("c_spine0", "c_spine1"), "forward"),
        BoneRule("spine_02", "c_spine0", ("spine_01", "spine_03"), ("c_spine0", "c_spine1"), "forward"),
        BoneRule("spine_03", "c_spine1", ("spine_03", "spine_04"), ("c_spine1", "c_spine2"), "forward"),
        BoneRule("spine_04", "c_spine2", ("spine_04", "spine_05"), ("c_spine2", "c_spine3"), "forward"),
        BoneRule("spine_05", "c_spine3", ("spine_05", "neck_01"), ("c_spine3", "c_neck"), "forward"),
        BoneRule("neck_01", "c_neck", ("neck_01", "head"), ("c_neck", "c_head"), "forward"),
        BoneRule("neck_02", "c_neck", ("neck_01", "head"), ("c_neck", "c_head"), "forward"),
        BoneRule("head", "c_head"),
        *_side("l"),
        *_side("r"),
    ),
)

# The bones an exported animation carries: the main chain with the fingers. Twist, corrective
# and bulge bones are left to the character's post-process animation blueprint.
METAHUMAN_BONES = tuple(
    ["root", "pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head"]
    + [
        name for s in "lr" for name in (
            f"clavicle_{s}", f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}",
            f"thigh_{s}", f"calf_{s}", f"foot_{s}", f"ball_{s}",
            f"thumb_01_{s}", f"thumb_02_{s}", f"thumb_03_{s}",
            *(f"{finger}_{part}_{s}" for finger in _FINGERS for part in ("metacarpal", "01", "02", "03")),
        )
    ]
)
