"""How a target skeleton follows the MHR skeleton, as data."""

from __future__ import annotations

from dataclasses import dataclass

Vector = tuple[float, float, float]
# Named points: two give the vector from the first to the second, three the normal of their
# plane, cross(b - a, c - b).
Points = tuple[str, ...]


@dataclass(frozen=True)
class BoneRule:
    """Target `bone` takes the world rotation of source `joint` through a fixed alignment.

    With a chord, the alignment turns the rest bone so that its chord and secondary vector
    match the source's in the performer's rest skeleton; the chord's end is a target bone, or an axis of
    the bone's own frame for a bone with no child. Without a chord, the bone takes the source's
    rotation change from the performer's rest pose only. A secondary is "forward" or "left" (the mapping's
    directions), or a pair of target and source points.
    """

    bone: str
    joint: str
    chord: tuple[str, str | Vector] | None = None
    source_chord: tuple[str, str] | None = None
    secondary: str | tuple[Points, Points] | None = None

    def __post_init__(self) -> None:
        if not (self.chord is None) == (self.source_chord is None) == (self.secondary is None):
            raise ValueError(f"{self.bone}: chord, source chord and secondary go together")


@dataclass(frozen=True)
class Mapping:
    world_from_source: tuple[Vector, Vector, Vector]  # source world to target model space
    up: Vector  # target model space
    forward: Vector  # the character's forward, target model space
    left: Vector  # the character's left, target model space
    root: str  # kept at rest
    pelvis: str  # the only bone given a translation
    source_root: str  # its motion moves the pelvis
    hip: tuple[str, str]  # target bone and source joint whose rest heights (target, performer) scale that motion
    spine: tuple[tuple[str, ...], tuple[str, ...]]  # target chain and source chain, pelvis to neck
    rules: tuple[BoneRule, ...]

    def __post_init__(self) -> None:
        mapped = {rule.bone for rule in self.rules}
        if missing := [bone for bone in self.spine[0][1:-1] if bone not in mapped]:
            raise ValueError(f"spine bones without a rule: {missing}")

    def segments(self) -> dict[str, tuple[tuple[str, str], tuple[str, str]]]:
        """Target and source segments whose directions the retarget makes equal, keyed by the
        target segment's first bone, plus the whole spine."""
        bent = set(self.spine[0][1:-1])  # these follow the spine curve, not their own chord
        found: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}
        for rule in self.rules:
            if rule.chord and isinstance(rule.chord[1], str) and rule.bone not in bent:
                found.setdefault(rule.chord[0], (rule.chord, rule.source_chord))
        found["spine"] = ((self.spine[0][0], self.spine[0][-1]), (self.spine[1][0], self.spine[1][-1]))
        return found
