"""A solved skeleton animation in the app's 3D convention (ADR-0003)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SkeletonAnimation:
    """Joint positions per frame: world space, right-handed, +Y up, +Z forward, centimetres."""

    joint_names: tuple[str, ...]
    parents: np.ndarray
    positions: np.ndarray
    fps: float

    def __post_init__(self) -> None:
        joints = len(self.joint_names)
        if self.parents.shape != (joints,):
            raise ValueError(f"parents must have shape ({joints},), got {self.parents.shape}")
        if self.positions.ndim != 3 or self.positions.shape[1:] != (joints, 3):
            raise ValueError(
                f"positions must have shape (T, {joints}, 3), got {self.positions.shape}"
            )
        if self.positions.shape[0] == 0:
            raise ValueError("positions must hold at least one frame")
        if not np.all((self.parents >= -1) & (self.parents < joints)):
            raise ValueError("parents must be -1 or a joint index")
        if self.fps <= 0:
            raise ValueError("fps must be positive")

    @property
    def frame_count(self) -> int:
        return self.positions.shape[0]
