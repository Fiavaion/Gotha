"""The MHR body skeleton: joint names, parents and the zero pose.

`skeleton.npz` is derived from `rig.npz` in the MHR assets (v1.2.2, Apache-2.0, see NOTICE):
the zero pose is forward kinematics of the rig's joint offsets and pre-rotations.
Rotations are global xyzw quaternions and positions are global centimetres, in MHR's own
world convention (right-handed, +Y up, +Z forward), which is the app's (ADR-0003).
MHR's zero pose is an A-pose.
"""

from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np


@dataclass(frozen=True)
class Skeleton:
    names: tuple[str, ...]
    parents: np.ndarray  # (J,) int, -1 for the top joint
    rotations: np.ndarray  # (J, 4) global xyzw
    positions: np.ndarray  # (J, 3) global centimetres

    def index(self, name: str) -> int:
        return self.names.index(name)


@cache
def skeleton() -> Skeleton:
    with resources.files(__package__).joinpath("skeleton.npz").open("rb") as stream, np.load(stream) as data:
        arrays = data["parents"].astype(int), data["rotations"].astype(np.float64), data["positions"].astype(np.float64)
        names = tuple(str(name) for name in data["names"])
    for array in arrays:
        array.setflags(write=False)  # the result is shared by every caller
    return Skeleton(names, *arrays)
