"""The MHR body skeleton: joint names and parents.

`skeleton.npz` is derived from `rig.npz` in the MHR assets (v1.2.2, Apache-2.0, see NOTICE).
The rest pose depends on the performer's scales, so it comes with each solve
(`rest_joint_rotations` and `rest_joint_positions` in `solve/body.npz`).
"""

from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np


@dataclass(frozen=True)
class Skeleton:
    names: tuple[str, ...]
    parents: np.ndarray  # (J,) int, -1 for the top joint

    def index(self, name: str) -> int:
        return self.names.index(name)


@cache
def skeleton() -> Skeleton:
    with resources.files(__package__).joinpath("skeleton.npz").open("rb") as stream, np.load(stream) as data:
        parents = data["parents"].astype(int)
        names = tuple(str(name) for name in data["names"])
    parents.setflags(write=False)  # the result is shared by every caller
    return Skeleton(names, parents)
