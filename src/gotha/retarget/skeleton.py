"""A target skeleton: bone names, parents and rest local transforms, in the target's own space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class TargetSkeleton:
    """Bones in parent-first order. A child's global transform is its parent's global transform
    times its local one: R = R_parent @ R_local, p = p_parent + R_parent @ t_local (unit scale)."""

    names: tuple[str, ...]
    parents: tuple[int, ...]  # -1 for a top bone
    translations: np.ndarray  # (B, 3) rest local translations
    rotations: np.ndarray  # (B, 4) rest local rotations, xyzw

    def __post_init__(self) -> None:
        count = len(self.names)
        if len(set(self.names)) != count:
            raise ValueError("bone names must be unique")
        if len(self.parents) != count or any(not -1 <= p < i for i, p in enumerate(self.parents)):
            raise ValueError("each parent must be -1 or an earlier bone")
        if self.translations.shape != (count, 3) or self.rotations.shape != (count, 4):
            raise ValueError(f"expected ({count}, 3) translations and ({count}, 4) rotations")
        if not (np.all(np.isfinite(self.translations)) and np.allclose(np.linalg.norm(self.rotations, axis=1), 1, atol=1e-4)):
            raise ValueError("rest transforms must be finite, with unit quaternions")

    def index(self, name: str) -> int:
        return self.names.index(name)

    def globals(self, rotations: np.ndarray, translations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Local (..., B, 4) xyzw rotations and (..., B, 3) translations to global (..., B, 3, 3) and (..., B, 3)."""
        local = Rotation.from_quat(rotations.reshape(-1, 4)).as_matrix().reshape(rotations.shape[:-1] + (3, 3))
        matrices = np.empty_like(local)
        positions = np.empty(translations.shape)
        for bone, parent in enumerate(self.parents):
            if parent < 0:
                matrices[..., bone, :, :], positions[..., bone, :] = local[..., bone, :, :], translations[..., bone, :]
            else:
                matrices[..., bone, :, :] = matrices[..., parent, :, :] @ local[..., bone, :, :]
                positions[..., bone, :] = positions[..., parent, :] + np.einsum(
                    "...ij,...j->...i", matrices[..., parent, :, :], translations[..., bone, :])
        return matrices, positions

    def rest_globals(self) -> tuple[np.ndarray, np.ndarray]:
        return self.globals(self.rotations, self.translations)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> TargetSkeleton:
        bones = data["bones"]
        names = tuple(bone["name"] for bone in bones)
        parents = tuple(-1 if bone["parent"] is None else names.index(bone["parent"]) for bone in bones)
        return cls(
            names, parents, np.array([bone["translation"] for bone in bones], dtype=np.float64).reshape(-1, 3),
            np.array([bone["rotation"] for bone in bones], dtype=np.float64).reshape(-1, 4),
        )

    def to_json(self) -> dict[str, Any]:
        return {"bones": [
            {"name": name, "parent": None if parent < 0 else self.names[parent],
             "translation": translation.tolist(), "rotation": rotation.tolist()}
            for name, parent, translation, rotation in zip(self.names, self.parents, self.translations, self.rotations)
        ]}
