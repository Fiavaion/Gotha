"""Rebuild src/gotha/mhr/skeleton.npz, and the tests' neutral MHR rest skeleton, from MHR's rig.npz.

rig.npz is in mhr-assets-v1-common.zip on the MHR release (Apache 2.0). Usage:
    python tools/derive_mhr_skeleton.py <rig.npz> src/gotha/mhr/skeleton.npz tests/mhr_neutral_rest.npz
skeleton.npz holds the joint names and parents. The second file holds the zero-pose global rotations
(xyzw) and positions (cm) at neutral scales, which only the tests use: the app takes each performer's
own rest pose from the solve."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation

rig = np.load(sys.argv[1])
names = [str(n) for n in rig["joint_names"]]
parents = rig["joint_parents"].astype(np.int32)
offsets = rig["joint_offsets"].astype(np.float64)
pre = Rotation.from_quat(rig["joint_prerotations"].astype(np.float64))
n = len(names)
rotations = [None] * n
positions = np.zeros((n, 3))
for i in range(n):
    p = parents[i]
    if p < 0:
        rotations[i], positions[i] = pre[i], offsets[i]
    else:
        rotations[i] = rotations[p] * pre[i]
        positions[i] = positions[p] + rotations[p].apply(offsets[i])
quats = np.array([r.as_quat() for r in rotations])
np.savez_compressed(sys.argv[2], names=np.array(names), parents=parents)
np.savez_compressed(sys.argv[3], rotations=quats, positions=positions)
print(n, "joints")
