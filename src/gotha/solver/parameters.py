"""The layout of MHR's 204 model parameters, as SAM 3D Body fills them.

Source: the fetched SAM 3D Body code at commit b5c765a0d89d789985e186d396315e7590887b94.
`sam_3d_body/models/heads/mhr_head.py` builds the vector as [global translation (3), global rotation (3),
body pose[:130], scales (68)]; `sam_3d_body/models/modules/mhr_utils.py` lists which body-pose entries are
3-DoF rotations (`all_param_3dof_rot_idxs`), 1-DoF angles (`all_param_1dof_rot_idxs`) and bone lengths
(`all_param_1dof_trans_idxs`), indices into the body pose, so 6 is added here. Its last triple, the jaw
(130, 131, 132), falls outside the 130 entries that reach the model. tests/solver/test_parameters.py checks
this table against the fetched code.
"""

import numpy as np

BODY = 6  # where the body pose starts
# Each 3-DoF rotation as (x, y, z) Euler angles. MHR turns the joint by Rotation.from_euler(EULER, (x, y, z))
# in its own rest frame; tests/solver/test_parameters.py shows this on mhr_model.pt.
EULER = "xyz"
_BODY_TRIPLES = (
    (0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23), (24, 25, 26), (27, 28, 29),
    (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55), (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82),
    (88, 72, 76), (91, 92, 93), (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103),
)
_BODY_SINGLES = (
    1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 61, 62, 63, 67,
    68, 74, 75, 77, 78, 80, 81, 83, 84, 89, 90, 94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119,
    120, 121, 122, 123,
)
TRIPLES = np.array([(3, 4, 5)] + [tuple(BODY + i for i in triple) for triple in _BODY_TRIPLES])  # (23, 3)
SINGLES = np.array([BODY + i for i in _BODY_SINGLES])  # 1-DoF angles, radians
# The performer's proportions, one set per take: the six bone lengths (`all_param_1dof_trans_idxs`
# 124..129 of the body pose) and the 68 scales.
PROPORTIONS = slice(130, 204)
