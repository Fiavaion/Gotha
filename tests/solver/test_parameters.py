"""The parameter table against the fetched SAM 3D Body code, and its Euler convention against mhr_model.pt.
Both need the files installed (`gotha models fetch sam-3d-body-code mhr-lod1-torchscript`)."""

import re

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gotha import mhr
from gotha.models import ModelStore
from gotha.solver.parameters import BODY, EULER, PROPORTIONS, SINGLES, TRIPLES
from gotha.solver.temporal import smooth_rotations


def _installed(model_id: str) -> ModelStore:
    store = ModelStore()
    if not store.is_installed(model_id):
        pytest.skip(f"{model_id} is not installed")
    return store


def _lists(text: str, name: str) -> list:
    body = re.search(rf"{name} = torch\.LongTensor\(\[(.*?)\]\)", text).group(1)
    groups = re.findall(r"\(([\d, ]+)\)", body)
    return [tuple(int(v) for v in g.split(",")) for g in groups] if groups else [int(v) for v in body.split(",")]


def test_the_table_is_the_fetched_codes_own_layout():
    store = _installed("sam-3d-body-code")
    code = store.verified_path("sam-3d-body-code", "sam_3d_body")
    utils = (code / "models" / "modules" / "mhr_utils.py").read_text(encoding="utf-8")
    head = (code / "models" / "heads" / "mhr_head.py").read_text(encoding="utf-8")
    assert "[global_trans * 10, global_rot, body_pose_params]" in head and "body_pose_params[..., :130]" in head
    reaching = 130  # body-pose entries that reach the model
    triples = [t for t in _lists(utils, "all_param_3dof_rot_idxs") if max(t) < reaching]
    assert [tuple(t) for t in TRIPLES] == [(3, 4, 5)] + [tuple(BODY + i for i in t) for t in triples]
    assert list(SINGLES) == [BODY + i for i in _lists(utils, "all_param_1dof_rot_idxs")]
    lengths = _lists(utils, "all_param_1dof_trans_idxs")
    assert [BODY + i for i in lengths] == list(range(PROPORTIONS.start, BODY + reaching))
    assert PROPORTIONS.stop - (BODY + reaching) == 68  # the scales


@pytest.fixture(scope="module")
def skeleton():
    from gotha.solver.body_model import MhrSkeleton

    return MhrSkeleton(_installed("mhr-lod1-torchscript"), "cpu")


def _locals(state: np.ndarray) -> Rotation:
    parents = mhr.skeleton().parents
    world = Rotation.from_quat(state[:, 3:7])
    return Rotation.concatenate([world[0]] + [world[parents[j]].inv() * world[j] for j in range(1, len(parents))])


def test_each_triple_turns_its_joint_by_the_euler_convention_in_the_joints_own_frame(skeleton):
    procedural = np.array([name.endswith("_proc") for name in mhr.skeleton().names])
    rest = _locals(skeleton(np.zeros((1, 45)), np.zeros((1, 204)))[0])
    rng = np.random.default_rng(1)
    for group in TRIPLES:
        angles = rng.uniform(-1.4, 1.4, 3)
        angles[1] = rng.choice([-1, 1]) * np.radians(89.5)  # beside gimbal lock on the middle axis
        params = np.zeros((1, 204))
        params[0, group] = angles
        turned = _locals(skeleton(np.zeros((1, 45)), params)[0])
        change = (rest.inv() * turned).magnitude()
        joint = np.flatnonzero((change > 1e-3) & ~procedural)[0]  # the first joint the triple moves
        expected = Rotation.from_euler(EULER, angles)
        assert ((rest[joint].inv() * turned[joint]) * expected.inv()).magnitude() < 1e-4, group


def test_angles_round_tripped_through_rotations_give_the_same_skeleton(skeleton):
    rng = np.random.default_rng(2)
    count = 12
    params = np.zeros((count, 204))
    params[:, TRIPLES[:, 0]] = rng.uniform(-np.pi, np.pi, (count, len(TRIPLES)))
    params[:, TRIPLES[:, 2]] = rng.uniform(-np.pi, np.pi, (count, len(TRIPLES)))
    middle = rng.uniform(-np.radians(89.9), np.radians(89.9), (count, len(TRIPLES)))
    middle[::3] = np.sign(middle[::3]) * np.radians(89.9)
    params[:, TRIPLES[:, 1]] = middle
    canonical = params.copy()
    for k in range(count):  # one frame at a time, so the take is too short to filter
        canonical[k, TRIPLES] = smooth_rotations(params[k : k + 1, TRIPLES], 30.0)[0]
    before = skeleton(np.zeros((count, 45)), params)
    after = skeleton(np.zeros((count, 45)), canonical)
    np.testing.assert_allclose(after[..., :3], before[..., :3], atol=1e-4)
    def matrices(state):
        return Rotation.from_quat(state[..., 3:7].reshape(-1, 4)).as_matrix()

    np.testing.assert_allclose(matrices(after), matrices(before), atol=1e-4)
