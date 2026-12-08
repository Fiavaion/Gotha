import re
from fractions import Fraction

import numpy as np
import pytest
from mhr_motion import build_target, metahuman_spec, pose_set, walk, write_body
from scipy.spatial.transform import Rotation

from gotha.cli import main
from gotha.errors import GothaError
from gotha.export import export_take
from gotha.export.animation import resample_times, unreal_frame_rate
from gotha.export.fbx import KTIME_PER_SECOND, fbx_text, unreal_to_fbx_positions, unreal_to_fbx_quaternions
from gotha.retarget import METAHUMAN_BONES
from gotha.take import Take

NTSC = Fraction(30000, 1001)
MIRROR = np.diag([1.0, -1.0, 1.0])


@pytest.fixture(scope="module")
def metahuman():
    return build_target(metahuman_spec())


def _take(folder, rate, poses, name="walk"):
    take = Take.create(folder, name)
    take.frame_rate = rate
    take.save()
    write_body(take.solve_dir / "body.npz", poses)
    return take


def _setting(text, name):
    return re.search(rf'P: "{name}", [^\n]*,([-\d.]+)\n', text).group(1)


def _models(text):
    return {int(i): name for i, name in re.findall(r'Model: (\d+), "Model::(\w+)", "LimbNode"', text)}


def _curves(text):
    """Each AnimationCurve's key times and values, in file order."""
    blocks = re.findall(r"KeyTime: \*\d+ \{\s*a: ([^\n]*)\s*\}\s*KeyValueFloat: \*\d+ \{\s*a: ([^\n]*)", text)
    return [([int(t) for t in times.split(",")], np.array([float(v) for v in values.split(",")])) for times, values in blocks]


def test_unreal_to_fbx_mirrors_the_y_axis():
    rotations = Rotation.from_quat(np.random.default_rng(3).normal(size=(20, 4)))
    mirrored = Rotation.from_quat(unreal_to_fbx_quaternions(rotations.as_quat())).as_matrix()
    assert np.allclose(mirrored, MIRROR @ rotations.as_matrix() @ MIRROR, atol=1e-12)
    assert np.allclose(unreal_to_fbx_positions(np.array([[1.0, 2.0, 3.0]])), [[1.0, -2.0, 3.0]])


def test_header_bones_parents_and_key_times():
    names, parents = ["root", "pelvis", "spine", "thigh"], [-1, 0, 1, 1]
    frames = 5
    translations = np.zeros((frames, 4, 3))
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (frames, 4, 1))
    text = fbx_text(names, parents, translations, rotations, Fraction(30), {0, 1, 2, 3}, {0, 1})
    expected = {"UpAxis": "2", "UpAxisSign": "1", "FrontAxis": "1", "FrontAxisSign": "-1", "CoordAxis": "0",
                "CoordAxisSign": "1", "UnitScaleFactor": "1", "TimeMode": "6"}
    assert {key: _setting(text, key) for key in expected} == expected
    assert 'P: "RotationOrder", "enum", "", "",0' in text and "PreRotation" not in text and "Pose:" not in text
    models = _models(text)
    assert sorted(models.values()) == sorted(names)
    links = {int(child): int(parent) for child, parent in re.findall(r'C: "OO",(\d+),(\d+)', text) if int(child) in models}
    by_name = {name: i for i, name in models.items()}
    assert links[by_name["root"]] == 0  # the scene root
    assert all(models[links[by_name[name]]] == names[parent] for name, parent in zip(names, parents) if parent >= 0)
    curves = _curves(text)
    assert len(curves) == 3 * (4 + 2)
    assert KTIME_PER_SECOND // 30 == 1539538600
    assert all(times == [i * 1539538600 for i in range(frames)] for times, _ in curves)


def test_euler_channels_stay_continuous_and_convert_back():
    # One bone turning 400 degrees about a tilted axis passes through +-180 on every channel.
    angles = np.radians(np.arange(0, 401, 10))
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    rotations = Rotation.from_rotvec(angles[:, None] * axis).as_quat()[:, None, :]
    text = fbx_text(["root"], [-1], np.zeros((len(angles), 1, 3)), rotations, Fraction(30), {0}, set())
    channels = np.stack([values for _, values in _curves(text)], axis=1)
    assert np.abs(np.diff(channels, axis=0)).max() < 30
    back = Rotation.from_euler("xyz", channels, degrees=True).as_matrix()
    assert np.allclose(MIRROR @ back @ MIRROR, Rotation.from_quat(rotations[:, 0]).as_matrix(), atol=1e-4)


def test_export_writes_one_bone_per_metahuman_bone(tmp_path, metahuman):
    poses = list(pose_set().values())
    take = _take(tmp_path / "t", Fraction(30), poses)
    seen = []
    path = export_take(take, metahuman, progress=seen.append)
    assert path == take.export_dir / "walk.fbx" and seen[-1] == 1.0
    text = path.read_text(encoding="utf-8")
    assert sorted(_models(text).values()) == sorted(METAHUMAN_BONES)
    assert all(len(times) == len(poses) for times, _ in _curves(text))


def test_ntsc_takes_are_resampled_to_the_whole_rate_with_the_same_length(tmp_path, metahuman):
    take = _take(tmp_path / "t", NTSC, walk(60))
    text = export_take(take, metahuman).read_text(encoding="utf-8")
    assert _setting(text, "CustomFrameRate") == "30.0" and _setting(text, "TimeMode") == "6"
    times = _curves(text)[0][0]
    assert times == [i * 1539538600 for i in range(60)]
    assert abs(len(times) / 30 - 60 / NTSC) < 1 / 30
    long = resample_times(1800, NTSC, Fraction(30))
    assert len(long) == 1802 and abs(len(long) / 30 - 1800 / NTSC) < 1 / 30


@pytest.mark.parametrize(("rate", "whole"), [
    (Fraction(24000, 1001), 24), (NTSC, 30), (Fraction(60000, 1001), 60), (Fraction(273, 10), 27),
    (Fraction(24), 24), (Fraction(25), 25), (Fraction(30), 30), (Fraction(50), 50), (Fraction(60), 60),
])
def test_every_rate_goes_to_unreal_as_the_nearest_whole_rate(rate, whole):
    assert unreal_frame_rate(rate) == whole


def test_a_variable_rate_take_is_resampled_to_a_whole_rate_with_the_same_length(tmp_path, metahuman):
    rate = Fraction(273, 10)  # a phone clip's average rate
    take = _take(tmp_path / "t", rate, walk(273))
    text = export_take(take, metahuman).read_text(encoding="utf-8")
    assert _setting(text, "CustomFrameRate") == "27.0"
    frames = len(_curves(text)[0][0])
    assert abs(frames / 27 - 273 / rate) <= 0.5 / 27


def test_a_take_without_a_solve_cannot_be_exported(tmp_path, metahuman):
    take = Take.create(tmp_path / "t", "t")
    take.frame_rate = Fraction(30)
    with pytest.raises(GothaError) as error:
        export_take(take, metahuman)
    assert error.value.code == "solve_missing"


def test_a_solve_that_was_cut_short_cannot_be_exported(tmp_path, metahuman):
    take = _take(tmp_path / "t", Fraction(30), walk(2))
    (take.solve_dir / "body.json").unlink()  # the solver writes the record last
    with pytest.raises(GothaError) as error:
        export_take(take, metahuman)
    assert error.value.code == "solve_missing"


def test_damaged_solve_data_is_refused(tmp_path, metahuman):
    take = _take(tmp_path / "t", Fraction(30), walk(2))
    np.savez(take.solve_dir / "body.npz", joint_rotations=np.zeros((2, 10, 4)), joint_positions=np.zeros((2, 10, 3)))
    with pytest.raises(GothaError) as error:
        export_take(take, metahuman)
    assert error.value.code == "solve_invalid"


@pytest.mark.parametrize("key, value", [
    ("rest_joint_positions", None), ("rest_joint_positions", np.zeros((126, 3), dtype=np.float32)),
    ("rest_joint_rotations", None), ("rest_joint_rotations", np.zeros((127, 4), dtype=np.float32)),
])
def test_a_solve_without_a_valid_rest_pose_is_refused(tmp_path, metahuman, key, value):
    take = _take(tmp_path / "t", Fraction(30), walk(2))
    path = take.solve_dir / "body.npz"
    with np.load(path) as body:
        arrays = {name: body[name] for name in body.files if name != key}
    if value is not None:
        arrays[key] = value
    np.savez(path, **arrays)
    with pytest.raises(GothaError) as error:
        export_take(take, metahuman)
    assert error.value.code == "solve_invalid"


def test_the_write_is_atomic(tmp_path, metahuman, monkeypatch):
    take = _take(tmp_path / "t", Fraction(30), walk(3))
    path = take.export_dir / "walk.fbx"
    path.write_text("previous export", encoding="utf-8")

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("gotha.files.os.replace", fail)
    with pytest.raises(OSError):
        export_take(take, metahuman)
    assert path.read_text(encoding="utf-8") == "previous export"
    assert [p.name for p in take.export_dir.iterdir()] == ["walk.fbx"]


def test_the_export_command_prints_the_file(tmp_path, metahuman, monkeypatch, capsys):
    _take(tmp_path / "t", Fraction(30), walk(3))
    monkeypatch.setattr("gotha.cli.metahuman_skeleton", lambda progress=None: metahuman)
    assert main(["export", str(tmp_path / "t")]) == 0
    assert str(tmp_path / "t" / "export" / "walk.fbx") in capsys.readouterr().out
