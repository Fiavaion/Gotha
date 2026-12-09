"""Loading SAM 3D Body's fetched code and checkpoint, without the graphics card."""

import sys

import pytest

from gotha.errors import GothaError
from gotha.solver.sam3d import check_checkpoint, import_verified

MODEL = [
    "backbone.w", "decoder.w", "head_pose.mhr.character_torch.mesh.faces", "head_pose_hand.mhr.blend_shape.base_shape",
    "backbone.norm.num_batches_tracked", "head_pose.hand_pose_comps_ori", "head_pose_hand.hand_pose_comps_ori",
]


def test_a_checkpoint_without_only_the_mhr_buffers_step_counters_and_built_copies_loads():
    check_checkpoint(MODEL, ["backbone.w", "decoder.w"])
    check_checkpoint(MODEL, MODEL)


def test_only_the_two_built_hand_copies_may_be_missing():
    with pytest.raises(GothaError):
        check_checkpoint([*MODEL, "head_pose.hand_pose_comps"], ["backbone.w", "decoder.w"])


@pytest.mark.parametrize("checkpoint", [
    ["backbone.w"],  # a missing weight would stay random
    ["backbone.w", "decoder.weight"],  # a renamed one too
    ["backbone.w", "decoder.w", "extra.w"],  # a weight with no place in the model
])
def test_a_checkpoint_that_does_not_fit_the_model_is_refused(checkpoint):
    with pytest.raises(GothaError) as error:
        check_checkpoint(MODEL, checkpoint)
    assert error.value.code == "model_unsupported"


@pytest.fixture
def code(tmp_path, monkeypatch):
    """A verified-looking package folder `fake_sam3d` with one submodule; sys.modules is restored afterwards."""
    package = tmp_path / "parent" / "fake_sam3d"
    (package / "sub").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (package / "sub" / "later.py").write_text("VALUE = 3\n", encoding="utf-8")
    for name in ("fake_sam3d", "fake_sam3d.sub", "fake_sam3d.sub.later", "roma_stray"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield package
    for name in ("fake_sam3d", "fake_sam3d.sub", "fake_sam3d.sub.later", "roma_stray"):
        sys.modules.pop(name, None)


def test_the_code_is_imported_and_its_folder_taken_off_the_path(code):
    (package,) = import_verified(code, ["fake_sam3d"])
    assert package.__name__ == "fake_sam3d"
    assert str(code.parent) not in sys.path
    from fake_sam3d.sub import later  # submodules still load lazily, through the package

    assert later.VALUE == 3


def test_a_stray_module_beside_the_code_is_refused_and_not_imported(code):
    (code.parent / "roma_stray.py").write_text("raise SystemExit('imported')\n", encoding="utf-8")
    with pytest.raises(GothaError) as error:
        import_verified(code, ["fake_sam3d"])
    assert error.value.code == "model_unsupported"
    assert "fake_sam3d" not in sys.modules and "roma_stray" not in sys.modules
    assert str(code.parent) not in sys.path
