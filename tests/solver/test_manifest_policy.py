"""The real manifest's SAM 3D Body entries against the store and the licence gate."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

from gotha.models import load_manifest

_TOOLS = Path(__file__).resolve().parents[2] / "tools"
_spec = importlib.util.spec_from_file_location("licence_check_for_solver", _TOOLS / "licence_check.py")
licence_check = importlib.util.module_from_spec(_spec)
sys.modules["licence_check_for_solver"] = licence_check
_spec.loader.exec_module(licence_check)


@pytest.fixture
def policy() -> dict:
    return licence_check.load_policy()


def _sam_entry(**file_changes) -> dict:
    item = {"url": "https://example.org/model_config.yaml", "git_sha1": "b" * 40, "path": "model_config.yaml"}
    return {
        "id": "sam-3d-body-vith", "description": "Weights.", "licence": "SAM License",
        "licence_url": "https://example.org/LICENSE", "files": [{**item, **file_changes}],
    }


def test_the_real_manifest_loads_with_the_new_models():
    models = load_manifest()
    assert len(models) == 5 and {"mhr-lod1-torchscript", "sam-3d-body-code", "sam-3d-body-vith"} <= models.keys()
    code = models["sam-3d-body-code"].files[0]
    assert code.is_tree and code.path == "sam_3d_body" and code.member.endswith("/sam_3d_body/")
    assert models["mhr-lod1-torchscript"].files[0].path == "mhr_model.pt"
    weights = models["sam-3d-body-vith"]
    assert weights.hf_access_page == "https://huggingface.co/facebook/sam-3d-body-vith"
    checkpoint, config = weights.file("model.ckpt"), weights.file("model_config.yaml")
    assert checkpoint.lfs_pointer_sha1 and checkpoint.size and not (checkpoint.sha256 or checkpoint.git_sha1)
    assert config.git_sha1 and config.size
    assert all("/resolve/f7f4ba4f67739e297f291639afb7c59041745367/" in f.url for f in weights.files)


def test_a_sam_licensed_entry_needs_its_accepted_line(policy):
    assert licence_check.check_model(_sam_entry(), policy) == []
    without = copy.deepcopy(policy)
    del without["models"]["accepted"]["sam-3d-body-vith"]
    assert any("'SAM License' is not on the allow list" in line for line in licence_check.check_model(_sam_entry(), without))


def test_the_licence_check_accepts_any_of_the_three_pins_and_rejects_none(policy):
    assert licence_check.check_model(_sam_entry(git_sha1=None, sha256="a" * 64), policy) == []
    assert licence_check.check_model(_sam_entry(git_sha1=None, lfs_pointer_sha1="c" * 40), policy) == []
    lines = licence_check.check_model(_sam_entry(git_sha1=None), policy)
    assert any("has no valid sha256, git_sha1 or lfs_pointer_sha1" in line for line in lines)
