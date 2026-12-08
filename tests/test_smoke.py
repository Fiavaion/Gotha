"""The release gate: one clip goes in, the single-camera solve runs, and the exported FBX plays
on a stock MetaHuman in Unreal Engine 5.8.

Set GOTHA_SMOKE_CLIP to a video of one performer (footage is never committed). The models come
from the installed store. Only when they are not all installed and GOTHA_STANDIN names a folder
written by tools/standin_weights.py are its random stand-in weights used: that run exercises the
path, proves nothing about motion, is not a release gate, and says so in one line.
With GOTHA_TEST_UNREAL=1 the FBX is also imported and checked in Unreal.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gotha.export import export_take
from gotha.ingest import import_video
from gotha.keypoints import detect_keypoints
from gotha.models import ModelStore
from gotha.keypoints.detector import MODEL_ID as DETECTOR_MODEL
from gotha.keypoints.pose import MODEL_ID as POSE_MODEL
from gotha.solver import SOLVE_MODELS, solve_take
from gotha.take import Take
from gotha.unreal import metahuman_skeleton

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "unreal_verify"
MODELS = (DETECTOR_MODEL, POSE_MODEL, *SOLVE_MODELS)
VRAM_LIMIT_GB = 7.0  # what an 8 GB card leaves for the solve

pytestmark = pytest.mark.skipif(not os.environ.get("GOTHA_SMOKE_CLIP"), reason="set GOTHA_SMOKE_CLIP to a video of one performer")


def _store(capsys) -> ModelStore:
    """The installed models, else the stand-in weights GOTHA_STANDIN names, announced as such."""
    store = ModelStore()
    if all(store.is_installed(model) for model in MODELS):
        return store
    if not (standin := os.environ.get("GOTHA_STANDIN")):
        pytest.skip("the models are not installed: run `gotha models fetch`")
    folder = Path(standin)
    store = ModelStore(folder / "models", shared=store.root, manifest=folder / "manifest.json")
    if not all(store.is_installed(model) for model in MODELS):
        pytest.skip(f"the models are not installed in {folder} or the models folder")
    with capsys.disabled():
        print("\nSTAND-IN WEIGHTS: this smoke run used RANDOM SAM 3D Body stand-in weights; it is NOT a release gate.")
    return store


def test_a_clip_becomes_an_fbx_that_plays_on_a_metahuman(tmp_path, capsys):
    store = _store(capsys)
    take = Take.create(tmp_path / "smoke", "smoke")
    camera = import_video(take, Path(os.environ["GOTHA_SMOKE_CLIP"]))
    detect_keypoints(take, store)
    solve_take(take, store, vram_limit_gb=VRAM_LIMIT_GB)
    fbx = export_take(take, metahuman_skeleton())

    with np.load(take.solve_dir / "body.npz") as body:
        assert body["joint_rotations"].shape == (camera.frame_count, 127, 4)
        assert np.isfinite(body["joint_positions"]).all()
    metrics = json.loads((take.solve_dir / "body.json").read_text(encoding="utf-8"))["metrics"]
    print(json.dumps(metrics, indent=1))
    assert metrics["frame_count"] == camera.frame_count and metrics["frames_solved"] > 0
    assert metrics["max_memory_reserved"] > 0
    assert fbx == take.export_dir / "smoke.fbx" and fbx.stat().st_size > 0

    if os.environ.get("GOTHA_TEST_UNREAL") != "1":
        return
    expected = tmp_path / "expected.json"
    for script, arguments in (("expected.py", (take.folder, expected)), ("verify.py", (fbx, expected))):
        result = subprocess.run([sys.executable, str(TOOLS / script), *map(str, arguments)], capture_output=True, text=True)
        print(result.stdout)
        assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout
