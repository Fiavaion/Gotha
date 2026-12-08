"""The real backend on the GPU, with the stand-in checkpoint (random weights in the release layout).

Generate it with `uv run python .scratch/sam3d-standin/make_standin.py`, after `gotha models fetch
mhr-lod1-torchscript sam-3d-body-code`. With the released weights, point STANDIN at a manifest that lists them.
"""

import contextlib
import io
from pathlib import Path

import numpy as np
import pytest
import torch

from gotha.models import ModelStore

STANDIN = Path(__file__).resolve().parents[2] / ".scratch" / "sam3d-standin"

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA graphics card"),
    pytest.mark.skipif(not (STANDIN / "manifest.json").is_file(), reason=f"no stand-in checkpoint in {STANDIN}"),
]


@pytest.fixture(scope="module")
def store():
    store = ModelStore(STANDIN / "models", shared=ModelStore().root, manifest=STANDIN / "manifest.json")
    if not all(store.is_installed(m) for m in ("sam-3d-body-vith", "sam-3d-body-code", "mhr-lod1-torchscript")):
        pytest.skip("the stand-in, the SAM 3D Body code or MHR is not installed")
    return store


@pytest.fixture(scope="module")
def backend(store):
    from gotha.solver.sam3d import Sam3dBody

    return Sam3dBody(store)


@pytest.fixture(scope="module")
def frame():
    image = np.random.default_rng(3).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    return image, np.array([760.0, 120.0, 1160.0, 1000.0], dtype=np.float32)


def test_the_backend_builds_and_infer_returns_the_mhr_inputs(backend, frame, capsys):
    prediction = backend.infer(*frame)
    assert prediction.shape_params.shape == (45,)
    assert prediction.model_params.shape == (204,)
    assert prediction.camera_translation.shape == (3,)
    np.testing.assert_allclose(prediction.focal_length, np.hypot(1920, 1080), rtol=1e-5)
    assert np.isfinite(prediction.model_params).all()
    assert backend.precision in {"fp32", "fp16", "bf16"}
    assert capsys.readouterr().out == ""


def test_rerunning_mhr_on_the_output_reproduces_the_estimator_joints(backend, store, frame):
    from gotha.solver.body_model import MhrSkeleton

    with contextlib.redirect_stdout(io.StringIO()):
        person = backend.estimator.process_one_image(frame[0], bboxes=frame[1][None], inference_type="full")[0]
    skeleton = MhrSkeleton(store, "cuda")(person["shape_params"][None], person["mhr_model_params"][None])
    joints = skeleton[0, :, :3] / 100.0 * np.array([1.0, -1.0, -1.0])  # cm in MHR's frame -> m in the camera frame
    np.testing.assert_allclose(joints, person["pred_joint_coords"], atol=1e-5)
