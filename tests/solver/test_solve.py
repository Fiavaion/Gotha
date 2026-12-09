import json
import subprocess
from fractions import Fraction

import numpy as np
import pytest

from gotha.errors import GothaError
from gotha.models import ModelStore
from gotha.solver import solve_take
from gotha.solver.sam3d import Prediction
from gotha.solver.world import SOLE_HEIGHT
from gotha.take import Camera, Take

FRAMES = 30
MISSING = [0, 12, 13]


class FakeBackend:
    model_ids = ("sam-3d-body-code",)
    precision = "fp32"
    hands = True

    def __init__(self):
        self.frames = []

    def infer(self, frame_rgb, box):
        assert frame_rgb.shape == (180, 320, 3) and box.shape == (4,)
        self.frames.append(frame_rgb)
        index = len(self.frames)
        params = np.zeros(204, dtype=np.float32)
        params[6] = 0.01 * index
        params[130] = 0.02 * index  # a bone length that the estimator gets slightly different in every frame
        params[136:] = 1.0
        return Prediction(
            np.full(45, 0.5, dtype=np.float32), params,
            np.array([0.1 * index, 0.0, 3.0], dtype=np.float32), 367.2,
        )


def fake_skeleton(shape, params):
    state = np.zeros((len(params), 127, 8))
    state[:, 1:, 1] = np.linspace(90.0, 2.0, 126) * (1.0 + params[:, 130:131]) + params[:, 6:7]  # 130 stretches it
    state[:, 1:, 0] = 4.0 * shape[:, :1] + params[:, 136:137]  # so the rest skeleton shows its shape and scales
    state[:, :, 6] = 1.0
    return state


@pytest.fixture
def take(tmp_path, ffmpeg):
    take = Take.create(tmp_path / "take", "t")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate=25:duration={FRAMES / 25}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(take.video_dir / "cam01.mp4")],
        check=True,
    )
    take.frame_rate = Fraction(25)
    take.cameras.append(Camera("cam01", "video/cam01.source.mp4", "video/cam01.mp4", "clip.mp4", "0" * 64, {}, 320, 180, FRAMES))
    take.save()
    boxes = np.tile(np.array([100.0, 20.0, 220.0, 170.0], dtype=np.float32), (FRAMES, 1))
    boxes[MISSING] = np.nan
    scores = np.where(np.isfinite(boxes[:, 0]), 0.9, 0.0).astype(np.float32)
    np.savez(take.keypoints2d_dir / "cam01.npz", boxes=boxes, box_scores=scores)
    return take


@pytest.fixture
def store(tmp_path):
    return ModelStore(tmp_path / "models")


def test_the_solve_writes_the_arrays_and_the_record(take, store):
    backend = FakeBackend()
    fractions = []
    solve_take(take, store, progress=fractions.append, backend=backend, skeleton=fake_skeleton)
    assert len(backend.frames) == FRAMES - len(MISSING)
    assert fractions[-1] == 1.0
    with np.load(take.solve_dir / "body.npz") as body:
        shapes = {key: body[key].shape for key in body.files}
        assert shapes == {
            "joint_rotations": (FRAMES, 127, 4), "joint_positions": (FRAMES, 127, 3), "rest_joint_rotations": (127, 4),
            "rest_joint_positions": (127, 3),
            "model_params": (FRAMES, 204),
            "raw_model_params": (FRAMES, 204), "shape_params": (45,), "camera_translation": (FRAMES, 3),
            "focal_length": (),
        }
        assert all(body[key].dtype == np.float32 for key in body.files)
        assert np.isfinite(body["model_params"]).all() and np.isfinite(body["joint_positions"]).all()
        assert np.isnan(body["raw_model_params"][MISSING]).all()
        np.testing.assert_allclose(body["model_params"][12, 6], (body["model_params"][11, 6] + body["model_params"][14, 6]) / 2, atol=2e-3)
        np.testing.assert_array_equal(body["joint_rotations"][..., 3], 1.0)
        assert float(body["focal_length"]) == pytest.approx(367.2)
        rest_params = np.zeros((1, 204))
        locked = np.nanmedian(body["raw_model_params"][:, 130])  # every detected frame is confident here
        assert np.ptp(body["raw_model_params"][~np.isnan(body["raw_model_params"][:, 0]), 130]) > 0.4  # raw stays raw
        np.testing.assert_allclose(body["model_params"][:, 130], locked)
        bones = np.diff(body["joint_positions"][:, 1:, 1], axis=1)
        np.testing.assert_allclose(bones, np.tile(bones[:1], (FRAMES, 1)), atol=1e-4)  # one set of bone lengths
        rest_params[0, 130] = locked
        rest_params[0, 136:] = 1.0  # the locked proportions, every other parameter zero
        model = fake_skeleton(body["shape_params"][None], rest_params)[0]
        rest = body["rest_joint_positions"]
        np.testing.assert_array_equal(body["rest_joint_rotations"], model[:, 3:7])
        np.testing.assert_allclose(rest[1:, [0, 2]], model[1:, [0, 2]])
        np.testing.assert_allclose(rest[1:, 0], 4.0 * 0.5 + 1.0)  # the take's shape and scales
        np.testing.assert_allclose(rest[1:, 1], model[1:, 1] + SOLE_HEIGHT - model[1:, 1].min(), atol=1e-5)  # on the floor
    record = json.loads((take.solve_dir / "body.json").read_text(encoding="utf-8"))
    assert set(record["models"]) == {"sam-3d-body-code", "mhr-lod1-torchscript"}
    assert record["models"]["mhr-lod1-torchscript"]["mhr_model.pt"] == store.sha256("mhr-lod1-torchscript", "mhr_model.pt")
    assert record["settings"] == {"cutoff_hz": 6.0, "precision": "fp32", "hands": True, "shape_score_threshold": 0.5}
    # the fake performer drifts sideways every frame, so no foot is ever planted
    assert record["levelling"] == {
        "applied": False, "tilt_degrees": 0.0, "contacts": 0, "stretches": 0, "directions": None, "slope_degrees": None,
        "error_degrees": None, "corrected": [False, False], "reason": "too_few_contacts"}
    metrics = record["metrics"]
    assert metrics["frame_count"] == FRAMES and metrics["frames_solved"] == FRAMES - len(MISSING)
    assert metrics["elapsed_seconds"] > 0 and metrics["seconds_per_frame"] > 0
    assert {"max_memory_allocated", "max_memory_reserved", "gpu_name", "gpu_total_memory", "vram_limit_gb", "torch",
            "device_memory_used_before_solve", "device_memory_used_peak"} <= metrics.keys()
    if metrics["device_memory_used_peak"] is not None:  # with a graphics card
        assert metrics["device_memory_used_peak"] >= metrics["device_memory_used_before_solve"] > 0


def test_missing_keypoints_raise_keypoints_missing(take, store):
    (take.keypoints2d_dir / "cam01.npz").unlink()
    with pytest.raises(GothaError) as error:
        solve_take(take, store, backend=FakeBackend(), skeleton=fake_skeleton)
    assert error.value.code == "keypoints_missing"


def test_a_take_with_no_person_raises_performer_not_found(take, store):
    np.savez(take.keypoints2d_dir / "cam01.npz", boxes=np.full((FRAMES, 4), np.nan), box_scores=np.zeros(FRAMES))
    with pytest.raises(GothaError) as error:
        solve_take(take, store, backend=FakeBackend(), skeleton=fake_skeleton)
    assert error.value.code == "performer_not_found"


def test_an_unknown_camera_raises_camera_not_found(take, store):
    with pytest.raises(GothaError) as error:
        solve_take(take, store, camera_id="cam02", backend=FakeBackend(), skeleton=fake_skeleton)
    assert error.value.code == "camera_not_found"


def _failing(error):
    class Failing(FakeBackend):
        def infer(self, frame_rgb, box):
            raise error

    return Failing()


@pytest.mark.parametrize("message", [
    "CUDA out of memory. Tried to allocate 2.00 GiB",
    "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
    "cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
    "cuDNN error: CUDNN_STATUS_NOT_ENOUGH_WORKSPACE",
])
def test_running_out_of_gpu_memory_raises_gpu_out_of_memory(take, store, message):
    import torch

    errors = [RuntimeError(message)] + ([torch.OutOfMemoryError(message)] if "out of memory" in message else [])
    for raised in errors:
        with pytest.raises(GothaError) as error:
            solve_take(take, store, backend=_failing(raised), skeleton=fake_skeleton)
        assert error.value.code == "gpu_out_of_memory"


def test_any_other_runtime_error_propagates_unchanged(take, store):
    with pytest.raises(RuntimeError, match="shape mismatch"):
        solve_take(take, store, backend=_failing(RuntimeError("shape mismatch")), skeleton=fake_skeleton)


def test_a_solve_cut_short_leaves_no_old_record_beside_new_arrays(take, store, monkeypatch):
    solve_take(take, store, backend=FakeBackend(), skeleton=fake_skeleton)
    previous = (take.solve_dir / "body.npz").read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("gotha.solver.solve.np.savez", fail)
    with pytest.raises(OSError):
        solve_take(take, store, backend=FakeBackend(), skeleton=fake_skeleton)
    assert not (take.solve_dir / "body.json").exists()  # the take now reads as not solved
    assert (take.solve_dir / "body.npz").read_bytes() == previous
    assert sorted(p.name for p in take.solve_dir.iterdir()) == ["body.npz"]
