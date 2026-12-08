import json
import subprocess
import sys

import cv2
import numpy as np
import pytest

from gotha.errors import GothaError
from gotha.ingest import import_video
from gotha.keypoints import detect_keypoints
from gotha.keypoints.detect import choose_performer
from gotha.keypoints import detector as detector_module
from gotha.keypoints import pose as pose_module
from gotha.keypoints.detector import PersonDetector, letterbox_ratio
from gotha.keypoints.pose import PoseEstimator, box_to_center_scale, crop_matrix, decode_simcc
from gotha.models import ModelStore
from gotha.take import Take

INPUT = (192, 256)  # the pose model input, width then height


def test_crop_covers_the_padded_box_at_the_model_aspect():
    center, scale = box_to_center_scale(np.array([100.0, 50.0, 200.0, 350.0]), INPUT)
    assert np.allclose(center, [150, 200])
    assert np.allclose(scale, [300 * 0.75 * 1.25, 300 * 1.25])  # tall box: height padded, width from the aspect
    center, scale = box_to_center_scale(np.array([0.0, 0.0, 400.0, 100.0]), INPUT)
    assert np.allclose(scale, [500, 500 * 256 / 192])  # wide box: width padded, height from the aspect


def test_warp_and_inverse_return_a_known_point():
    center, scale = box_to_center_scale(np.array([620.0, 100.0, 980.0, 900.0]), INPUT)
    matrix = crop_matrix(center, scale, INPUT)
    image = np.zeros((1080, 1920, 3), np.uint8)
    cv2.circle(image, (700, 300), 12, (255, 255, 255), -1)
    crop = cv2.warpAffine(image, matrix, INPUT, flags=cv2.INTER_LINEAR)
    weight = crop[..., 0].astype(float)
    ys, xs = np.indices(weight.shape)
    found = np.array([[(xs * weight).sum(), (ys * weight).sum()]]) / weight.sum()
    back = cv2.transform(found[None], cv2.invertAffineTransform(matrix))[0, 0]
    assert np.abs(back - [700, 300]).max() < 0.5
    assert np.allclose(cv2.transform(np.array([[[700.0, 300.0]]]), matrix)[0, 0], found[0], atol=0.5)


def test_decode_simcc_recovers_a_planted_peak():
    simcc_x, simcc_y = np.zeros((133, 384)), np.zeros((133, 512))
    simcc_x[7, 101] = 0.9
    simcc_y[7, 333] = 0.6
    points, scores = decode_simcc(simcc_x, simcc_y)
    assert np.allclose(points[7], [50.5, 166.5])
    assert scores[7] == pytest.approx(0.6)  # the smaller of the two axis maxima
    assert scores[0] == 0


def test_letterbox_ratio_fits_the_longer_side():
    assert letterbox_ratio((1080, 1920), (640, 640)) == pytest.approx(1 / 3)
    assert letterbox_ratio((1920, 1080), (640, 640)) == pytest.approx(1 / 3)


def test_detector_maps_boxes_back_through_the_letterbox():
    """Run the real pre- and post-processing against a stand-in session that answers in letterboxed pixels."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:, :, 0] = 200
    truth = np.array([[600.0, 100.0, 900.0, 1000.0]])
    seen = {}

    class Session:
        def run(self, names, feed):
            (tensor,) = feed.values()
            seen["shape"], seen["pad"], seen["red"] = tensor.shape, tensor[0, :, 639, 0], tensor[0, 2, 100, 100]
            ratio = 640 / 1920
            dets = np.concatenate([truth * ratio, [[0.9]]], axis=1)
            return [np.concatenate([dets, [[0, 0, 0, 0, 0.1]]])[None].astype(np.float32)]

    detector = PersonDetector.__new__(PersonDetector)
    detector._session, detector._input_name, detector._input_size = Session(), "input", (640, 640)
    boxes, scores = detector(frame)
    assert np.allclose(boxes, truth, atol=1e-3)
    assert np.allclose(scores, [0.9])  # the weak detection is dropped
    assert seen["shape"] == (1, 3, 640, 640)
    assert np.allclose(seen["pad"], (114 - np.array([103.53, 116.28, 123.675])) / np.array([57.375, 57.12, 58.395]), atol=1e-4)
    assert seen["red"] == pytest.approx((200 - 123.675) / 58.395, abs=1e-3)  # RGB red 200 reaches the BGR-ordered model as channel 2


@pytest.mark.parametrize(("wrapper", "module"), [(PersonDetector, detector_module), (PoseEstimator, pose_module)])
def test_the_models_are_opened_only_after_their_pin_is_checked(wrapper, module, monkeypatch, tmp_path):
    class Store:
        def sha256(self, model_id, file):
            return "a" * 64

        def path(self, model_id, file):
            raise AssertionError("opened without checking the pin")

        def verified_path(self, model_id, file):
            return tmp_path / model_id / file

    class Meta:
        name, shape = "input", [1, 3, 256, 192]

    class Output:
        shape = [1, 100, 5]

    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_inputs(self):
            return [Meta()]

        def get_outputs(self):
            return [Output()]

    opened = []
    monkeypatch.setattr(module, "open_session", lambda path: opened.append(path) or Session())
    wrapper(Store())
    assert opened == [tmp_path / module.MODEL_ID / "end2end.onnx"]


def test_performer_selection_keeps_the_same_person():
    performer = np.array([[100.0, 100.0, 300.0, 600.0]])
    first = choose_performer(performer, np.array([0.9]), None)
    assert first == 0
    mirror = np.array([[900.0, 400.0, 1000.0, 700.0]])
    boxes = np.concatenate([mirror, performer + 10])  # the reflection is listed first and scores higher
    assert choose_performer(boxes, np.array([0.99, 0.5]), performer[0]) == 1
    assert choose_performer(np.empty((0, 4)), np.empty(0), performer[0]) is None


def test_performer_selection_falls_back_to_score_times_area():
    boxes = np.array([[0.0, 0.0, 50.0, 50.0], [500.0, 0.0, 700.0, 400.0]])
    assert choose_performer(boxes, np.array([0.9, 0.8]), np.array([300.0, 300.0, 310.0, 310.0])) == 1
    assert choose_performer(boxes, np.array([0.9, 0.8]), None) == 1


class FakeDetector:
    model_id, sha256, provider = "fake-det", "a" * 64, "CPUExecutionProvider"

    def __init__(self, empty_from: int):
        self.calls, self.empty_from = 0, empty_from

    def __call__(self, frame):
        self.calls += 1
        if self.calls > self.empty_from:
            return np.empty((0, 4), np.float32), np.empty(0, np.float32)
        return np.array([[10.0, 20.0, 110.0, 160.0], [0.0, 0.0, 5.0, 5.0]], np.float32), np.array([0.9, 0.4], np.float32)


class FakePose:
    model_id, sha256, provider = "fake-pose", "b" * 64, "CPUExecutionProvider"

    def __call__(self, frame, box):
        return np.tile(box[:2], (133, 1)).astype(np.float32), np.full(133, 0.8, np.float32)


@pytest.fixture
def take(tmp_path, clips):
    take = Take.create(tmp_path / "take", "t")
    import_video(take, clips["cfr"])
    return take


def test_detect_keypoints_writes_arrays_and_record(take, tmp_path):
    fractions = []
    detect_keypoints(take, ModelStore(tmp_path / "m"), progress=fractions.append, detector=FakeDetector(empty_from=40), pose=FakePose())
    frames = take.cameras[0].frame_count
    data = np.load(take.keypoints2d_dir / "cam01.npz")
    assert data["keypoints"].shape == (frames, 133, 2) and data["keypoints"].dtype == np.float32
    assert data["scores"].shape == (frames, 133) and data["boxes"].shape == (frames, 4) and data["box_scores"].shape == (frames,)
    assert np.allclose(data["keypoints"][0], [10, 20]) and np.allclose(data["boxes"][0], [10, 20, 110, 160])
    assert data["box_scores"][0] == pytest.approx(0.9)
    assert np.isnan(data["keypoints"][40:]).all() and (data["scores"][40:] == 0).all() and (data["box_scores"][40:] == 0).all()
    record = json.loads((take.keypoints2d_dir / "cam01.json").read_text(encoding="utf-8"))
    assert record["models"]["pose"] == {"id": "fake-pose", "sha256": "b" * 64, "provider": "CPUExecutionProvider"}
    assert record["models"]["detector"]["id"] == "fake-det"
    assert record["frame_count"] == frames and record["elapsed_seconds"] >= 0 and record["onnxruntime"]
    assert fractions[-1] == 1.0
    assert sorted(p.name for p in take.keypoints2d_dir.iterdir()) == ["cam01.json", "cam01.npz"]


def test_detect_keypoints_unknown_camera(take, tmp_path):
    with pytest.raises(GothaError) as error:
        detect_keypoints(take, ModelStore(tmp_path / "m"), "cam09", detector=FakeDetector(1), pose=FakePose())
    assert error.value.code == "camera_not_found"


def test_core_packages_import_without_the_gui_or_torch():
    code = (
        "import sys\n"
        "sys.modules['PySide6'] = None\n"
        "sys.modules['torch'] = None\n"
        "import gotha.models, gotha.keypoints\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
