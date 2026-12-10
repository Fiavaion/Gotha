import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import hashlib
import http.server
import json
import threading
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QSettings

from gotha import mhr
from gotha.keypoints.detector import MODEL_ID as DETECTOR_MODEL
from gotha.keypoints.pose import MODEL_ID as POSE_MODEL
from gotha.models import ModelStore
from gotha.skeleton import SkeletonAnimation
from gotha.ui.i18n import set_language
from gotha.video import VideoReader

FRAMES, WIDTH, HEIGHT = 60, 320, 180


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    yield
    set_language(qapp, "en")


@pytest.fixture(autouse=True)
def library(tmp_path, isolated_settings):
    """The takes library, in a temporary folder."""
    folder = tmp_path / "library"
    QSettings("Gotha", "Gotha").setValue("takes_dir", str(folder))
    return folder


@pytest.fixture
def video_path(tmp_path):
    """Frame i is a uniform grey of value 4 * i, so the frame index can be read back."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (WIDTH, HEIGHT))
    for i in range(FRAMES):
        writer.write(np.full((HEIGHT, WIDTH, 3), 4 * i, np.uint8))
    writer.release()
    return path


@pytest.fixture
def reader(video_path):
    with VideoReader(video_path) as reader:
        yield reader


@pytest.fixture
def keypoints():
    """A stick figure walking left to right across the frame. Returns (keypoints, scores)."""
    kp = np.full((FRAMES, 133, 2), np.nan, np.float32)
    scores = np.zeros((FRAMES, 133), np.float32)
    body = {
        0: (0, -70), 1: (-4, -74), 2: (4, -74), 3: (-8, -72), 4: (8, -72),
        5: (-20, -50), 6: (20, -50), 7: (-30, -25), 8: (30, -25), 9: (-34, 0), 10: (34, 0),
        11: (-12, 0), 12: (12, 0), 13: (-14, 35), 14: (14, 35), 15: (-16, 70), 16: (16, 70),
        17: (-20, 74), 20: (20, 74),
    }  # fmt: skip
    for t in range(FRAMES):
        origin = np.array([40 + 4 * t, 90])
        for i, offset in body.items():
            kp[t, i] = origin + offset
            scores[t, i] = 0.9
    scores[:, 10] = 0.1  # right wrist: below the draw threshold
    return kp, scores


@pytest.fixture
def animation():
    """A 15-joint figure raising its right arm over 60 frames."""
    names = (
        "pelvis spine chest neck head l_shoulder l_elbow l_hand r_shoulder r_elbow r_hand "
        "l_hip l_knee r_hip r_knee"
    ).split()
    parents = np.array([-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 0, 13])
    rest = np.array(
        [[0, 95, 0], [0, 110, 0], [0, 130, 0], [0, 145, 0], [0, 160, 0], [-20, 135, 0],
         [-45, 135, 0], [-70, 135, 0], [20, 135, 0], [45, 135, 0], [70, 135, 0], [-10, 90, 0],
         [-10, 50, 0], [10, 90, 0], [10, 50, 0]],
        np.float32,
    )  # fmt: skip
    positions = np.tile(rest, (FRAMES, 1, 1))
    for t in range(FRAMES):
        angle = np.pi / 2 * t / (FRAMES - 1)
        for joint, length in ((9, 25), (10, 50)):
            positions[t, joint] = rest[8] + length * np.array([np.cos(angle), np.sin(angle), 0])
    return SkeletonAnimation(tuple(names), parents, positions, 30.0)


GATED_MODEL = "sam-3d-body-vith"
ACCESS_PAGE = "https://example.org/access/sam-3d-body-vith"
MODEL_FILES = {
    DETECTOR_MODEL: b"pretend detector",
    POSE_MODEL: b"pretend pose estimator",
    "mhr-lod1-torchscript": b"pretend body model",
    "sam-3d-body-code": b"pretend code",
    GATED_MODEL: b"pretend weights",
}


@pytest.fixture(autouse=True)
def no_hugging_face_login(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hugging-face"))


@pytest.fixture
def server():
    """A local HTTP server for the model files. `server.requests` lists the paths asked for.

    The gated model is refused (401) unless the request carries the bearer token `server.token`."""
    requests: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            name = self.path.strip("/")
            if name == GATED_MODEL and self.headers.get("Authorization") != f"Bearer {httpd.token}":
                self.send_error(401)
                return
            body = MODEL_FILES[name]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.requests = requests
    httpd.token = "hf_test_token"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def make_store(tmp_path, server):
    """A model store over a temporary manifest and folder. `installed=True` has the weights already."""

    def make(installed: bool) -> ModelStore:
        entries = [
            {
                "id": model_id, "description": f"The {model_id} model.", "licence": "Apache-2.0",
                "licence_url": f"https://example.org/licence/{model_id}", "training_data_note": "Public data.",
                **({"hf_access_page": ACCESS_PAGE} if model_id == GATED_MODEL else {}),
                "files": [{
                    "url": f"{server.url}/{model_id}", "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data), "path": "model.onnx",
                }],
            }
            for model_id, data in MODEL_FILES.items()
        ]
        manifest = tmp_path / "manifest.json"
        root = tmp_path / ("models-installed" if installed else "models-empty")
        manifest.write_text(json.dumps({"models": entries}), encoding="utf-8")
        store = ModelStore(root=root, manifest=manifest)
        if installed:
            for model_id, data in MODEL_FILES.items():
                (store.root / model_id).mkdir(parents=True)
                (store.root / model_id / "model.onnx").write_bytes(data)
        return store

    return make


@pytest.fixture
def store(make_store):
    return make_store(installed=True)


class FakeDetect:
    """Stands in for the keypoint detector: writes a fixed figure, and can hold at a progress tick."""

    def __init__(self):
        self.calls = []
        self.release = threading.Event()
        self.release.set()
        self.exited = threading.Event()

    def __call__(self, take, store, camera_id, progress):
        self.calls.append(camera_id)
        try:
            count = next(c for c in take.cameras if c.id == camera_id).frame_count
            while not self.release.is_set():
                progress(0.5)  # raises once the job is cancelled
                time.sleep(0.01)
            keypoints = np.full((count, 133, 2), 50.0, np.float32)
            np.savez(take.keypoints2d_dir / f"{camera_id}.npz", keypoints=keypoints, scores=np.full((count, 133), 0.9, np.float32))
            progress(1.0)
        finally:
            self.exited.set()


@pytest.fixture
def detect():
    return FakeDetect()


class FakeSolve:
    """Stands in for the solver: writes a body.npz and body.json of the right shape, and can hold at a tick."""

    def __init__(self):
        self.calls = []
        self.release = threading.Event()
        self.release.set()
        self.fail = None

    def __call__(self, take, store, camera_id, progress):
        self.calls.append(camera_id)
        while not self.release.is_set():
            progress(0.5)  # raises once the job is cancelled
            time.sleep(0.01)
        if self.fail:
            raise self.fail
        count = next(c for c in take.cameras if c.id == camera_id).frame_count
        parents = mhr.skeleton().parents
        offsets = np.random.default_rng(0).normal(0, 4, (len(parents), 3)).astype(np.float32) + [0, 3, 0]
        rest = np.zeros_like(offsets)
        for joint in range(1, len(parents)):
            rest[joint] = rest[parents[joint]] + offsets[joint]
        positions = np.tile(rest, (count, 1, 1))
        positions[:, :, 0] += np.linspace(0, 20, count, dtype=np.float32)[:, None]
        take.solve_dir.mkdir(exist_ok=True)
        np.savez(take.solve_dir / "body.npz", joint_positions=positions)
        record = {"metrics": {
            "frame_count": count, "frames_solved": count, "elapsed_seconds": 187.4,
            "max_memory_allocated": 5_000_000_000, "max_memory_reserved": 5_800_000_000, "device_memory_used_peak": 5_800_000_000,
        }}
        (take.solve_dir / "body.json").write_text(json.dumps(record), encoding="utf-8")
        progress(1.0)


class FakeSkeleton:
    """Stands in for the MetaHuman skeleton read from Unreal Engine."""

    def __init__(self):
        self.calls = 0
        self.release = threading.Event()
        self.release.set()

    def __call__(self, progress):
        self.calls += 1
        while not self.release.is_set():
            progress(0.5)
            time.sleep(0.01)
        progress(1.0)
        return "the MetaHuman skeleton"


class FakeExport:
    """Stands in for the exporter: writes `export/<take name>.fbx`."""

    def __init__(self):
        self.calls = []

    def __call__(self, take, skeleton, progress):
        self.calls.append(skeleton)
        take.export_dir.mkdir(parents=True, exist_ok=True)
        path = take.export_dir / f"{take.name}.fbx"
        path.write_bytes(b"fbx")
        progress(1.0)
        return path


@pytest.fixture
def solve():
    return FakeSolve()


@pytest.fixture
def skeleton():
    return FakeSkeleton()


@pytest.fixture
def export():
    return FakeExport()
