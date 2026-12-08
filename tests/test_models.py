import hashlib
import http.server
import io
import json
import threading
import zipfile

import pytest

from gotha.errors import GothaError
from gotha.models import ModelStore, load_manifest

MEMBER = b"pretend onnx weights"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip(member_name: str = "inner/model.onnx") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member_name, MEMBER)
    return buffer.getvalue()


@pytest.fixture
def server():
    """A local HTTP server serving `server.files` (path -> bytes) and counting requests."""
    files: dict[str, bytes] = {}
    requests: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = files.get(self.path)
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    httpd.files, httpd.requests = files, requests
    httpd.base = f"http://127.0.0.1:{httpd.server_port}"
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _write_manifest(tmp_path, url: str, archive: bytes, member_sha: str = _sha(MEMBER)):
    manifest = {"models": [{
        "id": "toy", "description": "A toy model.", "licence": "Apache-2.0", "licence_url": "https://example.test/licence",
        "training_data_note": "none",
        "files": [{
            "url": url, "sha256": _sha(archive), "size": len(archive),
            "member": "inner/model.onnx", "member_sha256": member_sha, "path": "model.onnx",
        }],
    }]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.fixture
def toy(tmp_path, server):
    archive = _zip()
    server.files["/toy.zip"] = archive
    manifest = _write_manifest(tmp_path, f"{server.base}/toy.zip", archive)
    return ModelStore(tmp_path / "models", manifest=manifest)


def test_fetch_downloads_verifies_and_installs(toy, server):
    assert not toy.is_installed("toy")
    toy.accept_licence("toy")
    fractions = []
    toy.fetch("toy", progress=fractions.append)
    assert toy.path("toy", "model.onnx").read_bytes() == MEMBER
    assert toy.is_installed("toy")
    assert fractions[-1] == 1.0
    assert sorted(p.name for p in (toy.root / "toy").iterdir()) == ["model.onnx"]
    assert server.requests == ["/toy.zip"]


def test_fetch_refuses_before_licence_acceptance(toy, server):
    assert not toy.licence_accepted("toy")
    with pytest.raises(GothaError) as error:
        toy.fetch("toy")
    assert error.value.code == "licence_not_accepted"
    assert server.requests == []


def test_accept_licence_is_recorded(toy):
    toy.accept_licence("toy")
    assert toy.licence_accepted("toy")
    record = json.loads((toy.root / "accepted.json").read_text(encoding="utf-8"))["toy"]
    assert record["licence"] == "Apache-2.0"
    assert record["accepted_utc"].endswith("+00:00")


def test_hash_mismatch_removes_the_file(tmp_path, server):
    archive = _zip()
    server.files["/toy.zip"] = archive
    manifest = _write_manifest(tmp_path, f"{server.base}/toy.zip", archive, member_sha="0" * 64)
    store = ModelStore(tmp_path / "models", manifest=manifest)
    store.accept_licence("toy")
    with pytest.raises(GothaError) as error:
        store.fetch("toy")
    assert error.value.code == "model_hash_mismatch"
    assert not store.is_installed("toy")
    assert not (store.root / "toy").exists()  # no partial file and no empty folder


def test_corrupt_download_is_rejected(toy, server):
    server.files["/toy.zip"] = b"not what the manifest pinned"
    toy.accept_licence("toy")
    with pytest.raises(GothaError) as error:
        toy.fetch("toy")
    assert error.value.code == "model_hash_mismatch"
    assert not (toy.root / "toy").exists()


def test_download_error(toy, server):
    del server.files["/toy.zip"]
    toy.accept_licence("toy")
    with pytest.raises(GothaError) as error:
        toy.fetch("toy")
    assert error.value.code == "model_download_failed"
    assert not toy.is_installed("toy")


def test_shared_folder_is_used_without_any_request(tmp_path, server):
    archive = _zip()
    manifest = _write_manifest(tmp_path, f"{server.base}/toy.zip", archive)
    shared = tmp_path / "shared"
    (shared / "toy").mkdir(parents=True)
    (shared / "toy" / "model.onnx").write_bytes(MEMBER)
    store = ModelStore(tmp_path / "models", shared=shared, manifest=manifest)
    assert store.is_installed("toy")
    assert store.path("toy", "model.onnx") == shared / "toy" / "model.onnx"
    store.accept_licence("toy")
    store.fetch("toy")
    assert server.requests == []


def test_shared_file_with_wrong_hash_is_not_used(tmp_path, server):
    manifest = _write_manifest(tmp_path, f"{server.base}/toy.zip", _zip())
    shared = tmp_path / "shared"
    (shared / "toy").mkdir(parents=True)
    (shared / "toy" / "model.onnx").write_bytes(b"tampered")
    store = ModelStore(tmp_path / "models", shared=shared, manifest=manifest)
    assert not store.is_installed("toy")


def test_missing_file_raises_model_missing(toy):
    with pytest.raises(GothaError) as error:
        toy.path("toy", "model.onnx")
    assert error.value.code == "model_missing"


def test_unknown_model(toy):
    with pytest.raises(GothaError) as error:
        toy.is_installed("nope")
    assert error.value.code == "model_unknown"


def test_environment_selects_the_folders(tmp_path, monkeypatch):
    monkeypatch.setenv("GOTHA_MODELS", str(tmp_path / "a"))
    monkeypatch.setenv("GOTHA_MODELS_SHARED", str(tmp_path / "b"))
    store = ModelStore()
    assert (store.root, store.shared) == (tmp_path / "a", tmp_path / "b")


def test_manifest_rejects_a_missing_hash(tmp_path):
    path = _write_manifest(tmp_path, "https://example.test/x.zip", _zip())
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["models"][0]["files"][0]["sha256"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(GothaError) as error:
        load_manifest(path)
    assert error.value.code == "manifest_invalid"


def test_real_manifest_is_valid_https_and_licence_clean():
    models = load_manifest()
    assert {"rtmdet-m-person", "rtmw-l-wholebody-256x192"} <= models.keys()
    for model in models.values():
        assert model.licence_url.startswith("https://")
        assert model.training_data_note
        for model_file in model.files:
            assert model_file.url.startswith("https://")
        text = " ".join([model.id, model.description, *(f.url for f in model.files)]).lower()
        assert not any(banned in text for banned in ("smpl", "smplx", "mano"))
