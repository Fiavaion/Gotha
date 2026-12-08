"""Model store additions for SAM 3D Body: folder members, Hugging Face authorisation, git blob and LFS pointer pins."""

import hashlib
import http.server
import io
import json
import threading
import zipfile

import pytest

from gotha.errors import GothaError
from gotha.models import ModelStore, load_manifest
from gotha.models.store import _tree_sha256_of

TOKEN = "hf_secretSECRETsecret123"
CODE = {"pkg/__init__.py": b"VALUE = 1\n", "pkg/sub/mod.py": b"def f():\n    return 2\n", "pkg/data.txt": b"x"}
CONFIG = b"MODEL:\n  IMAGE_SIZE: [512, 512]\n"
WEIGHTS = bytes(range(256)) * 40


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _lfs_pointer_blob(data: bytes) -> str:
    """What Hugging Face publishes as the id of an LFS file: the git blob id of its pointer file."""
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n" % (_sha(data).encode(), len(data))
    return _blob(pointer)


def _code_zip(extra: dict[str, bytes] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("repo-abc/README.md", b"not extracted")
        for name, data in (CODE | (extra or {})).items():
            archive.writestr(f"repo-abc/{name}", data)
    return buffer.getvalue()


def _expected_tree(tmp_path) -> str:
    folder = tmp_path / "expected"
    for name, data in CODE.items():
        path = folder / name.removeprefix("pkg/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return _tree_sha256_of(folder)


@pytest.fixture
def server():
    """A local HTTP server: `files` maps path -> bytes, `status` forces a status, `headers` records requests."""
    state = {"files": {}, "status": None, "headers": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state["headers"].append(dict(self.headers))
            if state["status"]:
                self.send_error(state["status"])
                return
            body = state["files"].get(self.path)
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
    httpd.state = state
    httpd.base = f"http://127.0.0.1:{httpd.server_port}"
    yield httpd
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def _manifest(tmp_path, models: list[dict]):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"models": models}), encoding="utf-8")
    return path


def _model(model_id: str, files: list[dict], **extra) -> dict:
    return {
        "id": model_id, "description": "A toy.", "licence": "Apache-2.0", "licence_url": "https://example.test/licence",
        "training_data_note": "none", "files": files, **extra,
    }


@pytest.fixture
def code_store(tmp_path, server):
    archive = _code_zip()
    server.state["files"]["/code.zip"] = archive
    entry = {
        "url": f"{server.base}/code.zip", "sha256": _sha(archive), "size": len(archive),
        "member": "repo-abc/pkg/", "tree_sha256": _expected_tree(tmp_path), "path": "pkg",
    }
    store = ModelStore(tmp_path / "models", manifest=_manifest(tmp_path, [_model("code", [entry])]))
    store.accept_licence("code")
    return store


@pytest.fixture
def gated(tmp_path, server, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    server.state["files"]["/config.yaml"] = CONFIG
    entry = {"url": f"{server.base}/config.yaml", "git_sha1": _blob(CONFIG), "size": len(CONFIG), "path": "model_config.yaml"}
    model = _model("gated", [entry], hf_access_page="https://huggingface.co/example/gated")
    store = ModelStore(tmp_path / "models", manifest=_manifest(tmp_path, [model]))
    store.accept_licence("gated")
    return store


def test_a_folder_member_is_extracted_and_verified(code_store, server):
    code_store.fetch("code")
    folder = code_store.verified_path("code", "pkg")
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()) == [
        "__init__.py", "data.txt", "sub/mod.py",
    ]
    assert (folder / "sub" / "mod.py").read_bytes() == CODE["pkg/sub/mod.py"]
    assert code_store.is_installed("code")
    assert sorted(p.name for p in (code_store.root / "code").iterdir()) == ["pkg"]


def test_a_tampered_file_in_an_installed_tree_is_removed_and_fetched_again(code_store, server):
    code_store.fetch("code")
    (code_store.root / "code" / "pkg" / "sub" / "mod.py").write_bytes(b"import os\n")
    with pytest.raises(GothaError) as error:
        code_store.verified_path("code", "pkg")
    assert error.value.code == "model_unsupported" and "removed" in error.value.message
    assert not (code_store.root / "code" / "pkg").exists() and not code_store.is_installed("code")
    requests = len(server.state["headers"])
    code_store.fetch("code")
    assert len(server.state["headers"]) == requests + 1
    assert (code_store.verified_path("code", "pkg") / "sub" / "mod.py").read_bytes() == CODE["pkg/sub/mod.py"]


def test_an_added_file_in_an_installed_tree_is_rejected(code_store):
    code_store.fetch("code")
    (code_store.root / "code" / "pkg" / "planted.py").write_bytes(b"")
    with pytest.raises(GothaError) as error:
        code_store.verified_path("code", "pkg")
    assert error.value.code == "model_unsupported"


def test_an_archive_whose_tree_differs_is_not_installed(tmp_path, server):
    archive = _code_zip({"pkg/extra.py": b"surprise"})
    server.state["files"]["/code.zip"] = archive
    entry = {
        "url": f"{server.base}/code.zip", "sha256": _sha(archive), "size": len(archive),
        "member": "repo-abc/pkg/", "tree_sha256": _expected_tree(tmp_path), "path": "pkg",
    }
    store = ModelStore(tmp_path / "models", manifest=_manifest(tmp_path, [_model("code", [entry])]))
    store.accept_licence("code")
    with pytest.raises(GothaError) as error:
        store.fetch("code")
    assert error.value.code == "model_hash_mismatch"
    assert not (store.root / "code").exists()


def test_a_backslash_in_an_archive_member_name_is_refused(tmp_path, server):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo("placeholder")
        info.filename = "repo-abc/pkg/sub\mod.py"  # set after construction, which would turn "\" into "/" on Windows
        archive.writestr(info, CODE["pkg/sub/mod.py"])
    data = buffer.getvalue()
    server.state["files"]["/code.zip"] = data
    entry = {
        "url": f"{server.base}/code.zip", "sha256": _sha(data), "size": len(data),
        "member": "repo-abc/pkg/", "tree_sha256": _expected_tree(tmp_path), "path": "pkg",
    }
    store = ModelStore(tmp_path / "models", manifest=_manifest(tmp_path, [_model("code", [entry])]))
    store.accept_licence("code")
    with pytest.raises(GothaError) as error:
        store.fetch("code")
    assert error.value.code == "model_hash_mismatch" and "unsafe path" in error.value.message
    assert not (store.root / "code").exists()


def test_a_damaged_shared_tree_is_reported_and_left_in_place(code_store, tmp_path):
    code_store.fetch("code")
    shared = ModelStore(tmp_path / "empty", shared=code_store.root, manifest=tmp_path / "manifest.json")
    assert shared.verified_path("code", "pkg") == code_store.root / "code" / "pkg"
    (code_store.root / "code" / "pkg" / "data.txt").write_bytes(b"y")
    with pytest.raises(GothaError) as error:
        shared.verified_path("code", "pkg")
    assert error.value.code == "model_unsupported" and "shared" in error.value.message
    assert (code_store.root / "code" / "pkg" / "data.txt").read_bytes() == b"y"
    assert not shared.is_installed("code")


def test_a_shared_tree_is_used_only_when_its_hash_matches(code_store, tmp_path):
    code_store.fetch("code")
    shared = ModelStore(tmp_path / "empty", shared=code_store.root, manifest=tmp_path / "manifest.json")
    assert shared.is_installed("code")
    (code_store.root / "code" / "pkg" / "data.txt").write_bytes(b"y")
    assert not ModelStore(tmp_path / "empty", shared=code_store.root, manifest=tmp_path / "manifest.json").is_installed("code")


@pytest.fixture
def lfs(tmp_path, server):
    server.state["files"]["/model.ckpt"] = WEIGHTS
    entry = {"url": f"{server.base}/model.ckpt", "lfs_pointer_sha1": _lfs_pointer_blob(WEIGHTS), "size": len(WEIGHTS), "path": "model.ckpt"}
    store = ModelStore(tmp_path / "models", manifest=_manifest(tmp_path, [_model("weights", [entry])]))
    store.accept_licence("weights")
    return store


def test_an_lfs_pointer_pin_verifies_the_download_and_the_stored_file(lfs):
    lfs.fetch("weights")
    assert lfs.verified_path("weights", "model.ckpt").read_bytes() == WEIGHTS
    assert lfs.sha256("weights", "model.ckpt") == _lfs_pointer_blob(WEIGHTS)


@pytest.mark.parametrize("served", [WEIGHTS[:-1] + b"x", WEIGHTS + b"x", WEIGHTS[:-1]], ids=["content", "longer", "shorter"])
def test_an_lfs_pointer_pin_rejects_other_content_or_size(lfs, server, served):
    server.state["files"]["/model.ckpt"] = served
    with pytest.raises(GothaError) as error:
        lfs.fetch("weights")
    assert error.value.code == "model_hash_mismatch"
    assert not (lfs.root / "weights").exists()


def test_an_lfs_pointer_pin_rejects_a_changed_stored_file_before_use_and_removes_it(lfs):
    lfs.fetch("weights")
    (lfs.root / "weights" / "model.ckpt").write_bytes(WEIGHTS + b"x")
    with pytest.raises(GothaError) as error:
        lfs.verified_path("weights", "model.ckpt")
    assert error.value.code == "model_unsupported"
    assert not lfs.is_installed("weights")
    lfs.fetch("weights")
    assert lfs.verified_path("weights", "model.ckpt").read_bytes() == WEIGHTS


def test_a_git_blob_pin_verifies_the_download(gated, server):
    gated.fetch("gated", token=TOKEN)
    assert gated.verified_path("gated", "model_config.yaml").read_bytes() == CONFIG


def test_a_git_blob_pin_rejects_other_content(gated, server):
    server.state["files"]["/config.yaml"] = CONFIG.replace(b"512", b"256")
    with pytest.raises(GothaError) as error:
        gated.fetch("gated", token=TOKEN)
    assert error.value.code == "model_hash_mismatch"


@pytest.mark.parametrize("source", ["argument", "environment", "login file"])
def test_the_authorisation_header_is_sent_from_each_token_source(gated, server, monkeypatch, tmp_path, source):
    if source == "environment":
        monkeypatch.setenv("HF_TOKEN", TOKEN)
    elif source == "login file":
        (tmp_path / "hf-home").mkdir()
        (tmp_path / "hf-home" / "token").write_text(TOKEN + "\n", encoding="utf-8")
    gated.fetch("gated", token=TOKEN if source == "argument" else None)
    assert server.state["headers"][-1]["Authorization"] == f"Bearer {TOKEN}"


def test_no_header_is_sent_for_an_ungated_model(code_store, server, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    code_store.fetch("code")
    assert "Authorization" not in server.state["headers"][-1]


@pytest.mark.parametrize("status", [401, 403])
def test_a_refusal_maps_to_access_denied_and_names_the_access_page(gated, server, status):
    server.state["status"] = status
    with pytest.raises(GothaError) as error:
        gated.fetch("gated", token=TOKEN)
    assert error.value.code == "model_access_denied"
    assert "https://huggingface.co/example/gated" in error.value.message
    assert not (gated.root / "gated").exists()  # nothing left behind, not even an empty folder


def test_no_token_at_all_raises_token_missing_before_any_request(gated, server):
    with pytest.raises(GothaError) as error:
        gated.fetch("gated")
    assert error.value.code == "model_token_missing"
    assert "https://huggingface.co/example/gated" in error.value.message
    assert server.state["headers"] == []


def test_the_token_is_in_no_exception_text(gated, server):
    texts = []
    for status in (401, 403, 404, 500):
        server.state["status"] = status
        with pytest.raises(GothaError) as error:
            gated.fetch("gated", token=TOKEN)
        texts += [str(error.value), repr(error.value), error.value.message, str(error.value.__cause__)]
    assert all(TOKEN not in text for text in texts)
    assert not any(TOKEN in path.read_text(encoding="utf-8", errors="replace") for path in gated.root.rglob("*") if path.is_file())


@pytest.mark.parametrize("change", [
    {"sha256": None},
    {"sha256": "a" * 64, "git_sha1": "b" * 40},
    {"git_sha1": "b" * 39},
    {"sha256": None, "lfs_pointer_sha1": "b" * 39},
    {"lfs_pointer_sha1": "b" * 40},
    {"sha256": None, "lfs_pointer_sha1": "b" * 40, "size": None},
    {"member": "repo/pkg/", "member_sha256": "c" * 64},
    {"member": "repo/file.bin", "tree_sha256": "c" * 64},
    {"tree_sha256": "c" * 64},
])
def test_the_manifest_rejects_a_bad_combination_of_hashes(tmp_path, change):
    entry = {"url": "https://example.test/x", "sha256": "a" * 64, "size": 1, "path": "x"} | change
    entry = {key: value for key, value in entry.items() if value is not None}
    with pytest.raises(GothaError) as error:
        load_manifest(_manifest(tmp_path, [_model("toy", [entry])]))
    assert error.value.code == "manifest_invalid"
