"""Model manifest, licence acceptance and the one place in the app that makes a network request."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from gotha.errors import GothaError

_MANIFEST = Path(__file__).with_name("manifest.json")
_ACCEPTED_FILE = "accepted.json"
_CHUNK = 1 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ModelFile:
    url: str
    sha256: str  # of the downloaded file (the zip, when there is a member)
    size: int  # of the downloaded file
    path: str  # where the file is stored, relative to the model's folder
    member: str | None  # the zip member to extract, if the download is a zip
    member_sha256: str | None  # of the extracted member

    @property
    def stored_sha256(self) -> str:
        return self.member_sha256 or self.sha256


@dataclass(frozen=True)
class Model:
    id: str
    description: str
    licence: str
    licence_url: str
    training_data_note: str
    files: tuple[ModelFile, ...]

    def file(self, path: str) -> ModelFile:
        for model_file in self.files:
            if model_file.path == path:
                return model_file
        raise GothaError("model_missing", f"Model {self.id} has no file {path}.")


def _parse_file(model_id: str, entry: dict) -> ModelFile:
    model_file = ModelFile(
        entry["url"], entry["sha256"], int(entry["size"]), entry["path"],
        entry.get("member"), entry.get("member_sha256"),
    )
    hashes = [model_file.sha256] + ([model_file.member_sha256] if model_file.member else [])
    if not all(isinstance(value, str) and _SHA256.fullmatch(value) for value in hashes):
        raise GothaError("manifest_invalid", f"Model {model_id}: {model_file.path} needs a SHA-256 for every file.")
    if bool(model_file.member) != bool(model_file.member_sha256):
        raise GothaError("manifest_invalid", f"Model {model_id}: {model_file.path} needs member and member_sha256 together.")
    return model_file


def load_manifest(path: str | Path = _MANIFEST) -> dict[str, Model]:
    """Read and validate a manifest, returning its models by id."""
    try:
        entries = json.loads(Path(path).read_text(encoding="utf-8"))["models"]
        models = {}
        for entry in entries:
            files = tuple(_parse_file(entry["id"], item) for item in entry["files"])
            if not files:
                raise GothaError("manifest_invalid", f"Model {entry['id']} lists no files.")
            models[entry["id"]] = Model(
                entry["id"], entry["description"], entry["licence"], entry["licence_url"],
                entry["training_data_note"], files,
            )
        return models
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise GothaError("manifest_invalid", f"{path} is not a valid model manifest: {error!r}") from error


def _default_root() -> Path:
    if override := os.environ.get("GOTHA_MODELS"):
        return Path(override)
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "Gotha" / "models"
    data_home = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(data_home) / "gotha" / "models"


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, data: object) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temp, path)


class ModelStore:
    def __init__(
        self, root: str | Path | None = None, shared: str | Path | None = None,
        manifest: str | Path = _MANIFEST,
    ) -> None:
        self.root = Path(root) if root else _default_root()
        shared = shared or os.environ.get("GOTHA_MODELS_SHARED")
        self.shared = Path(shared) if shared else None
        self.manifest = load_manifest(manifest)
        self._shared_verified: set[Path] = set()

    def model(self, model_id: str) -> Model:
        try:
            return self.manifest[model_id]
        except KeyError:
            raise GothaError("model_unknown", f"No model called {model_id} is listed in the manifest.") from None

    def _locate(self, model_id: str, model_file: ModelFile) -> Path | None:
        local = self.root / model_id / model_file.path
        if local.is_file():
            return local
        if self.shared is None:
            return None
        shared = self.shared / model_id / model_file.path
        if shared in self._shared_verified:
            return shared
        if shared.is_file() and _sha256_of(shared) == model_file.stored_sha256:
            self._shared_verified.add(shared)
            return shared
        return None

    def path(self, model_id: str, file: str) -> Path:
        located = self._locate(model_id, self.model(model_id).file(file))
        if located is None:
            raise GothaError("model_missing", f"Model file {model_id}/{file} is not installed. Run: gotha models fetch {model_id}")
        return located

    def sha256(self, model_id: str, file: str) -> str:
        """The SHA-256 the manifest pins for the stored file."""
        return self.model(model_id).file(file).stored_sha256

    def is_installed(self, model_id: str) -> bool:
        return all(self._locate(model_id, f) for f in self.model(model_id).files)

    def _accepted(self) -> dict[str, dict[str, str]]:
        try:
            return json.loads((self.root / _ACCEPTED_FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def licence_accepted(self, model_id: str) -> bool:
        record = self._accepted().get(model_id)
        return record is not None and record["licence"] == self.model(model_id).licence

    def accept_licence(self, model_id: str) -> None:
        model = self.model(model_id)
        accepted = self._accepted()
        accepted[model_id] = {"licence": model.licence, "accepted_utc": datetime.now(UTC).isoformat(timespec="seconds")}
        self.root.mkdir(parents=True, exist_ok=True)
        _write_json(self.root / _ACCEPTED_FILE, accepted)

    def fetch(self, model_id: str, progress: Callable[[float], None] | None = None) -> None:
        """Download the model's missing files. This is the only network access in the app."""
        model = self.model(model_id)
        if not self.licence_accepted(model_id):
            raise GothaError(
                "licence_not_accepted",
                f"Model {model_id} is under {model.licence} ({model.licence_url}); accept the licence before fetching.",
            )
        total = sum(f.size for f in model.files)
        done = 0
        for model_file in model.files:
            if self._locate(model_id, model_file) is None:
                self._download(model_id, model_file, lambda n, base=done: progress and progress((base + n) / total))
            done += model_file.size
        if progress:
            progress(1.0)

    def _download(self, model_id: str, model_file: ModelFile, advance: Callable[[int], None]) -> None:
        destination = self.root / model_id / model_file.path
        destination.parent.mkdir(parents=True, exist_ok=True)
        download = destination.with_name(destination.name + ".download")
        extracted = destination.with_name(destination.name + ".extract")
        try:
            digest = hashlib.sha256()
            received = 0
            try:
                with urllib.request.urlopen(model_file.url, timeout=60) as response, download.open("wb") as out:
                    while chunk := response.read(_CHUNK):
                        out.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
                        advance(received)
            except OSError as error:  # urllib's URLError and HTTPError are OSError subclasses
                raise GothaError("model_download_failed", f"Could not download {model_file.url}: {error}") from error
            if digest.hexdigest() != model_file.sha256:
                raise GothaError("model_hash_mismatch", f"{model_file.url} does not match its pinned SHA-256; the file was deleted.")
            if model_file.member:
                try:
                    with zipfile.ZipFile(download) as archive, archive.open(model_file.member) as member, extracted.open("wb") as out:
                        shutil.copyfileobj(member, out)
                except (zipfile.BadZipFile, KeyError) as error:
                    raise GothaError("model_hash_mismatch", f"{model_file.url} is not the expected archive: {error!r}") from error
                if _sha256_of(extracted) != model_file.member_sha256:
                    raise GothaError("model_hash_mismatch", f"{model_file.member} does not match its pinned SHA-256; the file was deleted.")
                os.replace(extracted, destination)
            else:
                os.replace(download, destination)
        finally:
            download.unlink(missing_ok=True)
            extracted.unlink(missing_ok=True)
