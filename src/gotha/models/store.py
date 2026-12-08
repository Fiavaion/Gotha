"""Model manifest, licence acceptance and the one place in the app that makes a network request."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from gotha.appdata import data_dir
from gotha.errors import GothaError
from gotha.files import write_atomic

_MANIFEST = Path(__file__).with_name("manifest.json")
_ACCEPTED_FILE = "accepted.json"
_CHUNK = 1 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class ModelFile:
    url: str
    sha256: str | None  # of the downloaded file (the zip, when there is a member)
    size: int  # of the downloaded file
    path: str  # where the file or folder is stored, relative to the model's folder
    member: str | None  # the zip member to extract, if the download is a zip; ending in "/" for a folder
    member_sha256: str | None  # of the extracted member file
    tree_sha256: str | None = None  # of the extracted member folder (see _tree_sha256_of)
    git_sha1: str | None = None  # git blob id of the downloaded file, when it is pinned by that instead of sha256
    lfs_pointer_sha1: str | None = None  # git blob id of the file's Git LFS pointer, for a gated LFS file with no SHA-256

    @property
    def is_tree(self) -> bool:
        return bool(self.member) and self.member.endswith("/")

    @property
    def stored_hash(self) -> str:
        """The pinned hash of what is stored: tree, member or file (SHA-256, git blob id or LFS pointer blob id)."""
        return self.tree_sha256 or self.member_sha256 or self.sha256 or self.git_sha1 or self.lfs_pointer_sha1


@dataclass(frozen=True)
class Model:
    id: str
    description: str
    licence: str
    licence_url: str
    training_data_note: str
    files: tuple[ModelFile, ...]
    hf_access_page: str | None = None  # set when downloads need the user's Hugging Face token: where access is requested

    def file(self, path: str) -> ModelFile:
        for model_file in self.files:
            if model_file.path == path:
                return model_file
        raise GothaError("model_missing", f"Model {self.id} has no file {path}.")


def _parse_file(model_id: str, entry: dict) -> ModelFile:
    model_file = ModelFile(
        entry["url"], entry.get("sha256"), int(entry["size"]), entry["path"],
        entry.get("member"), entry.get("member_sha256"), entry.get("tree_sha256"), entry.get("git_sha1"),
        entry.get("lfs_pointer_sha1"),
    )
    pins = [(model_file.sha256, _SHA256), (model_file.git_sha1, _SHA1), (model_file.lfs_pointer_sha1, _SHA1)]
    given = [(value, pattern) for value, pattern in pins if value is not None]
    if len(given) != 1 or not all(isinstance(value, str) and pattern.fullmatch(value) for value, pattern in given):
        raise GothaError(
            "manifest_invalid",
            f"Model {model_id}: {model_file.path} needs exactly one of a SHA-256, a git blob SHA-1 or an LFS pointer SHA-1.",
        )
    inner = {"file": model_file.member_sha256, "folder": model_file.tree_sha256}
    expected = None if not model_file.member else "folder" if model_file.is_tree else "file"
    if any((kind == expected) != (value is not None) for kind, value in inner.items()) or not all(
        _SHA256.fullmatch(value) for value in inner.values() if isinstance(value, str)
    ):
        raise GothaError(
            "manifest_invalid",
            f"Model {model_id}: {model_file.path} needs member_sha256 for a member file, tree_sha256 for a member folder, "
            "and neither without a member.",
        )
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
                entry["training_data_note"], files, entry.get("hf_access_page"),
            )
        return models
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise GothaError("manifest_invalid", f"{path} is not a valid model manifest: {error!r}") from error


def _default_root() -> Path:
    if override := os.environ.get("GOTHA_MODELS"):
        return Path(override)
    return data_dir() / "models"


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _git_blob_sha1_of(path: Path) -> str:
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _lfs_pointer_sha1(sha256: str, size: int) -> str:
    """The git blob id of the Git LFS pointer file of a file with this SHA-256 and size."""
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {size}\n".encode()
    return hashlib.sha1(b"blob %d\0" % len(pointer) + pointer).hexdigest()


def _tree_sha256_of(folder: Path) -> str:
    """SHA-256 over every file below `folder`, in sorted relative POSIX path order: path, NUL, file SHA-256."""
    digest = hashlib.sha256()
    for relative in sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()):
        digest.update(relative.encode() + b"\0" + bytes.fromhex(_sha256_of(folder / relative)))
    return digest.hexdigest()


def _stored_hash_of(path: Path, model_file: ModelFile) -> str:
    if model_file.is_tree:
        return _tree_sha256_of(path)
    if model_file.member or model_file.sha256:
        return _sha256_of(path)
    if model_file.lfs_pointer_sha1:
        return _lfs_pointer_sha1(_sha256_of(path), path.stat().st_size)
    return _git_blob_sha1_of(path)


def _exists(path: Path, model_file: ModelFile) -> bool:
    return path.is_dir() if model_file.is_tree else path.is_file()


def _hf_token(explicit: str | None) -> str | None:
    """The Hugging Face token: given, else HF_TOKEN, else the file the Hugging Face login writes."""
    if explicit:
        return explicit
    if token := os.environ.get("HF_TOKEN"):
        return token
    login = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "token"
    try:
        return login.read_text(encoding="utf-8").strip() or None
    except FileNotFoundError:
        return None


def _write_json(path: Path, data: object) -> None:
    write_atomic(path, lambda temp: temp.write_text(json.dumps(data, indent=2), encoding="utf-8"))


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
        if _exists(local, model_file):
            return local
        if self.shared is None:
            return None
        shared = self.shared / model_id / model_file.path
        if shared in self._shared_verified:
            return shared
        if _exists(shared, model_file) and _stored_hash_of(shared, model_file) == model_file.stored_hash:
            self._shared_verified.add(shared)
            return shared
        return None

    def path(self, model_id: str, file: str) -> Path:
        located = self._locate(model_id, self.model(model_id).file(file))
        if located is None:
            raise GothaError("model_missing", f"Model file {model_id}/{file} is not installed. Run: gotha models fetch {model_id}")
        return located

    def verified_path(self, model_id: str, file: str) -> Path:
        """Like `path`, after checking the stored file or folder against its pinned hash, for code and pickles.

        A damaged copy in this store's own folder is removed, so the next fetch downloads it again. A damaged
        copy in the shared folder is left alone: that folder is read-only to the app."""
        model_file = self.model(model_id).file(file)
        located = self.path(model_id, file)
        if _stored_hash_of(located, model_file) == model_file.stored_hash:
            return located
        if self.shared is not None and located == self.shared / model_id / model_file.path:
            self._shared_verified.discard(located)
            raise GothaError(
                "model_unsupported",
                f"The shared copy {located} does not match its pinned hash, so it was not used. The shared model folder is "
                f"damaged: restore it, or run gotha models fetch {model_id} to download a copy of your own.",
            )
        if model_file.is_tree:
            shutil.rmtree(located)
        else:
            located.unlink()
        raise GothaError(
            "model_unsupported",
            f"{located} does not match its pinned hash, so it was removed. Run: gotha models fetch {model_id}",
        )

    def sha256(self, model_id: str, file: str) -> str:
        """The SHA-256 the manifest pins for the stored file."""
        return self.model(model_id).file(file).stored_hash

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

    def fetch(
        self, model_id: str, progress: Callable[[float], None] | None = None, token: str | None = None,
    ) -> None:
        """Download the model's missing files. This is the only network access in the app.

        A model that needs Hugging Face authorisation is fetched with `token`, else HF_TOKEN, else the token of
        the Hugging Face login. The token is sent only to the first host of each download and never stored."""
        model = self.model(model_id)
        if not self.licence_accepted(model_id):
            raise GothaError(
                "licence_not_accepted",
                f"Model {model_id} is under {model.licence} ({model.licence_url}); accept the licence before fetching.",
            )
        missing = [f for f in model.files if self._locate(model_id, f) is None]
        headers = {}
        if model.hf_access_page and missing:
            if not (token := _hf_token(token)):
                raise GothaError(
                    "model_token_missing",
                    f"Model {model_id} needs a Hugging Face access token. Request access at {model.hf_access_page}, "
                    "then sign in with the Hugging Face command line or set HF_TOKEN.",
                )
            headers["Authorization"] = f"Bearer {token}"
        total = sum(f.size for f in model.files)
        done = 0
        for model_file in model.files:
            if model_file in missing:
                self._download(model, model_file, headers, lambda n, base=done: progress and progress((base + n) / total))
            done += model_file.size
        if progress:
            progress(1.0)

    def _download(
        self, model: Model, model_file: ModelFile, headers: dict[str, str], advance: Callable[[int], None],
    ) -> None:
        destination = self.root / model.id / model_file.path
        destination.parent.mkdir(parents=True, exist_ok=True)
        download = destination.with_name(destination.name + ".download")
        extracted = destination.with_name(destination.name + ".extract")
        request = urllib.request.Request(model_file.url)
        for name, value in headers.items():
            request.add_unredirected_header(name, value)  # not passed on to a redirect's host
        try:
            if model_file.git_sha1:
                digest = hashlib.sha1(f"blob {model_file.size}\0".encode())
            else:
                digest = hashlib.sha256()
            received = 0
            try:
                with urllib.request.urlopen(request, timeout=60) as response, download.open("wb") as out:
                    while chunk := response.read(_CHUNK):
                        out.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
                        advance(received)
            except urllib.error.HTTPError as error:
                if model.hf_access_page and error.code in (401, 403):
                    raise GothaError(
                        "model_access_denied",
                        f"Hugging Face refused the download of {model.id} (HTTP {error.code}). Request access at "
                        f"{model.hf_access_page} with the account the token belongs to, then try again.",
                    ) from None
                raise GothaError("model_download_failed", f"Could not download {model_file.url}: {error}") from error
            except OSError as error:  # urllib's URLError is an OSError subclass
                raise GothaError("model_download_failed", f"Could not download {model_file.url}: {error}") from error
            found = _lfs_pointer_sha1(digest.hexdigest(), received) if model_file.lfs_pointer_sha1 else digest.hexdigest()
            if found != (model_file.sha256 or model_file.git_sha1 or model_file.lfs_pointer_sha1):
                raise GothaError("model_hash_mismatch", f"{model_file.url} does not match its pinned hash; the file was deleted.")
            if model_file.is_tree:
                shutil.rmtree(extracted, ignore_errors=True)
                self._extract_tree(download, model_file, extracted)
                if _tree_sha256_of(extracted) != model_file.tree_sha256:
                    raise GothaError("model_hash_mismatch", f"{model_file.member} does not match its pinned tree hash; it was deleted.")
                os.replace(extracted, destination)
            elif model_file.member:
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
            if extracted.is_dir():
                shutil.rmtree(extracted, ignore_errors=True)
            else:
                extracted.unlink(missing_ok=True)
            folder = destination.parent
            while folder != self.root and not any(folder.iterdir()):  # a failed download leaves no empty folder
                folder.rmdir()
                folder = folder.parent

    @staticmethod
    def _extract_tree(download: Path, model_file: ModelFile, folder: Path) -> None:
        """Extract every file below the member folder into `folder`, refusing paths that would leave it."""
        folder.mkdir()
        try:
            with zipfile.ZipFile(download) as archive:
                for info in archive.infolist():
                    if info.is_dir() or not info.filename.startswith(model_file.member):
                        continue
                    relative = PurePosixPath(info.filename[len(model_file.member):])
                    # zipfile turns "\" into "/" on Windows only, so the raw name is checked
                    if relative.is_absolute() or ".." in relative.parts or ":" in info.filename or "\\" in info.orig_filename:
                        raise GothaError("model_hash_mismatch", f"{model_file.url} holds an unsafe path: {info.filename}")
                    target = folder.joinpath(*relative.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as member, target.open("wb") as out:
                        shutil.copyfileobj(member, out)
        except zipfile.BadZipFile as error:
            raise GothaError("model_hash_mismatch", f"{model_file.url} is not the expected archive: {error!r}") from error
