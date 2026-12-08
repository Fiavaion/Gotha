"""The take folder, format v1 (see docs/adr/0003-take-folder-and-proxy-video.md)."""

import json
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from gotha.errors import GothaError

FORMAT_VERSION = 1
_TAKE_FILE = "take.json"


def rate_text(rate: Fraction) -> str:
    return f"{rate.numerator}/{rate.denominator}"


@dataclass
class Camera:
    id: str
    source_file: str  # relative POSIX path
    proxy_file: str  # relative POSIX path
    source_name: str  # the original file name, without its folder
    source_sha256: str
    source: dict[str, Any]  # probed facts of the original
    width: int  # proxy
    height: int  # proxy
    frame_count: int  # proxy


class Take:
    def __init__(
        self, folder: Path, name: str, created: str, frame_rate: Fraction | None = None,
        slate: str = "", cameras: list[Camera] | None = None,
    ) -> None:
        self.folder = folder
        self.name = name
        self.created = created
        self.frame_rate = frame_rate
        self.slate = slate
        self.cameras = cameras if cameras is not None else []

    @property
    def video_dir(self) -> Path:
        return self.folder / "video"

    @property
    def keypoints2d_dir(self) -> Path:
        return self.folder / "keypoints2d"

    @property
    def solve_dir(self) -> Path:
        return self.folder / "solve"

    @property
    def export_dir(self) -> Path:
        return self.folder / "export"

    @classmethod
    def create(cls, folder: str | Path, name: str) -> "Take":
        folder = Path(folder)
        if (folder / _TAKE_FILE).exists():
            raise GothaError("take_exists", f"{folder} already holds a take.")
        take = cls(folder, name, datetime.now(UTC).isoformat(timespec="seconds"))
        for sub in (take.video_dir, take.keypoints2d_dir, take.solve_dir, take.export_dir):
            sub.mkdir(parents=True, exist_ok=True)
        take.save()
        return take

    @classmethod
    def open(cls, folder: str | Path) -> "Take":
        folder = Path(folder)
        path = folder / _TAKE_FILE
        if not path.is_file():
            raise GothaError("take_not_found", f"No take found in {folder}.")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["format_version"] != FORMAT_VERSION:
                raise GothaError(
                    "take_version_unsupported",
                    f"Take format version {data['format_version']} is not supported.",
                )
            rate = data["frame_rate"]
            return cls(
                folder, data["name"], data["created"],
                Fraction(rate) if rate else None, data["slate"],
                [Camera(**camera) for camera in data["cameras"]],
            )
        except (ValueError, KeyError, TypeError) as error:
            raise GothaError("take_invalid", f"{path} is not a valid take file: {error!r}") from error

    def next_camera_id(self) -> str:
        used = {camera.id for camera in self.cameras}
        number = 1
        while f"cam{number:02d}" in used:
            number += 1
        return f"cam{number:02d}"

    def save(self) -> None:
        data = {
            "format_version": FORMAT_VERSION,
            "name": self.name,
            "created": self.created,
            "frame_rate": None if self.frame_rate is None else rate_text(self.frame_rate),
            "slate": self.slate,
            "cameras": [asdict(camera) for camera in self.cameras],
        }
        path = self.folder / _TAKE_FILE
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(temp, path)
