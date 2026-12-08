"""The takes library: the folder that holds the takes the app creates from imported clips."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths

from gotha.errors import GothaError
from gotha.take import Take


def library_dir() -> Path:
    default = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)) / "Gotha"
    return Path(QSettings("Gotha", "Gotha").value("takes_dir", str(default), type=str))


def free_folder(library: Path, name: str) -> Path:
    """`library/name`, or `library/name-2`, `name-3` and so on when that is taken."""
    folder, number = library / name, 1
    while folder.exists():
        number += 1
        folder = library / f"{name}-{number}"
    return folder


def create_take(source: Path) -> Take:
    """Create an empty take named after the clip in the takes library."""
    folder = free_folder(library_dir(), source.stem)
    try:
        return Take.create(folder, source.stem)
    except OSError as error:
        raise GothaError("library_unwritable", f"Cannot create the take folder {folder}: {error}") from error
