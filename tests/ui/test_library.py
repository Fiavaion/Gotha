from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, QStandardPaths

from gotha.errors import GothaError
from gotha.take import Take
from gotha.ui.library import create_take, free_folder, library_dir


def test_free_folder_numbers_from_two(tmp_path):
    assert free_folder(tmp_path, "clip") == tmp_path / "clip"
    (tmp_path / "clip").mkdir()
    assert free_folder(tmp_path, "clip") == tmp_path / "clip-2"
    (tmp_path / "clip-2").mkdir()
    (tmp_path / "clip-3").mkdir()
    assert free_folder(tmp_path, "clip") == tmp_path / "clip-4"


def test_library_defaults_to_documents_gotha(library):
    QSettings("Gotha", "Gotha").remove("takes_dir")
    documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    assert library_dir() == Path(documents) / "Gotha"


def test_library_follows_the_setting(library):
    assert library_dir() == library


def test_create_take_names_the_take_after_the_clip(library):
    first = create_take(Path("somewhere") / "clip.mov")
    second = create_take(Path("elsewhere") / "clip.mp4")
    assert first.folder == library / "clip" and second.folder == library / "clip-2"
    assert Take.open(second.folder).name == "clip"


def test_create_take_reports_an_unwritable_library(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    QSettings("Gotha", "Gotha").setValue("takes_dir", str(blocker))
    with pytest.raises(GothaError) as error:
        create_take(Path("clip.mov"))
    assert error.value.code == "library_unwritable"
