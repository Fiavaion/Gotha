from pathlib import Path

import pytest

from gotha.files import write_atomic


def test_a_write_replaces_the_file(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("old", encoding="utf-8")
    write_atomic(path, lambda temp: temp.write_text("new", encoding="utf-8"))
    assert path.read_text(encoding="utf-8") == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]


def test_a_failing_writer_leaves_the_old_file_and_no_temporary_file(tmp_path):
    path = tmp_path / "data.json"
    path.write_text("old", encoding="utf-8")

    def fail(temp: Path) -> None:
        temp.write_text("half", encoding="utf-8")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        write_atomic(path, fail)
    assert path.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]
