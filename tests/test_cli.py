import pytest

from gotha import __version__
from gotha.cli import main
from gotha.take import Take


def test_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_import_creates_take_and_imports(tmp_path, clips, capsys):
    folder = tmp_path / "take"
    assert main(["import", str(clips["cfr"]), "--take", str(folder), "--name", "demo"]) == 0
    take = Take.open(folder)
    assert take.name == "demo"
    assert [camera.id for camera in take.cameras] == ["cam01"]
    assert "cam01" in capsys.readouterr().out
    assert main(["import", str(clips["cfr"]), "--take", str(folder)]) == 0
    assert [camera.id for camera in Take.open(folder).cameras] == ["cam01", "cam02"]


def test_import_error_returns_one(tmp_path, ffmpeg, capsys):
    assert main(["import", str(tmp_path / "nope.mp4"), "--take", str(tmp_path / "take")]) == 1
    assert "error [source_not_found]:" in capsys.readouterr().err


def test_gui_command_starts_the_interface(monkeypatch):
    monkeypatch.setattr("gotha.ui.app.main", lambda: 3)
    assert main(["gui"]) == 3
