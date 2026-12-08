"""The Epic baseline launcher's pure parts: names, project, command line, environment, failure handling."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "epic_baseline" / "run.py"
_spec = importlib.util.spec_from_file_location("epic_baseline_run", _TOOL)
run = importlib.util.module_from_spec(_spec)
sys.modules["epic_baseline_run"] = run
_spec.loader.exec_module(run)


@pytest.mark.parametrize(("file", "name"), [
    ("jj150.mp4", "jj150"),
    ("IMG 0042 (1).MOV", "IMG_0042__1_"),
    ("caoimhín-léim.mp4", "caoimh_n_l_im"),
    ("....mp4", "___"),
])
def test_asset_name_keeps_only_letters_digits_underscores(file, name):
    assert run.asset_name(Path(file)) == name


def test_project_enables_the_tracker_plugins(tmp_path):
    project = run.write_project(tmp_path / "work", run.PLUGINS)
    content = json.loads(project.read_text(encoding="utf-8"))
    assert project.suffix == ".uproject"
    assert content["EngineAssociation"] == "5.8"
    enabled = {plugin["Name"] for plugin in content["Plugins"] if plugin["Enabled"]}
    assert {"PythonScriptPlugin", "MetaHuman", "MetaHumanBodyTracker", "CaptureManagerEditor",
            "MetaHumanCharacter", "IKRig"} <= enabled


def test_command_line_uses_a_real_rhi(tmp_path):
    project = tmp_path / "work" / "EpicBaseline.uproject"
    args = run.arguments(project)
    assert args[0] == str(project)
    assert "-run=pythonscript" in args
    assert f"-script={run.SCRIPT}" in args and run.SCRIPT.is_file()
    assert "-AllowCommandletRendering" in args
    assert "-NullRHI" not in args


def test_environment_passes_paths_and_optional_height(tmp_path):
    clip = tmp_path / "my clip.mp4"
    env = run.environment({"KEEP": "1"}, clip, tmp_path / "out", tmp_path / "out" / "w", "ff/ffmpeg.exe", None)
    assert env["KEEP"] == "1"
    assert env["GOTHA_BASELINE_NAME"] == "my_clip"
    assert env["GOTHA_BASELINE_CLIP"] == clip.as_posix()
    assert env["GOTHA_BASELINE_MEDIA"].endswith("/w/media")
    assert env["GOTHA_BASELINE_BODY_HEIGHT"] == ""
    env = run.environment({}, clip, tmp_path, tmp_path, "ffmpeg", 172.5)
    assert env["GOTHA_BASELINE_BODY_HEIGHT"] == "172.5"


def test_failure_reasons():
    assert "no summary" in run.failure(None, 1)
    assert run.failure({"ok": False, "error": "Traceback: boom"}, 1) == "Traceback: boom"
    assert "without a reason" in run.failure({"ok": False}, 0)
    assert "code 3" in run.failure({"ok": True}, 3)
    assert run.failure({"ok": True}, 0) is None


def test_read_summary_tolerates_missing_or_broken_files(tmp_path):
    assert run.read_summary(tmp_path / "summary.json") is None
    (tmp_path / "summary.json").write_text("{not json", encoding="utf-8")
    assert run.read_summary(tmp_path / "summary.json") is None
    (tmp_path / "summary.json").write_text('{"ok": true}', encoding="utf-8")
    assert run.read_summary(tmp_path / "summary.json") == {"ok": True}
