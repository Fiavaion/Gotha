import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from mhr_motion import build_target, metahuman_spec

from gotha.errors import GothaError
from gotha.unreal import Engine, cache_path, find_engine, metahuman_skeleton, run_editor
from gotha.unreal import metahuman as metahuman_module


def _engine(folder: Path, minor: int = 8) -> Path:
    binaries = folder / "Engine" / "Binaries" / "Win64"
    binaries.mkdir(parents=True)
    (binaries / "UnrealEditor-Cmd.exe").write_bytes(b"")
    (folder / "Engine" / "Build" / "Build.version").parent.mkdir(parents=True)
    (folder / "Engine" / "Build" / "Build.version").write_text(json.dumps({"MajorVersion": 5, "MinorVersion": minor, "PatchVersion": 4}))
    return folder


@pytest.fixture
def no_engine(tmp_path, monkeypatch):
    monkeypatch.delenv("GOTHA_UNREAL", raising=False)
    monkeypatch.setattr("gotha.unreal.editor.LAUNCHER_FILE", tmp_path / "LauncherInstalled.dat")
    return tmp_path / "LauncherInstalled.dat"


@pytest.fixture
def data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "appdata"))
    return tmp_path / "appdata"


def test_the_engine_is_found_from_the_environment(tmp_path, no_engine, monkeypatch):
    root = _engine(tmp_path / "UE")
    monkeypatch.setenv("GOTHA_UNREAL", str(root))
    engine = find_engine()
    assert engine == Engine(root, "5.8.4")
    assert engine.editor_cmd.is_file()


def test_the_engine_is_found_from_the_epic_launcher(tmp_path, no_engine):
    root = _engine(tmp_path / "Epic Games" / "UE_5.8")
    no_engine.write_text(json.dumps({"InstallationList": [
        {"InstallLocation": str(tmp_path / "elsewhere"), "AppName": "QuixelBridge_5.8"},
        {"InstallLocation": str(root), "AppName": "UE_5.8"},
    ]}))
    assert find_engine().root == root


def test_no_engine_is_unreal_missing(no_engine):
    with pytest.raises(GothaError) as error:
        find_engine()
    assert error.value.code == "unreal_missing"


def test_another_engine_version_is_unreal_missing(tmp_path, no_engine, monkeypatch):
    monkeypatch.setenv("GOTHA_UNREAL", str(_engine(tmp_path / "UE", minor=7)))
    with pytest.raises(GothaError) as error:
        find_engine()
    assert error.value.code == "unreal_missing"


def test_the_cached_skeleton_is_used_without_starting_anything(data_folder, no_engine, monkeypatch):
    skeleton = build_target(metahuman_spec())
    cache_path().parent.mkdir(parents=True)
    cache_path().write_text(json.dumps({"format_version": 1, "engine_version": "5.8.4", **skeleton.to_json()}))

    def refuse(*args, **kwargs):
        raise AssertionError("a process was started")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    loaded = metahuman_skeleton()
    assert loaded.names == skeleton.names and np.allclose(loaded.translations, skeleton.translations)


def _fake_editor(dump):
    """Stands in for run_editor: writes `dump` where the job asks and remembers the job's folder."""
    seen = {}

    def run(executable, arguments, log, timeout, env, tick):
        seen["tick"] = tick
        job = json.loads(Path(env["GOTHA_UNREAL_JOB"]).read_text(encoding="utf-8"))
        seen["folder"] = Path(env["GOTHA_UNREAL_JOB"]).parent
        seen["project"] = Path(arguments[0])
        log.write_text("the end of the log\n")
        Path(job["out"]).write_text(json.dumps(dump(job)))
        return 0

    return run, seen


def _dump(skeleton):
    bones = skeleton.to_json()["bones"]
    for bone in bones:
        bone["scale"] = [1.0, 1.0, 1.0]
    return {"mesh_skeleton": metahuman_module.SKELETON_ASSET + ".metahuman_base_skel", "bones": bones}


def test_the_first_time_the_skeleton_is_read_from_unreal_and_kept(tmp_path, data_folder, monkeypatch):
    skeleton = build_target(metahuman_spec())
    run, seen = _fake_editor(lambda job: _dump(skeleton))
    monkeypatch.setattr(metahuman_module, "find_engine", lambda: Engine(tmp_path, "5.8.4"))
    monkeypatch.setattr(metahuman_module, "run_editor", run)
    assert metahuman_skeleton().names == skeleton.names
    assert seen["project"].suffix == ".uproject" and seen["tick"] is None
    assert not seen["folder"].exists()  # the temporary project is removed
    cached = json.loads(cache_path().read_text(encoding="utf-8"))
    assert cached["engine_version"] == "5.8.4" and len(cached["bones"]) == 64


def test_the_progress_callable_is_the_editor_tick_so_a_cancel_reaches_it(tmp_path, data_folder, monkeypatch):
    skeleton = build_target(metahuman_spec())
    run, seen = _fake_editor(lambda job: _dump(skeleton))
    monkeypatch.setattr(metahuman_module, "find_engine", lambda: Engine(tmp_path, "5.8.4"))
    monkeypatch.setattr(metahuman_module, "run_editor", run)
    reported = []
    metahuman_skeleton(reported.append)
    count = len(reported)
    seen["tick"]()
    assert reported[count:] == [0.0]


def test_a_bad_dump_is_unreal_failed_with_the_log(tmp_path, data_folder, monkeypatch):
    skeleton = build_target(metahuman_spec())

    def short(job):
        dump = _dump(skeleton)
        dump["bones"] = dump["bones"][:-1]
        return dump

    run, _ = _fake_editor(short)
    monkeypatch.setattr(metahuman_module, "find_engine", lambda: Engine(tmp_path, "5.8.4"))
    monkeypatch.setattr(metahuman_module, "run_editor", run)
    with pytest.raises(GothaError) as error:
        metahuman_skeleton()
    assert error.value.code == "unreal_failed" and "the end of the log" in error.value.message
    assert not cache_path().exists()


def _sleeper(marker: Path) -> list[str]:
    """Arguments for a Python child that writes its process id to `marker`, then sleeps for two minutes."""
    return ["-c", f"import os, time; open({str(marker)!r}, 'w').write(str(os.getpid())); time.sleep(120)"]


def _assert_ended(marker: Path) -> None:
    pid = int(marker.read_text())
    if sys.platform == "win32":
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        assert str(pid) not in listed
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_an_editor_that_does_not_finish_is_stopped(tmp_path):
    marker = tmp_path / "pid"
    with pytest.raises(GothaError) as error:
        run_editor(Path(sys.executable), _sleeper(marker), tmp_path / "editor.log", timeout=5)
    assert error.value.code == "unreal_failed"
    _assert_ended(marker)


def test_a_tick_that_raises_stops_the_editor_and_passes_the_exception_on(tmp_path):
    marker = tmp_path / "pid"
    calls = []

    class Cancelled(Exception):
        pass

    def tick():
        calls.append(time.monotonic())
        if len(calls) == 2:
            while not marker.is_file():  # the child has started and recorded its id
                time.sleep(0.05)
            raise Cancelled

    started = time.monotonic()
    with pytest.raises(Cancelled):
        run_editor(Path(sys.executable), _sleeper(marker), tmp_path / "editor.log", timeout=60, tick=tick)
    assert len(calls) == 2 and time.monotonic() - started < 30
    _assert_ended(marker)
