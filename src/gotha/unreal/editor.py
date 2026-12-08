"""Find Unreal Engine 5.8 and run its editor without a window."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from gotha.errors import GothaError

LAUNCHER_FILE = Path(r"C:\ProgramData\Epic\UnrealEngineLauncher\LauncherInstalled.dat")
LAUNCHER_APP = "UE_5.8"
VERSION = (5, 8)
PLUGINS = ("PythonScriptPlugin", "EditorScriptingUtilities", "MetaHumanCharacter")
_BINARIES = Path("Engine", "Binaries", "Win64")
_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


@dataclass(frozen=True)
class Engine:
    root: Path  # the folder holding Engine/
    version: str

    @property
    def editor_cmd(self) -> Path:
        """The editor for commandlets and scripts, with no user interface."""
        return self.root / _BINARIES / "UnrealEditor-Cmd.exe"

    @property
    def editor(self) -> Path:
        """The full editor, used for off-screen rendering."""
        return self.root / _BINARIES / "UnrealEditor.exe"


def _launcher_location() -> Path | None:
    try:
        entries = json.loads(LAUNCHER_FILE.read_text(encoding="utf-8"))["InstallationList"]
        return next((Path(entry["InstallLocation"]) for entry in entries if entry.get("AppName") == LAUNCHER_APP), None)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def find_engine() -> Engine:
    """The engine in GOTHA_UNREAL, else the Epic launcher's Unreal Engine 5.8."""
    root = Path(override) if (override := os.environ.get("GOTHA_UNREAL")) else _launcher_location()
    if root is None:
        raise GothaError("unreal_missing", f"Unreal Engine 5.8 is not installed: {LAUNCHER_FILE} lists no {LAUNCHER_APP} and GOTHA_UNREAL is not set.")
    try:
        build = json.loads((root / "Engine" / "Build" / "Build.version").read_text(encoding="utf-8"))
        found = (build["MajorVersion"], build["MinorVersion"])
        engine = Engine(root, f"{build['MajorVersion']}.{build['MinorVersion']}.{build['PatchVersion']}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise GothaError("unreal_missing", f"{root} is not an Unreal Engine folder: {error!r}") from error
    if found != VERSION or not engine.editor_cmd.is_file():
        raise GothaError("unreal_missing", f"{root} holds Unreal Engine {engine.version}, not 5.8 with its editor.")
    return engine


def write_project(folder: Path) -> Path:
    """A minimal project with Python scripting and the MetaHuman plugin; returns its .uproject."""
    folder.mkdir(parents=True, exist_ok=True)
    project = folder / "Gotha.uproject"
    project.write_text(json.dumps({
        "FileVersion": 3,
        "EngineAssociation": f"{VERSION[0]}.{VERSION[1]}",
        "Plugins": [{"Name": name, "Enabled": True} for name in PLUGINS],
    }, indent=2), encoding="utf-8")
    return project


def log_tail(log: Path, lines: int = 20) -> str:
    try:
        return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return f"(no log at {log})"


def _stop(process: subprocess.Popen) -> None:
    """Stop the process and everything it started."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, creationflags=_NO_WINDOW)
    else:
        process.kill()
    process.wait(timeout=30)


def run_editor(executable: Path, arguments: list[str], log: Path, timeout: float, env: dict[str, str] | None = None) -> int:
    """Run an editor binary with no window and its log in `log`; returns its exit code. On a
    timeout the process tree is stopped and `unreal_failed` is raised with the log's end."""
    log.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [str(executable), *arguments, f"-abslog={log}"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW, env=env,
    )
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        raise GothaError("unreal_failed", f"Unreal Engine did not finish within {timeout:.0f} s. End of its log:\n{log_tail(log)}") from None
    finally:
        if process.poll() is None:
            _stop(process)
