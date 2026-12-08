"""The MetaHuman body skeleton, read once from the user's own Unreal Engine (ADR-0004).

It is Epic's data, so it is never shipped: the editor is run headless on a temporary project
to dump it, and the result is kept in the app's data folder.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from gotha.appdata import data_dir
from gotha.errors import GothaError
from gotha.files import write_atomic
from gotha.retarget import METAHUMAN_BONES, TargetSkeleton
from gotha.unreal.editor import find_engine, log_tail, run_editor, write_project

MESH = "/MetaHumanCharacter/Body/IdentityTemplate/SKM_Body"
SKELETON_ASSET = "/MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel"
FORMAT_VERSION = 1
TIMEOUT = 900.0  # seconds; a first launch takes about 30
_SCRIPT = Path(__file__).with_name("dump_skeleton.py")


def cache_path() -> Path:
    return data_dir() / "skeletons" / "metahuman_body.json"


def _from_cache(path: Path) -> TargetSkeleton | None:
    """The cached skeleton, or None when there is none or it is damaged."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        skeleton = TargetSkeleton.from_json(data)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if data.get("format_version") != FORMAT_VERSION or set(skeleton.names) != set(METAHUMAN_BONES):
        return None
    return skeleton


def _from_dump(dump: dict[str, Any]) -> TargetSkeleton:
    """Check the editor's dump and turn it into a skeleton; ValueError says what is wrong."""
    if not str(dump.get("mesh_skeleton", "")).startswith(SKELETON_ASSET):
        raise ValueError(f"{MESH} uses skeleton {dump.get('mesh_skeleton')!r}, not {SKELETON_ASSET}")
    bones = dump["bones"]
    names = [bone["name"] for bone in bones]
    if missing := sorted(set(METAHUMAN_BONES) - set(names)):
        raise ValueError(f"bones missing: {missing}")
    if len(names) != len(METAHUMAN_BONES):
        raise ValueError(f"{len(names)} bones dumped, expected {len(METAHUMAN_BONES)}")
    if not np.allclose([bone["scale"] for bone in bones], 1.0, atol=1e-4):
        raise ValueError("a bone has a rest scale other than 1")
    return TargetSkeleton.from_json({"bones": bones})


def metahuman_skeleton(progress: Callable[[float], None] | None = None) -> TargetSkeleton:
    """The cached skeleton, read from Unreal Engine 5.8 the first time (about half a minute)."""
    path = cache_path()
    if (cached := _from_cache(path)) is not None:
        return cached
    engine = find_engine()
    if progress:
        progress(0.0)
    with tempfile.TemporaryDirectory(prefix="gotha-unreal-", ignore_cleanup_errors=True) as temp:
        folder = Path(temp)
        project = write_project(folder / "project")
        script = folder / _SCRIPT.name
        shutil.copyfile(_SCRIPT, script)
        out, log, job = folder / "dump.json", folder / "dump.log", folder / "job.json"
        job.write_text(json.dumps({"mesh": MESH, "bones": list(METAHUMAN_BONES), "out": str(out)}), encoding="utf-8")
        code = run_editor(
            engine.editor_cmd,
            [str(project), "-run=pythonscript", f"-script={script}", "-unattended", "-nopause", "-nosplash",
             "-NullRHI", "-stdout", "-FullStdOutLogOutput"],
            log, TIMEOUT, {**os.environ, "GOTHA_UNREAL_JOB": str(job)},
            (lambda: progress(0.0)) if progress else None,  # a cancel raises from progress and stops the editor
        )
        try:
            skeleton = _from_dump(json.loads(out.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise GothaError(
                "unreal_failed",
                f"Unreal Engine {engine.version} (exit code {code}) did not give the MetaHuman skeleton: {error}\n"
                f"End of its log:\n{log_tail(log)}",
            ) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"format_version": FORMAT_VERSION, "engine_version": engine.version, "mesh": MESH,
              "skeleton": SKELETON_ASSET, **skeleton.to_json()}
    write_atomic(path, lambda temp: temp.write_text(json.dumps(record, indent=1), encoding="utf-8"))
    if progress:
        progress(1.0)
    return skeleton
