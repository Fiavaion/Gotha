"""Release-gate check of an FBX export in Unreal Engine 5.8 (a development tool, not part of the app).

Imports the FBX onto the MetaHuman skeleton in a scratch project under .scratch/unreal_verify,
fails on any error or warning from the import, checks the key count and length, reads every
frame's pose back and compares each segment's direction with the expected one (5 degree limit).
With --render it also saves front and side PNGs of the MetaHuman body for chosen frames.
Exit code 0 only when everything passes.

Usage: uv run python tools/unreal_verify/verify.py <export.fbx> <expected.json> [--render] [--frames 0,10,20]
The expected file comes from tools/unreal_verify/expected.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from gotha.unreal import SKELETON_ASSET, find_engine, metahuman_skeleton, run_editor, write_project
from gotha.unreal.metahuman import MESH

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / ".scratch" / "unreal_verify"
HERE = Path(__file__).resolve().parent
LIMIT_DEGREES = 5.0
TIMEOUT = 900.0
DESTINATION = "/Game/Verify"
_MESSAGE = re.compile(r"\]\w+: (Warning|Error): ")


def import_problems(log: Path) -> list[str]:
    """Every warning and error the log shows between the import's start and end markers."""
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    begin = next((i for i, line in enumerate(lines) if "GOTHA_BEGIN_IMPORT" in line), None)
    end = next((i for i, line in enumerate(lines) if "GOTHA_END_IMPORT" in line), None)
    if begin is None or end is None:
        return ["the import did not run to its end"]
    return [line for line in lines[begin:end] if _MESSAGE.search(line)]


def _run(engine_binary: Path, project: Path, name: str, job: dict, arguments: list[str]) -> Path:
    job_path = WORK / f"{name}.job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    log = WORK / f"{name}.log"
    run_editor(engine_binary, [str(project), *arguments, "-unattended", "-nopause", "-nosplash"], log, TIMEOUT,
               {**os.environ, "GOTHA_UNREAL_JOB": str(job_path)})
    return log


def worst_angles(skeleton, result: dict, expected: dict) -> dict[str, float]:
    worst = dict.fromkeys(expected["segments"], 0.0)
    for frame, bones in result["poses"].items():
        rotations = np.array([bones[name]["q"] for name in skeleton.names])
        translations = np.array([bones[name]["t"] for name in skeleton.names])
        _, positions = skeleton.globals(rotations, translations)
        for segment, (start, end) in expected["segments"].items():
            u = positions[skeleton.index(end)] - positions[skeleton.index(start)]
            v = np.array(expected["directions"][int(frame)][segment])
            angle = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u), -1.0, 1.0)))
            worst[segment] = max(worst[segment], float(angle))
    return worst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("fbx", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument("--render", action="store_true", help="also save front and side PNGs")
    parser.add_argument("--frames", default="0", help="comma-separated frames to render (default 0)")
    args = parser.parse_args(argv)
    fbx = args.fbx.resolve()
    expected = json.loads(args.expected.read_text(encoding="utf-8"))
    engine = find_engine()
    skeleton = metahuman_skeleton()
    WORK.mkdir(parents=True, exist_ok=True)
    project = WORK / "project" / "Gotha.uproject"
    if not project.is_file():
        write_project(project.parent)
    (project.parent / "Content" / "Verify" / f"{fbx.stem}.uasset").unlink(missing_ok=True)
    out = WORK / "import.json"
    out.unlink(missing_ok=True)
    job = {"fbx": str(fbx), "destination": DESTINATION, "skeleton": SKELETON_ASSET, "bones": list(skeleton.names),
           "frames": list(range(expected["keys"])), "out": str(out)}
    log = _run(engine.editor_cmd, project, "import", job,
               ["-run=pythonscript", f"-script={HERE / 'ue_import.py'}", "-NullRHI", "-stdout", "-FullStdOutLogOutput"])

    failures = [f"import: {line.strip()}" for line in import_problems(log)]
    result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"error": "no result file"}
    if "error" in result:
        failures.append(f"import: {result['error']}")
    else:
        print(f"imported {result['asset']}: {result['num_keys']} keys, {result['length']:.4f} s "
              f"(expected {expected['keys']} keys, {expected['length']:.4f} s at {expected['fps']:g} fps)")
        if result["num_keys"] != expected["keys"] or result["num_frames"] != expected["keys"] - 1:
            failures.append(f"{result['num_keys']} keys and {result['num_frames']} frames, expected {expected['keys']} keys")
        if abs(result["length"] - expected["length"]) > 1e-3:
            failures.append(f"length {result['length']:.4f} s, expected {expected['length']:.4f} s")
        worst = worst_angles(skeleton, result, expected)
        print(f"{'segment':<20} worst angle (degrees)")
        for segment, angle in worst.items():
            print(f"{segment:<20} {angle:8.4f}")
        failures += [f"{segment} is {angle:.2f} degrees off" for segment, angle in worst.items() if angle > LIMIT_DEGREES]

    if args.render and "error" not in result:
        frames = [int(frame) for frame in args.frames.split(",")]
        renders = WORK / "renders"
        shutil.rmtree(renders, ignore_errors=True)
        job = {"animation": result["asset"], "mesh": MESH, "level": f"{DESTINATION}/RenderLevel", "frames": frames, "out": str(renders)}
        _run(engine.editor, project, "render", job, [f"-ExecutePythonScript={HERE / 'ue_render.py'}", "-RenderOffscreen", "-NoSound"])
        for frame in frames:
            for view in ("front", "side"):
                png = renders / f"{fbx.stem}_f{frame:03d}_{view}.png"
                if png.is_file():
                    print(f"rendered {png}")
                else:
                    failures.append(f"no render {png.name}")

    for failure in failures:
        print(f"FAIL {failure}")
    print("PASS" if not failures else f"{len(failures)} failure(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
