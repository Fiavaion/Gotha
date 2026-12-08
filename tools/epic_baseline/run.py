"""Epic baseline: solve one clip with Epic's MetaHuman markerless body tracker, headless.

M0 keeps Epic's result for each test clip as the baseline that Gotha's own solve is compared
against. This tool produces it with one command and no clicks in the editor:

    uv run python tools/epic_baseline/run.py <clip.mp4|.mov> <out_dir> [--body-height-cm N] [--keep-work]

It writes `<out_dir>/<name>_epic_metahuman.fbx` (the body animation on the stock MetaHuman body
skeleton, `/MetaHumanCharacter/Body/IdentityTemplate/SKM_Body`) and `<out_dir>/summary.json`.
The output is a comparison baseline made by Epic's software. It is never committed.

Needs: Unreal Engine 5.8 with the MetaHuman plugins (MetaHuman Animator and the MetaHuman
Animator Markerless Motion Capture plugin), a GPU that runs D3D12 (Epic refuses to process on
any other RHI), and FFmpeg with ffprobe beside it. The engine is found as `gotha.unreal.editor`
finds it (GOTHA_UNREAL, else the Epic launcher); FFmpeg as `gotha.ingest.tools` finds it.

How: a throwaway Unreal project is written to `<out_dir>/epic_baseline_work/`, and the
pythonscript commandlet runs `ue_baseline.py` in it with a real RHI (`-AllowCommandletRendering`,
no `-NullRHI`). The clip goes through Capture Manager's mono-video ingest (frames cached as PNG
in the work folder; ffprobe reads the frame rate), a MetaHuman Performance with mono footage
solves the body, the body is exported onto the performer skeleton and IK-retargeted onto the
stock MetaHuman body with Epic's own retargeter (`RTG_MH_IKRig`), then exported to FBX. The work
folder is deleted on success unless --keep-work; on failure it is kept for its log.

Settings and why:
- Body tracking on, face tracking off: Gotha leaves the face to Epic's face solvers.
- Body height: Epic's automatic estimate, unless --body-height-cm is given (Epic advises
  145-190 cm).
- Frame range: the whole clip. Detection 0.7, tracking 0.5, foot locking and the preview pass
  on, unsolved frames hold the last solved frame: Epic's defaults, so the baseline is Epic's
  out-of-the-box result.
- Export skeleton: the performer skeleton, then retargeted. Epic's direct "existing skeleton"
  export needs a source mesh that only the editor's own window can set.
- Frame cache as PNG, so no compression is added before Epic's tracker sees the clip.

GPU memory is read with nvidia-smi, when present, every two seconds. The readings are
whole-GPU memory in use, so other programs on the same GPU are included.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from gotha.errors import GothaError
from gotha.ingest.tools import locate, no_window
from gotha.unreal.editor import VERSION, Engine, find_engine, log_tail, run_editor

SCRIPT = Path(__file__).resolve().parent / "ue_baseline.py"
WORK = "epic_baseline_work"
PLUGINS = ("PythonScriptPlugin", "EditorScriptingUtilities", "MetaHumanCharacter", "MetaHuman",
           "MetaHumanCoreTech", "CaptureManagerEditor", "IKRig", "MetaHumanBodyTracker")
TIMEOUT_S = 4 * 3600  # a 150-frame clip solved in about 4 minutes; a 60-second clip takes far longer
GPU_POLL_S = 2.0


def asset_name(clip: Path) -> str:
    """The clip's file name as an Unreal asset name: letters, digits and underscores only."""
    return re.sub(r"[^A-Za-z0-9_]", "_", clip.stem) or "clip"


def write_project(folder: Path) -> Path:
    """A content-only project with the plugins the tracker needs; returns its .uproject."""
    folder.mkdir(parents=True, exist_ok=True)
    project = folder / "EpicBaseline.uproject"
    project.write_text(json.dumps({
        "FileVersion": 3,
        "EngineAssociation": f"{VERSION[0]}.{VERSION[1]}",
        "Plugins": [{"Name": name, "Enabled": True} for name in PLUGINS],
    }, indent=2), encoding="utf-8")
    return project


def arguments(project: Path) -> list[str]:
    """The commandlet arguments after the editor binary (run_editor adds -abslog)."""
    return [str(project), "-run=pythonscript", f"-script={SCRIPT}", "-AllowCommandletRendering",
            "-unattended", "-nopause", "-nosplash", "-stdout", "-FullStdOutLogOutput"]


def environment(base: dict[str, str], clip: Path, out: Path, work: Path, ffmpeg: str,
                body_height_cm: float | None) -> dict[str, str]:
    """The variables ue_baseline.py reads, added to `base`."""
    return {**base,
            "GOTHA_BASELINE_CLIP": clip.as_posix(),
            "GOTHA_BASELINE_OUT": out.as_posix(),
            "GOTHA_BASELINE_NAME": asset_name(clip),
            "GOTHA_BASELINE_MEDIA": (work / "media").as_posix(),
            "GOTHA_BASELINE_FFMPEG": Path(ffmpeg).as_posix(),
            "GOTHA_BASELINE_BODY_HEIGHT": "" if body_height_cm is None else str(body_height_cm)}


def failure(summary: dict | None, exit_code: int) -> str | None:
    """Why the run failed, or None if it succeeded."""
    if summary is None:
        return f"Unreal exited with code {exit_code} and wrote no summary."
    if not summary.get("ok"):
        return summary.get("error") or "The baseline script reported a failure without a reason."
    if exit_code != 0:
        return f"Unreal exited with code {exit_code}."
    return None


def read_summary(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def gpu_used_mib() -> int | None:
    """Whole-GPU memory in use on the first GPU, or None without nvidia-smi."""
    if not (smi := shutil.which("nvidia-smi")):
        return None
    try:
        result = subprocess.run([smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10, check=True, **no_window())
        return int(result.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class GpuPeak(threading.Thread):
    """Samples gpu_used_mib() until stopped."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.before = gpu_used_mib()
        self.peak = self.before
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.wait(GPU_POLL_S):
            if (used := gpu_used_mib()) is not None:
                self.peak = used if self.peak is None else max(self.peak, used)

    def stop(self) -> None:
        self._stop_event.set()
        self.join()


def baseline(clip: Path, out: Path, body_height_cm: float | None, keep_work: bool, engine: Engine) -> dict:
    ffmpeg = locate("ffmpeg")
    if not Path(locate("ffprobe")).parent.samefile(Path(ffmpeg).parent):
        raise GothaError("ffmpeg_missing", "Capture Manager needs ffprobe in the same folder as ffmpeg.")
    out.mkdir(parents=True, exist_ok=True)
    work = out / WORK
    shutil.rmtree(work, ignore_errors=True)
    (out / "summary.json").unlink(missing_ok=True)
    project = write_project(work)
    log = work / "unreal.log"
    gpu = GpuPeak()
    gpu.start()
    started = time.time()
    try:
        exit_code = run_editor(engine.editor_cmd, arguments(project), log, TIMEOUT_S,
                               environment(dict(os.environ), clip, out, work, ffmpeg, body_height_cm))
    finally:
        gpu.stop()
    summary = read_summary(out / "summary.json")
    if reason := failure(summary, exit_code):
        raise GothaError("baseline_failed", f"{reason}\nWork folder kept: {work}\nEnd of the Unreal log:\n{log_tail(log)}")
    summary.update({
        "engine_version": engine.version,
        "wall_time_s": round(time.time() - started, 1),
        "gpu_memory_whole_gpu_mib": {"before": gpu.before, "peak": gpu.peak},
    })
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not keep_work:
        shutil.rmtree(work)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clip", type=Path, help="the video clip (.mp4 or .mov)")
    parser.add_argument("out", type=Path, help="folder for the FBX and summary.json")
    parser.add_argument("--body-height-cm", type=float, help="the performer's height; default: Epic's estimate")
    parser.add_argument("--keep-work", action="store_true", help="keep the Unreal work folder after success")
    args = parser.parse_args(argv)
    clip = args.clip.resolve()
    if not clip.is_file():
        print(f"error: no clip at {clip}", file=sys.stderr)
        return 1
    try:
        summary = baseline(clip, args.out.resolve(), args.body_height_cm, args.keep_work, find_engine())
    except GothaError as error:
        print(f"error: {error.message}", file=sys.stderr)
        return 1
    print(f"wrote {args.out.resolve() / summary['fbx']}: {summary['frames_solved']}/{summary['frames']} frames solved "
          f"in {summary['wall_time_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
