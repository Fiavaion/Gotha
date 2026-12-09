"""Runs inside Unreal Editor (pythonscript commandlet), started by run.py: solves one clip with
Epic's markerless body tracker, retargets the body onto the stock MetaHuman and exports FBX.

Inputs are environment variables set by run.py: GOTHA_BASELINE_CLIP, GOTHA_BASELINE_OUT,
GOTHA_BASELINE_NAME, GOTHA_BASELINE_MEDIA, GOTHA_BASELINE_FFMPEG, GOTHA_BASELINE_BODY_HEIGHT
(empty for Epic's automatic body height). Writes <out>/summary.json whether or not it succeeds.
"""

import json
import os
import time
import traceback

import unreal

CLIP = os.environ["GOTHA_BASELINE_CLIP"]
OUT = os.environ["GOTHA_BASELINE_OUT"]
NAME = os.environ["GOTHA_BASELINE_NAME"]
MEDIA = os.environ["GOTHA_BASELINE_MEDIA"]
FFMPEG = os.environ["GOTHA_BASELINE_FFMPEG"]
BODY_HEIGHT = os.environ.get("GOTHA_BASELINE_BODY_HEIGHT", "")

PACKAGE = "/Game/Baseline/" + NAME
METAHUMAN_BODY = "/MetaHumanCharacter/Body/IdentityTemplate/SKM_Body.SKM_Body"
# The retargeter the Performance editor itself uses for body export.
RETARGETER = "/MetaHumanBodyTracker/RTG_MH_IKRig.RTG_MH_IKRig"
SETTINGS = ("body_tracking", "face_tracking", "auto_body_height", "body_height", "body_detection_confidence",
            "body_tracking_confidence", "enable_foot_locking", "skip_preview", "start_frame_to_process",
            "end_frame_to_process")

summary = {"clip": os.path.basename(CLIP), "steps": {}}


def plain(value):
    """An Unreal value as JSON: enums by name, floats rounded."""
    if hasattr(value, "name") and not isinstance(value, (bool, int, float, str)):
        return value.name
    return round(value, 4) if isinstance(value, float) else value


def timed(step, started):
    summary["steps"][step] = round(time.time() - started, 1)
    unreal.log(f"GOTHA {step} {summary['steps'][step]} s")


def ingest():
    """Mono-video ingest through Capture Manager, with its frame cache in the work folder and
    ffprobe reading the clip (its built-in probe can leave the frame rate at 0)."""
    settings = unreal.get_default_object(unreal.CaptureManagerEditorSettings)
    media = unreal.DirectoryPath()
    media.path = MEDIA + "/{slate}_{take}"
    settings.set_editor_property("media_directory", media)
    encoder = unreal.FilePath()
    encoder.file_path = FFMPEG
    settings.set_editor_property("third_party_encoder", encoder)
    settings.set_editor_property("enable_third_party_encoder", True)
    params = unreal.CaptureManagerConversionParams()
    params.image_format = unreal.CaptureManagerImageFormat.PNG  # lossless, so the baseline sees the clip as is
    capture, error = unreal.CaptureManagerIngestBlueprintLibrary.ingest_mono_video_sync(CLIP, "", NAME, 1, params)
    if capture is None:
        raise RuntimeError(f"Capture Manager could not ingest the clip: {error}")
    rate = capture.get_editor_property("metadata").get_editor_property("frame_rate")
    if rate < 1e-3:
        raise RuntimeError("Capture Manager read no frame rate from the clip.")
    summary["frame_rate"] = round(rate, 4)
    return capture


def performance(capture):
    perf = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        NAME + "_Performance", PACKAGE, unreal.MetaHumanPerformance, unreal.MetaHumanPerformanceFactoryNew())
    perf.set_editor_property("input_type", unreal.DataInputType.MONO_FOOTAGE)
    perf.set_editor_property("footage_capture_data", capture)
    perf.set_editor_property("body_tracking", True)  # goes through SetBodyTracking
    perf.set_editor_property("face_tracking", False)  # face is left to Epic's face solvers
    if BODY_HEIGHT:
        perf.set_editor_property("auto_body_height", False)
        perf.set_editor_property("body_height", float(BODY_HEIGHT))
    perf.set_editor_property("skip_diagnostics", True)
    summary["settings"] = {key: plain(perf.get_editor_property(key)) for key in SETTINGS}
    return perf


def solve(perf):
    perf.set_blocking_processing(True)
    result = perf.start_pipeline()
    if result != unreal.StartPipelineErrorType.NONE:
        raise RuntimeError(f"The body tracker did not start: {plain(result)}")
    # get_number_of_processed_frames() counts face frames only, so count frames with body bones.
    frames = perf.get_animation_data(0, -1)
    summary["frames"] = len(frames)
    summary["frames_solved"] = sum(1 for frame in frames if len(frame.get_editor_property("body_animation_data")))
    if not summary["frames_solved"]:
        raise RuntimeError("The body tracker solved no frames.")


def export(perf):
    """Body onto the performer skeleton (ExistingSkeleton needs SourceSkeletalMesh, which a
    script cannot set), then an IK retarget onto the stock MetaHuman body."""
    settings = unreal.MetaHumanPerformanceExportAnimationSettings()
    settings.show_export_dialog = False
    settings.package_path = PACKAGE
    settings.asset_name = f"AS_{NAME}_Performer"
    settings.export_range = unreal.PerformanceExportRange.PROCESSING_RANGE
    settings.export_face = False
    settings.export_body = True
    settings.export_skeleton = unreal.PerformanceExportSkeleton.PERFORMER_SKELETON
    performer = unreal.MetaHumanPerformanceExportUtils.export_animation_sequence(perf, settings)
    performer_mesh = settings.get_editor_property("target_skeleton_or_skeletal_mesh")
    if not performer or not isinstance(performer_mesh, unreal.SkeletalMesh):
        raise RuntimeError("The performance export produced no body animation.")
    inputs = unreal.IKRetargetBatchOperationInputs()
    inputs.assets_to_retarget = [unreal.EditorAssetLibrary.find_asset_data(performer.get_path_name())]
    inputs.source_mesh = performer_mesh
    inputs.target_mesh = unreal.load_asset(METAHUMAN_BODY)
    inputs.ik_retarget_asset = unreal.load_asset(RETARGETER)
    inputs.search, inputs.replace = "_Performer", "_MetaHuman"
    inputs.target_path = PACKAGE
    inputs.include_referenced_assets = False
    inputs.overwrite_existing_files = True
    retargeted = unreal.IKRetargetBatchOperation.run_batch_retarget(inputs)
    anim = next((data.get_asset() for data in retargeted if isinstance(data.get_asset(), unreal.AnimSequence)), None)
    if anim is None:
        raise RuntimeError("The retarget onto the MetaHuman body produced no animation.")
    summary["animation"] = {
        "skeleton": anim.get_editor_property("skeleton").get_path_name(),
        "frames": unreal.AnimationLibrary.get_num_frames(anim),
        "length_s": round(anim.get_play_length(), 4),
    }
    return anim


def write_fbx(anim):
    path = os.path.join(OUT, f"{NAME}_epic_metahuman.fbx")
    task = unreal.AssetExportTask()
    task.object = anim
    task.filename = path
    task.automated = True
    task.prompt = False
    task.replace_identical = True
    task.options = unreal.FbxExportOption()
    if not unreal.Exporter.run_asset_export_task(task) or not os.path.isfile(path):
        raise RuntimeError(f"FBX export failed: {list(task.errors or [])}")
    summary["fbx"] = os.path.basename(path)


def run():
    started = time.time()
    capture = ingest()
    timed("ingest", started)
    started = time.time()
    perf = performance(capture)
    solve(perf)
    timed("solve", started)
    started = time.time()
    anim = export(perf)
    timed("export", started)
    started = time.time()
    write_fbx(anim)
    timed("fbx", started)


try:
    run()
    summary["ok"] = True
except Exception:  # noqa: BLE001 - every failure is reported through summary.json
    summary["ok"] = False
    summary["error"] = traceback.format_exc()
    unreal.log_error("GOTHA baseline failed\n" + summary["error"])
finally:
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
