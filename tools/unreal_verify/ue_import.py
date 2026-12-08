"""Runs inside Unreal Editor: imports an FBX animation onto the MetaHuman skeleton through
Interchange and reads back its length and bone poses. The job file named by GOTHA_UNREAL_JOB
gives `fbx`, `destination`, `skeleton`, `bones`, `frames` and `out`."""

import json
import os
import traceback

import unreal

with open(os.environ["GOTHA_UNREAL_JOB"], encoding="utf-8") as stream:
    job = json.load(stream)
result = {}
try:
    pipeline = unreal.InterchangeGenericAssetsPipeline()
    common = pipeline.get_editor_property("common_skeletal_meshes_and_animations_properties")
    common.set_editor_property("skeleton", unreal.load_asset(job["skeleton"]))
    common.set_editor_property("import_only_animations", True)
    common.set_editor_property("use_t0_as_ref_pose", True)
    parameters = unreal.ImportAssetParameters()
    parameters.is_automated = True
    parameters.override_pipelines.append(unreal.SoftObjectPath(pipeline.get_path_name()))
    manager = unreal.InterchangeManager.get_interchange_manager_scripted()
    unreal.log("GOTHA_BEGIN_IMPORT")
    imported = manager.import_asset(job["destination"], unreal.InterchangeManager.create_source_data(job["fbx"]), parameters)
    unreal.log("GOTHA_END_IMPORT")
    animations = [asset for asset in imported if isinstance(asset, unreal.AnimSequence)]
    if animations:
        animation = animations[0]
        library = unreal.AnimationLibrary
        result["asset"] = animation.get_path_name()
        result["skeleton"] = animation.get_editor_property("skeleton").get_path_name()
        result["num_frames"] = library.get_num_frames(animation)
        result["num_keys"] = library.get_num_keys(animation)
        result["length"] = library.get_sequence_length(animation)
        poses = {}
        for frame in job["frames"]:
            time = library.get_time_at_frame(animation, frame)
            bones = {}
            for bone in job["bones"]:
                pose = library.get_bone_pose_for_time(animation, bone, time, False)
                q = pose.rotation
                bones[bone] = {"t": [pose.translation.x, pose.translation.y, pose.translation.z], "q": [q.x, q.y, q.z, q.w]}
            poses[str(frame)] = bones
        result["poses"] = poses
        unreal.EditorAssetLibrary.save_asset(animation.get_path_name(), only_if_is_dirty=False)
    else:
        result["error"] = "the import produced no AnimSequence"
except Exception:
    result["error"] = traceback.format_exc()
    unreal.log_error("GOTHA " + result["error"])
with open(job["out"], "w", encoding="utf-8") as stream:
    json.dump(result, stream)
