"""Runs inside Unreal Editor, not in the app: writes the rest pose of the requested bones of a
skeletal mesh's reference skeleton. The job file named by GOTHA_UNREAL_JOB gives `mesh`,
`bones` and `out`."""

import json
import os

import unreal

with open(os.environ["GOTHA_UNREAL_JOB"], encoding="utf-8") as stream:
    job = json.load(stream)
mesh = unreal.load_asset(job["mesh"])
modifier = unreal.SkeletonModifier()
modifier.set_skeletal_mesh(mesh)
wanted = set(job["bones"])
bones = []
for bone in modifier.get_all_bone_names():
    name = str(bone)
    if name in wanted:
        local = modifier.get_bone_transform(name, False)
        parent = str(modifier.get_parent_name(name))
        bones.append({
            "name": name,
            "parent": None if parent == "None" else parent,
            "translation": [local.translation.x, local.translation.y, local.translation.z],
            "rotation": [local.rotation.x, local.rotation.y, local.rotation.z, local.rotation.w],
            "scale": [local.scale3d.x, local.scale3d.y, local.scale3d.z],
        })
with open(job["out"], "w", encoding="utf-8") as stream:
    json.dump({"mesh_skeleton": mesh.skeleton.get_path_name(), "bones": bones}, stream)
unreal.log(f"GOTHA dumped {len(bones)} bones")
