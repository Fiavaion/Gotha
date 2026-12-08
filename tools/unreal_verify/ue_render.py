"""Runs inside the full Unreal Editor started with -RenderOffscreen: poses the MetaHuman body
mesh with an imported animation and saves a front and a side PNG for each requested frame. The
job file named by GOTHA_UNREAL_JOB gives `animation`, `mesh`, `level`, `frames` and `out`.
The mesh's own post-process animation blueprint drives the twist and corrective bones."""

import json
import os
import time

import unreal

with open(os.environ["GOTHA_UNREAL_JOB"], encoding="utf-8") as stream:
    job = json.load(stream)
os.makedirs(job["out"], exist_ok=True)
VIEWS = {  # a throwaway first view lets the pose and lighting settle
    "warm": (unreal.Vector(0, 330, 95), unreal.Rotator(0, 0, -90)),
    "front": (unreal.Vector(0, 330, 95), unreal.Rotator(0, 0, -90)),
    "side": (unreal.Vector(330, 0, 95), unreal.Rotator(0, 0, 180)),
}
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
unreal.EditorPythonScripting.set_keep_python_script_alive(True)
if unreal.EditorAssetLibrary.does_asset_exist(job["level"]):
    levels.load_level(job["level"])
    staged = (unreal.SkeletalMeshActor, unreal.DirectionalLight, unreal.SkyLight, unreal.StaticMeshActor, unreal.SceneCapture2D)
    for actor in actors.get_all_level_actors():
        if isinstance(actor, staged):
            actors.destroy_actor(actor)
else:
    levels.new_level(job["level"])
world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
animation = unreal.load_asset(job["animation"])
character = actors.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0, 0, 0))
component = character.skeletal_mesh_component
component.set_skeletal_mesh_asset(unreal.load_asset(job["mesh"]))
component.set_update_animation_in_editor(True)
for rotation, intensity in ((unreal.Rotator(0, -40, -60), 6.0), (unreal.Rotator(0, -20, 120), 2.0)):
    actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(0, 0, 300), rotation).light_component.set_intensity(intensity)
sky = actors.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 300))
sky.light_component.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
floor = actors.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(0, 0, -1))
floor.static_mesh_component.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Plane"))
floor.set_actor_scale3d(unreal.Vector(6, 6, 1))
camera = actors.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(0, 330, 95))
capture = camera.capture_component2d
target = unreal.RenderingLibrary.create_render_target2d(world, 900, 1100, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
capture.set_editor_property("texture_target", target)
capture.set_editor_property("capture_source", unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
capture.set_editor_property("capture_every_frame", False)
capture.set_editor_property("fov_angle", 40.0)
settings = capture.get_editor_property("post_process_settings")
settings.set_editor_property("override_auto_exposure_method", True)
settings.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL)
settings.set_editor_property("override_auto_exposure_bias", True)
settings.set_editor_property("auto_exposure_bias", 10.0)
capture.set_editor_property("post_process_settings", settings)

tasks = [(frame, view) for frame in job["frames"] for view in VIEWS]
state = {"task": 0, "start": None, "captured": False}
name = job["animation"].rsplit("/", 1)[-1].split(".")[0]


def tick(delta):
    try:
        if state["task"] >= len(tasks):
            unreal.unregister_slate_post_tick_callback(handle)
            unreal.log("GOTHA render done")
            unreal.SystemLibrary.quit_editor()
            return
        frame, view = tasks[state["task"]]
        if state["start"] is None:
            state["time"] = unreal.AnimationLibrary.get_time_at_frame(animation, frame)
            component.override_animation_data(animation, False, False, state["time"], 0.0)
            component.set_position(state["time"], False)
            camera.set_actor_location_and_rotation(*VIEWS[view], False, False)
            state["start"] = time.time()
        elapsed = time.time() - state["start"]
        if 0.5 < elapsed < 0.8:
            component.set_position(state["time"], False)
        if elapsed > 1.2 and not state["captured"]:
            capture.capture_scene()
            state["captured"] = True
        if elapsed > 1.6:
            if view != "warm":
                unreal.RenderingLibrary.export_render_target(world, target, job["out"], f"{name}_f{frame:03d}_{view}.png")
            state.update(task=state["task"] + 1, start=None, captured=False)
    except Exception as error:
        unreal.log_error(f"GOTHA render failed: {error!r}")
        unreal.unregister_slate_post_tick_callback(handle)
        unreal.SystemLibrary.quit_editor()


handle = unreal.register_slate_post_tick_callback(tick)
