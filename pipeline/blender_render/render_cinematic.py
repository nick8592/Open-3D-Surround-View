"""Render a headless cinematic turntable MP4 of the 3D bowl mesh in Blender."""

import math
import os
import sys

import bpy


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    obj_path = os.path.join(base_dir, "data/bowl_3d/svm_pure_bowl.obj")
    texture_path = os.path.join(base_dir, "data/bowl_3d/bowl_texture.png")
    output_path = os.path.join(base_dir, "data/bowl_3d/cinematic_demo.mp4")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    # Enforce vehicle axes consistently with preview_3d_bowl.py (Z-Up, X-Forward)
    bpy.ops.import_scene.obj(filepath=obj_path, axis_forward="X", axis_up="Z")

    bowl_obj = None
    for obj in bpy.context.scene.objects:
        if "svm_pure_bowl" in obj.name.lower():
            bowl_obj = obj
            break
    if bowl_obj is None and bpy.context.selected_objects:
        bowl_obj = bpy.context.selected_objects[0]
    if bowl_obj is None:
        print("Error: Could not find imported bowl object.")
        sys.exit(1)

    mat = (
        bowl_obj.data.materials[0]
        if bowl_obj.data.materials
        else bpy.data.materials.new(name="BowlScreen")
    )
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    tex_image = nodes.new("ShaderNodeTexImage")
    tex_image.image = bpy.data.images.load(texture_path)
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.2
    output = nodes.new("ShaderNodeOutputMaterial")

    links.new(tex_image.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    if not bowl_obj.data.materials:
        bowl_obj.data.materials.append(mat)

    bpy.context.scene.world.use_nodes = True
    bg_node = bpy.context.scene.world.node_tree.nodes.get("Background")
    if bg_node is not None:
        bg_node.inputs[0].default_value = (0.01, 0.01, 0.01, 1.0)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
    focus_empty = bpy.context.active_object
    focus_empty.name = "TurntableFocus"

    bpy.ops.object.camera_add(location=(-12.0, 0.0, 9.0))
    cam = bpy.context.active_object
    cam.name = "CinematicCamera"
    cam.data.lens = 30
    cam.rotation_euler = (focus_empty.location - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.parent = focus_empty
    bpy.context.scene.camera = cam

    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 288
    bpy.context.scene.render.fps = 24

    focus_empty.rotation_euler[2] = 0.0
    focus_empty.keyframe_insert(data_path="rotation_euler", index=2, frame=1)
    focus_empty.rotation_euler[2] = 2.0 * math.pi
    focus_empty.keyframe_insert(data_path="rotation_euler", index=2, frame=289)

    cam.location = (-12.0, 0.0, 9.0)
    cam.keyframe_insert(data_path="location", frame=1)
    cam.location = (-4.0, 0.0, 2.5)
    cam.keyframe_insert(data_path="location", frame=144)
    cam.location = (-12.0, 0.0, 9.0)
    cam.keyframe_insert(data_path="location", frame=289)

    for fcurve in focus_empty.animation_data.action.fcurves:
        for kf in fcurve.keyframe_points:
            kf.interpolation = "LINEAR"

    bpy.context.scene.render.engine = "BLENDER_EEVEE"
    bpy.context.scene.eevee.taa_render_samples = 16
    bpy.context.scene.render.resolution_x = 1280
    bpy.context.scene.render.resolution_y = 720
    bpy.context.scene.render.filepath = output_path
    bpy.context.scene.render.image_settings.file_format = "FFMPEG"
    bpy.context.scene.render.ffmpeg.format = "MPEG4"
    bpy.context.scene.render.ffmpeg.codec = "H264"
    bpy.context.scene.render.ffmpeg.constant_rate_factor = "HIGH"

    print("Starting cinematic batch render...")
    bpy.ops.render.render(animation=True)
    print(f"Render completed: {output_path}")


if __name__ == "__main__":
    main()
