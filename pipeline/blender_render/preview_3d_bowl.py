"""Preview the generated 3D bowl OBJ inside Blender GUI with consistent axes."""

import os

import bpy


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(script_dir, "../../"))
    obj_path = os.path.join(base_dir, "data/bowl_3d/svm_pure_bowl.obj")

    # Enforce vehicle axes consistently with render_cinematic.py (Z-Up, X-Forward)
    bpy.ops.import_scene.obj(filepath=obj_path, axis_forward="X", axis_up="Z")

    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    mat = bpy.data.materials.get("BowlTexture")
                    if mat is not None:
                        mat.blend_method = "BLEND"
                        mat.shadow_method = "NONE"

    print("3D bowl imported successfully for geometry inspection.")


if __name__ == "__main__":
    main()
