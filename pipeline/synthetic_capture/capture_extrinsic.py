"""Synthetic Blender capture for extrinsic calibration AND evaluation.

Generates two image sets:
1. ``data/calibration/extrinsic/images/``:
   Per-camera selective pad visibility so each detector cleanly isolates its
   own target checkerboard (used by ``calibrate_extrinsic.py``).
2. ``data/calibration/extrinsic/images_eval/``:
   Consistent visibility (all pads shown to every camera) so photometric
   overlap metrics (``evaluate_bev.py``) and final stitching are NOT biased by
   objects being visible in one camera and hidden in another.
"""

import os
import sys

import bpy


def _render_set(output_dir: str, cameras, all_pads, visible_map=None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    for cam_name in cameras:
        cam_obj = bpy.data.objects.get(cam_name)
        if cam_obj is None:
            print(f"Warning: Camera {cam_name} not found in scene")
            continue

        for pad_name in all_pads:
            pad_obj = bpy.data.objects.get(pad_name)
            if pad_obj is not None:
                if visible_map is None:
                    pad_obj.hide_render = False
                else:
                    pad_obj.hide_render = pad_name not in visible_map.get(cam_name, [])

        bpy.context.scene.camera = cam_obj
        file_path = os.path.join(output_dir, f"{cam_name}.png")
        bpy.context.scene.render.filepath = file_path
        print(f"Rendering {cam_name} -> {file_path}")
        bpy.ops.render.render(write_still=True)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(script_dir, "../../"))

    calib_dir = os.path.join(base_dir, "data", "calibration", "extrinsic", "images")
    eval_dir = os.path.join(base_dir, "data", "calibration", "extrinsic", "images_eval")

    if not bpy.data.filepath:
        print("Error: No Blender scene file loaded.")
        print("Usage: blender -b scenes/<scene_name>.blend -P pipeline/synthetic_capture/capture_extrinsic.py")
        sys.exit(1)

    cameras = ["Cam_Front", "Cam_Back", "Cam_Left", "Cam_Right"]
    visible_objects_map = {
        "Cam_Front": ["Calib_Pad_Front", "Black_Pad_TL", "Black_Pad_TR"],
        "Cam_Back": ["Calib_Pad_Back", "Black_Pad_BL", "Black_Pad_BR"],
        "Cam_Left": ["Calib_Pad_Left", "Black_Pad_TL", "Black_Pad_BL"],
        "Cam_Right": ["Calib_Pad_Right", "Black_Pad_TR", "Black_Pad_BR"],
    }
    all_pads = [
        "Calib_Pad_Front",
        "Calib_Pad_Back",
        "Calib_Pad_Left",
        "Calib_Pad_Right",
        "Black_Pad_TL",
        "Black_Pad_TR",
        "Black_Pad_BL",
        "Black_Pad_BR",
    ]

    if "Cube" in bpy.data.objects:
        bpy.data.objects["Cube"].hide_render = True

    print("\n[1/2] Rendering calibration images (per-camera isolated pads)...")
    _render_set(calib_dir, cameras, all_pads, visible_map=visible_objects_map)

    print("\n[2/2] Rendering consistent evaluation/stitching images (all pads visible)...")
    _render_set(eval_dir, cameras, all_pads, visible_map=None)

    print("\nExtrinsic & evaluation capture complete!")


if __name__ == "__main__":
    main()
