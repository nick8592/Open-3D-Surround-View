"""Synthetic Blender capture for fisheye intrinsic calibration.

Renders 15 diverse viewpoints (heights, tilts, off-center distortions, and rolls)
of a planar checkerboard centered at the origin and saves them to
``data/calibration/intrinsic/images/``.
"""

import math
import os
import sys

import bpy


def main():
    # Determine project root (base_dir)
    # Script is in pipeline/synthetic_capture/, so project root is two levels up
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.abspath(os.path.join(script_dir, "../../"))

    output_dir = os.path.join(base_dir, "data", "calibration", "intrinsic", "images")
    os.makedirs(output_dir, exist_ok=True)

    # Check if a Blender scene file is loaded
    if not bpy.data.filepath:
        print("Error: No Blender scene file loaded.")
        print("Please specify a scene file when running the script:")
        print("  blender -b scenes/<scene_name>.blend -P pipeline/synthetic_capture/capture_intrinsic.py")
        sys.exit(1)

    # Try to find a suitable camera
    # 1. Search for "Camera"
    # 2. Search for "Cam_Front" (common in SVM)
    # 3. Fallback to the first available camera
    cam = bpy.data.objects.get("Camera")
    if not cam:
        cam = bpy.data.objects.get("Cam_Front")

    if not cam:
        all_cameras = [obj for obj in bpy.data.objects if obj.type == "CAMERA"]
        if all_cameras:
            cam = all_cameras[0]
            print(
                f"Warning: 'Camera' not found. Using first available camera: '{cam.name}'"
            )
        else:
            print("Error: No camera objects found in the scene.")
            print("Available objects:", [obj.name for obj in bpy.data.objects])
            return

    print(f"Using camera: {cam.name}")

    # Capture list: (Location XYZ, Rotation Euler in Radians)
    # The checkerboard is at (0, 0, 0)
    captures = [
        # --- Group A: Center & Height variations (3 images) ---
        ((0, 0, 2.0), (0, 0, 0)),  # High center
        ((0, 0, 1.5), (0, 0, 0)),  # Mid center
        ((0, 0, 1.0), (0, 0, 0)),  # Low center (Extreme zoom)
        # --- Group B: Radical Tilted Views (4 images) ---
        (
            (0.6, 0.6, 1.4),
            (math.radians(-25), math.radians(25), 0),
        ),  # Top-Right aggressive
        (
            (-0.6, -0.6, 1.4),
            (math.radians(25), math.radians(-25), 0),
        ),  # Bottom-Left aggressive
        (
            (0.6, -0.6, 1.4),
            (math.radians(25), math.radians(25), 0),
        ),  # Bottom-Right aggressive
        (
            (-0.6, 0.6, 1.4),
            (math.radians(-25), math.radians(-25), 0),
        ),  # Top-Left aggressive
        # --- Group C: Near-Edge Distortion Tests (4 images) ---
        ((1.2, 0, 1.2), (0, math.radians(45), 0)),  # Extreme Right
        ((-1.2, 0, 1.2), (0, math.radians(-45), 0)),  # Extreme Left
        ((0, 1.2, 1.2), (math.radians(-45), 0, 0)),  # Extreme Top
        ((0, -1.2, 1.2), (math.radians(45), 0, 0)),  # Extreme Bottom
        # --- Group D: Diagonal & Roll variations (4 images) ---
        (
            (0.8, 0.8, 1.6),
            (math.radians(-20), math.radians(20), math.radians(45)),
        ),  # Diagonal with Roll
        ((-0.8, 0.8, 1.6), (math.radians(-20), math.radians(-20), math.radians(-45))),
        ((0.8, -0.8, 1.6), (math.radians(20), math.radians(20), math.radians(-45))),
        ((0, 0, 1.8), (0, 0, math.radians(90))),  # Top-down with 90deg roll

        # --- Group E: Extreme Angles Near Image Borders (8 images) ---
        ((0, 0, 1), (math.radians(50), 0, 0)),   # Bottom
        ((0, 0, 1), (math.radians(-50), 0, 0)),  # Top
        ((0, 0, 1), (0, math.radians(-50), 0)),  # Left
        ((0, 0, 1), (0, math.radians(50), 0)),   # Right
        ((0, 0, 1), (math.radians(-30), math.radians(40), math.radians(45))),   # Top-right
        ((0, 0, 1), (math.radians(30), math.radians(40), math.radians(45))),    # Bottom-right
        ((0, 0, 1), (math.radians(-30), math.radians(-40), math.radians(45))),  # Top-left
        ((0, 0, 1), (math.radians(30), math.radians(-40), math.radians(45))),   # Bottom-left
    ]

    for i, (loc, rot) in enumerate(captures):
        cam.location = loc
        cam.rotation_euler = rot

        file_path = os.path.join(output_dir, f"intrinsic_calib_{i}.png")
        bpy.context.scene.render.filepath = file_path

        print(f"Rendering view {i}/{len(captures)-1}: Pos={loc}, Rot={rot}")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
