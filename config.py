"""
config.py

Central configuration for Open-3D-Surround-View.
Adjust these parameters to change vehicle dimensions, BEV resolution,
3D bowl geometry, or blending behavior.

Coordinate convention:
- Vehicle-center ground-plane frame aligned with ISO 8855 axes:
  +X Forward, +Y Left, +Z Up, origin (0, 0, 0) at vehicle center on ground (Z = 0).
  (Note: Formal ISO 8855 places the reference origin on the rear axle or vehicle
   datum; see docs/01_camera_calibration.md for exact discussion.)
"""

# Camera ordering used across calibration, stitching, and GPU export
CAMERA_NAMES = ("Cam_Front", "Cam_Left", "Cam_Back", "Cam_Right")
SAMPLE_CAMERA_MAP = {
    "front": "Cam_Front",
    "left": "Cam_Left",
    "back": "Cam_Back",
    "right": "Cam_Right",
}

# Intrinsic Calibration
INTRINSIC_CALIB_SQUARE_SIZE = 0.25  # Meters
INTRINSIC_CALIB_PATTERN_W = 7       # Inner corners along pattern X
INTRINSIC_CALIB_PATTERN_H = 7       # Inner corners along pattern Y

# Extrinsic Calibration
EXTRINSIC_CALIB_SQUARE_SIZE = 0.25  # Meters
EXTRINSIC_CALIB_PATTERN_W = 7       # Inner corners along image width
EXTRINSIC_CALIB_PATTERN_H = 5       # Inner corners along image height

# Meters from the vehicle-center origin (0, 0, 0) to each calibration pad center
CALIB_PAD_CENTER = {
    "Cam_Front": (3.5, 0.0),
    "Cam_Back": (-3.5, 0.0),
    "Cam_Left": (0.0, 2.0),
    "Cam_Right": (0.0, -2.0),
}

# SVM Resolution and Physical Ground Coverage
PIXELS_PER_METER = 100
X_RANGE = (-5.0, 5.0)  # Meters: (-X rear/bottom .. +X front/top)
Y_RANGE = (-5.0, 5.0)  # Meters: (-Y right .. +Y left)

# Derived dimensions (single source of truth so width/range/scale never drift)
BEV_WIDTH = int(round((Y_RANGE[1] - Y_RANGE[0]) * PIXELS_PER_METER))
BEV_HEIGHT = int(round((X_RANGE[1] - X_RANGE[0]) * PIXELS_PER_METER))

# Vehicle variant id written into runtime packages (svm.artifacts). A package
# built for one variant is refused by a runtime configured for another.
VEHICLE_ID = "demo-sedan-v1"

# Car Dimensions (for UI overlay, ADAS trajectories, and 3D vehicle proxy)
CAR_LENGTH = 4.8  # Meters along X (forward)
CAR_WIDTH = 1.9   # Meters along Y (left/right)
CAR_WHEELBASE = 2.85   # Meters between front and rear axles
CAR_TRACK_WIDTH = 1.62 # Meters between left and right wheel centers
CAR_REAR_AXLE_X = -1.425  # Rear axle X coordinate in vehicle-center frame
DRAW_CAR_MASK = False

# 3D Bowl Geometry Parameters (shared by build_bowl.py, stitching_bowl.py and GPU export)
# The bowl uses its OWN texture grid, larger than the 2D BEV, so the wall has room
# to rise. (v0.2 reused the +/-5 m BEV grid: the wall barely rose on the axes
# and stayed flat on the diagonals.)
# Rounded-rectangle flat ground region around the vehicle:
#   dx = max(|X| - BOWL_FLAT_RECT_X, 0), dy = max(|Y| - BOWL_FLAT_RECT_Y, 0)
#   r  = sqrt(dx^2 + dy^2)
#   z  = 0 if r <= BOWL_FLAT_MARGIN else BOWL_STEEPNESS * (r - BOWL_FLAT_MARGIN)^2
# Defaults keep the vehicle and all four calibration pads on the flat floor
# (front pad reaches X = 4.25 m, side pads reach |Y| = 2.75 m) and rise to a
# 3-5 m wall at the mesh rim.
BOWL_X_RANGE = (-10.0, 10.0)  # Meters covered by the bowl texture/LUT (forward axis)
BOWL_Y_RANGE = (-10.0, 10.0)  # Meters covered by the bowl texture/LUT (lateral axis)
BOWL_PIXELS_PER_METER = 50    # Bowl texture resolution (keeps a 1000x1000 LUT)
BOWL_TEX_WIDTH = int(round((BOWL_Y_RANGE[1] - BOWL_Y_RANGE[0]) * BOWL_PIXELS_PER_METER))
BOWL_TEX_HEIGHT = int(round((BOWL_X_RANGE[1] - BOWL_X_RANGE[0]) * BOWL_PIXELS_PER_METER))
BOWL_MAX_RADIUS = 9.5    # Outer radius of the generated polar bowl mesh (meters)
BOWL_CLIP_RADIUS = 9.6   # Alpha clip radius for 2D bowl texture preview (meters)
BOWL_NUM_RINGS = 60      # Radial tessellation count
BOWL_NUM_SLICES = 120    # Angular tessellation count
BOWL_FLAT_RECT_X = 3.0   # Half-length (along forward X) of inner flat rectangle (meters)
BOWL_FLAT_RECT_Y = 1.5   # Half-width  (along lateral Y) of inner flat rectangle (meters)
BOWL_FLAT_MARGIN = 1.5   # Additional flat radial margin before parabolic rise (meters)
BOWL_STEEPNESS = 0.12    # Parabolic coefficient (m^-1) controlling wall steepness
BOWL_UV_MODE = "planar_xy"  # "planar_xy" (top-down XY) or "arc_length" (uniform wall texel density)

# Projection Mask & Blending Tuning
MASK_RADIUS_SCALE = 1.05   # > 1.0 keeps more pixels near lens boundary
MASK_MODE = "elliptical"   # "elliptical" (matches stretched aspect ratio) or "circular"
BLEND_MODE = "radial"      # "radial" (1 - r^2) or "seam_feather" (angular seam band)
SEAM_FEATHER_DEG = 15.0    # Half-width of angular feather band when BLEND_MODE == "seam_feather"
# Seam direction for "seam_feather", measured from +X (forward). Seams point at
# the vehicle corners, so the default is derived from the car footprint
# (atan2(1.9/2, 4.8/2) = 21.6 deg) rather than a fixed 45 deg.
import math as _math

SEAM_ANGLE_DEG = _math.degrees(_math.atan2(CAR_WIDTH / 2.0, CAR_LENGTH / 2.0))
