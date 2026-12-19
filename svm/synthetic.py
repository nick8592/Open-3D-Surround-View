"""Pure-Python analytical equidistant fisheye simulator for research and learning.

Enables running the complete end-to-end calibration, BEV, photometric blending,
3D bowl, and GPU rendering pipeline (plus controlled ablation experiments)
without requiring Blender.

All coordinates use the repository's vehicle-center ground-plane frame:
+X Forward, +Y Left, +Z Up, ground at Z = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from svm.calibration import R_CAM_TO_VEHICLE_BASE
from svm.geometry import get_pad_3d_points


@dataclass(frozen=True)
class CylinderObstacle:
    """Vertical cylindrical obstacle (e.g. parking bollard or pole)."""

    x: float
    y: float
    radius: float
    height: float
    color_a: Tuple[float, float, float] = (35.0, 35.0, 220.0)   # BGR red
    color_b: Tuple[float, float, float] = (240.0, 240.0, 240.0) # BGR white
    stripe_height: float = 0.25


@dataclass(frozen=True)
class BoxObstacle:
    """Axis-aligned 3D rectangular obstacle resting on Z = z_min."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height: float
    color_bgr: Tuple[float, float, float] = (75.0, 82.0, 92.0)
    z_min: float = 0.0


@dataclass(frozen=True)
class GroundCheckerboard:
    """Flat calibration checkerboard resting on Z = 0."""

    name: str
    center_x: float
    center_y: float
    cam_name: str
    pattern_w: int
    pattern_h: int
    square_size: float


def make_camera_pose(
    position_xyz: Tuple[float, float, float],
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct OpenCV world->camera (rvec, tvec) from vehicle-frame mount pose.

    Angles follow ZYX extrinsic vehicle convention (matches ``pose_to_vehicle_euler``):
    - ``yaw_deg = 0`` looks along +X (front); ``90`` looks along +Y (left).
    - Positive ``pitch_deg`` tilts the camera optical axis downward (toward Z < 0)
      under right-hand rotation around vehicle +Y (left axis).
    """
    R_veh = Rotation.from_euler("ZYX", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix()
    R_cw = R_veh @ R_CAM_TO_VEHICLE_BASE
    R_wc = R_cw.T
    rvec, _ = cv2.Rodrigues(R_wc.astype(np.float64))
    pos = np.asarray(position_xyz, dtype=np.float64).reshape(3, 1)
    tvec = (-R_wc @ pos).reshape(3, 1)
    return rvec, tvec


def default_surround_rig(
    img_w: int = 1280,
    img_h: int = 960,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Return realistic square-pixel equidistant fisheye intrinsics and 4-camera rig."""
    scale = img_w / 1280.0
    f = 340.0 * scale
    K = np.array(
        [
            [f, 0.0, (img_w - 1) / 2.0],
            [0.0, f, (img_h - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    D = np.array([[0.025], [-0.018], [0.005], [-0.0012]], dtype=np.float64)

    extrinsics = {
        "Cam_Front": make_camera_pose((2.35, 0.0, 0.78), yaw_deg=0.0, pitch_deg=26.0),
        "Cam_Back": make_camera_pose((-2.35, 0.0, 0.88), yaw_deg=180.0, pitch_deg=28.0),
        "Cam_Left": make_camera_pose((0.55, 1.05, 1.25), yaw_deg=90.0, pitch_deg=34.0),
        "Cam_Right": make_camera_pose((0.55, -1.05, 1.25), yaw_deg=-90.0, pitch_deg=34.0),
    }
    return K, D, extrinsics


def default_calibration_pads(
    pad_centers: Dict[str, Tuple[float, float]],
    pattern_w: int = 7,
    pattern_h: int = 5,
    square_size: float = 0.25,
) -> List[GroundCheckerboard]:
    """Build ground calibration pad definitions matching ``config.py``."""
    return [
        GroundCheckerboard(
            name=cam,
            center_x=float(cx),
            center_y=float(cy),
            cam_name=cam,
            pattern_w=pattern_w,
            pattern_h=pattern_h,
            square_size=square_size,
        )
        for cam, (cx, cy) in pad_centers.items()
    ]


def default_parking_obstacles() -> Tuple[List[CylinderObstacle], List[BoxObstacle]]:
    """Default 3D obstacles placed around the car to showcase BEV vs. 3D bowl parallax."""
    cylinders = [
        CylinderObstacle(x=3.8, y=2.6, radius=0.14, height=1.5),
        CylinderObstacle(x=3.8, y=-2.6, radius=0.14, height=1.5),
        CylinderObstacle(x=-3.8, y=2.6, radius=0.14, height=1.5),
        CylinderObstacle(x=-3.8, y=-2.6, radius=0.14, height=1.5),
    ]
    boxes = [
        BoxObstacle(x_min=-1.6, x_max=1.6, y_min=3.75, y_max=4.65, height=1.1, color_bgr=(115.0, 95.0, 75.0)),
        BoxObstacle(x_min=-1.6, x_max=1.6, y_min=-4.65, y_max=-3.75, height=1.1, color_bgr=(75.0, 95.0, 120.0)),
    ]
    return cylinders, boxes


def pixel_rays_cam(
    img_w: int,
    img_h: int,
    K: np.ndarray,
    D: np.ndarray,
    max_fov_deg: float = 185.0,
    newton_iters: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unit camera-frame rays for every pixel by inverting equidistant distortion.

    Returns:
        rays_cam: (H, W, 3) float64 unit direction vectors in OpenCV camera frame.
        valid:    (H, W) bool mask inside the lens field of view.
    """
    uu, vv = np.meshgrid(
        np.arange(img_w, dtype=np.float64),
        np.arange(img_h, dtype=np.float64),
    )
    fx, skew, cx = float(K[0, 0]), float(K[0, 1]), float(K[0, 2])
    fy, cy = float(K[1, 1]), float(K[1, 2])

    y_d = (vv - cy) / fy
    x_d = (uu - cx - skew * y_d) / fx
    theta_d = np.hypot(x_d, y_d)

    k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).ravel()[:4]
    theta = theta_d.copy()
    for _ in range(newton_iters):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        f = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d
        df = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        theta = theta - f / np.where(np.abs(df) > 1e-8, df, 1e-8)

    max_theta = math.radians(max_fov_deg * 0.5)
    valid = np.isfinite(theta) & (theta >= 0.0) & (theta <= max_theta)

    safe_td = np.where(theta_d > 1e-12, theta_d, 1.0)
    sin_t = np.sin(theta)
    scale = np.where(theta_d > 1e-12, sin_t / safe_td, 1.0)
    rx = x_d * scale
    ry = y_d * scale
    rz = np.cos(theta)

    rays = np.stack((rx, ry, rz), axis=-1)
    norm = np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = rays / np.where(norm > 1e-12, norm, 1.0)
    return rays, valid


def _shade_ground(
    x: np.ndarray,
    y: np.ndarray,
    pads: Sequence[GroundCheckerboard] = (),
    show_metric_grid: bool = True,
    show_parking_lines: bool = True,
) -> np.ndarray:
    """Evaluate procedural BGR parking-lot albedo on ground plane (Z = 0)."""
    grain = (
        np.sin(x * 19.3 + y * 11.7) * 0.5
        + np.sin(x * 43.1 - y * 29.3) * 0.5
    ) * 5.0
    base = np.empty(x.shape + (3,), dtype=np.float32)
    base[..., 0] = 68.0 + grain
    base[..., 1] = 68.0 + grain
    base[..., 2] = 66.0 + grain

    if show_metric_grid:
        fx = np.abs(x - np.round(x))
        fy = np.abs(y - np.round(y))
        grid_line = (fx < 0.015) | (fy < 0.015)
        base[grid_line] = (92.0, 92.0, 90.0)
        major = ((np.abs(y) < 0.025) & (np.abs(x) > 2.6)) | (
            (np.abs(x) < 0.025) & (np.abs(y) > 1.2)
        )
        base[major] = (118.0, 125.0, 130.0)

    if show_parking_lines:
        bay_y = (np.abs(np.abs(y) - 3.2) < 0.06) & (np.abs(x) <= 4.6)
        bay_x = (np.abs(np.abs(x) - 4.6) < 0.06) & (np.abs(y) <= 3.2)
        yellow_mark = (np.abs(np.abs(y) - 2.95) < 0.04) & (np.abs(x) <= 2.4)
        base[bay_y | bay_x] = (232.0, 232.0, 230.0)
        base[yellow_mark] = (45.0, 195.0, 235.0)

        if not pads:
            cross_x = (x >= 3.3) & (x <= 4.35)
            stripe = (np.mod(y + 10.0, 0.5) < 0.22) & (np.abs(y) < 2.2)
            base[cross_x & stripe] = (238.0, 238.0, 238.0)
            for sx, sy, col in (
                (1.0, 1.0, (180.0, 145.0, 95.0)),
                (1.0, -1.0, (180.0, 145.0, 95.0)),
                (-1.0, 1.0, (150.0, 175.0, 110.0)),
                (-1.0, -1.0, (150.0, 175.0, 110.0)),
            ):
                dist_ring = np.hypot(x - sx * 3.0, y - sy * 2.5)
                ring_mask = (dist_ring >= 0.45) & (dist_ring <= 0.60)
                base[ring_mask] = col

    for pad in pads:
        pts, _ = get_pad_3d_points(
            pad.center_x,
            pad.center_y,
            pad.cam_name,
            pad.pattern_w,
            pad.pattern_h,
            pad.square_size,
        )
        sq = pad.square_size
        p00 = pts[0, :2]
        u_axis = (pts[1, :2] - p00) / sq
        v_axis = (pts[pad.pattern_w, :2] - p00) / sq

        dx = x - (p00[0] - u_axis[0] * sq - v_axis[0] * sq)
        dy = y - (p00[1] - u_axis[1] * sq - v_axis[1] * sq)
        lu = (dx * u_axis[0] + dy * u_axis[1]) / sq
        lv = (dx * v_axis[0] + dy * v_axis[1]) / sq

        total_cols = pad.pattern_w + 1
        total_rows = pad.pattern_h + 1
        inside_board = (lu >= 0.0) & (lu < total_cols) & (lv >= 0.0) & (lv < total_rows)
        quiet = (lu >= -0.25) & (lu < total_cols + 0.25) & (lv >= -0.25) & (lv < total_rows + 0.25)

        if np.any(quiet):
            base[quiet] = (242.0, 242.0, 242.0)
        if np.any(inside_board):
            ci = np.floor(lu[inside_board]).astype(np.int32)
            ri = np.floor(lv[inside_board]).astype(np.int32)
            is_dark = ((ci + ri) % 2) == 0
            board_col = np.where(is_dark[..., np.newaxis], 22.0, 240.0).astype(np.float32)
            base[inside_board] = board_col

    dx_car = np.maximum(np.abs(x) - 2.4, 0.0)
    dy_car = np.maximum(np.abs(y) - 0.95, 0.0)
    dist_car = np.hypot(dx_car, dy_car)
    ao = np.clip(0.55 + 0.45 * (dist_car / 0.6), 0.55, 1.0)
    base *= ao[..., np.newaxis]
    return base


def _shade_parking_lot_ground(
    bx: np.ndarray,
    by: np.ndarray,
    ego_x: np.ndarray,
    ego_y: np.ndarray,
) -> np.ndarray:
    """Shade a physically realistic covered parking-bay floor in lot coordinates.

    Layout (lot frame):
    - Covered parking bays along X_lot in [-5.3, -0.1]:
      * Center target stall: Y_lot in [-1.35, +1.35] (2.7 m wide x 5.2 m long)
      * Left / Right adjacent stalls: Y_lot in [1.35, 4.05], [-4.05, -1.35]
      * Outer bays beyond |Y_lot| > 4.05
    - Driving aisle in X_lot in [-0.1, +6.6], with dashed centerline at X_lot = +3.25
    - Across-aisle stalls in X_lot in [+6.6, +11.6]
    - Canopy shadow gradient darkening smoothly as X_lot < -0.6 m
    - Vehicle-local ambient occlusion computed from (ego_x, ego_y) so the
      car shadow stays anchored beneath the ego vehicle as it reverses.
    """
    grain = (
        np.sin(bx * 17.7 + by * 13.1) * 0.5
        + np.sin(bx * 39.3 - by * 27.9) * 0.5
    ) * 4.5
    base = np.empty(bx.shape + (3,), dtype=np.float32)
    base[..., 0] = 62.0 + grain
    base[..., 1] = 62.0 + grain
    base[..., 2] = 60.0 + grain

    # Subtle concrete expansion joints (2.7 m lateral x 2.6 m longitudinal)
    joint_y = np.abs(np.mod(by, 2.7) - 1.35) < 0.014
    joint_x = np.abs(np.mod(bx + 5.3, 2.6) - 1.3) < 0.014
    base[joint_y | joint_x] = (50.0, 50.0, 49.0)

    def _aa_band(dist: np.ndarray, half_w: float, edge: float = 0.025) -> np.ndarray:
        return np.clip((half_w + edge - dist) / (2.0 * edge), 0.0, 1.0)

    # Painted parking stall dividers at Y = +-1.35, +-4.05, +-6.75 (bay edges, NOT centers!)
    in_stall_row = (bx >= -5.35) & (bx <= -0.05) & (np.abs(by) <= 6.85)
    d_sep = np.abs(np.mod(by, 2.7) - 1.35)
    w_sep = np.where(in_stall_row, _aa_band(d_sep, 0.055), 0.0)
    w_back = np.where(np.abs(by) <= 6.85, _aa_band(np.abs(bx + 5.30), 0.055), 0.0)

    # Across-aisle parking bays (X in [6.6, 11.6])
    across_row = (bx >= 6.6) & (bx <= 11.6) & (np.abs(by) <= 8.15)
    w_across_sep = np.where(across_row, _aa_band(d_sep, 0.055), 0.0)
    w_across_front = np.where(np.abs(by) <= 8.15, _aa_band(np.abs(bx - 6.6), 0.055), 0.0)

    w_white = np.maximum.reduce([w_sep, w_back, w_across_sep, w_across_front])
    if np.any(w_white > 0.0):
        white_col = np.array([224.0, 226.0, 228.0], dtype=np.float32)
        base = base * (1.0 - w_white[..., np.newaxis]) + white_col * w_white[..., np.newaxis]

    # Dashed driving-aisle centerline at X = +3.25 m
    in_dash = np.mod(by + 20.0, 2.4) < 1.1
    w_aisle = np.where(in_dash, _aa_band(np.abs(bx - 3.25), 0.045), 0.0)

    # Subtle yellow highlight ticks at target bay entrance corners (-0.1, +-1.35)
    in_tick = (bx >= -0.65) & (bx <= -0.05)
    w_tick = np.where(in_tick, _aa_band(np.abs(np.abs(by) - 1.35), 0.060), 0.0)
    w_yellow = np.maximum(w_aisle, w_tick)
    if np.any(w_yellow > 0.0):
        yellow_col = np.array([68.0, 198.0, 236.0], dtype=np.float32)
        base = base * (1.0 - w_yellow[..., np.newaxis]) + yellow_col * w_yellow[..., np.newaxis]

    # Overhead parking-canopy shadow entering the stall row (X < -0.4 m)
    canopy_t = np.clip((-0.4 - bx) / 2.2, 0.0, 1.0)
    canopy_shade = 1.0 - 0.34 * (canopy_t * canopy_t * (3.0 - 2.0 * canopy_t))
    base *= canopy_shade[..., np.newaxis].astype(np.float32)

    # Ego vehicle-attached soft ambient occlusion (stays under ego car!)
    dx_car = np.maximum(np.abs(ego_x) - 2.35, 0.0)
    dy_car = np.maximum(np.abs(ego_y) - 0.92, 0.0)
    dist_car = np.hypot(dx_car, dy_car)
    ao = np.clip(0.45 + 0.55 * (dist_car / 0.55), 0.45, 1.0)
    base *= ao[..., np.newaxis].astype(np.float32)
    return base


def _parked_sedan_boxes(cx: float, cy: float, body_bgr: Tuple[float, float, float]) -> List[BoxObstacle]:
    """Build a realistic multi-part parked sedan (body + inset cabin) centered at (cx, cy)."""
    hl = 2.15
    hw = 0.86
    cabin_bgr = (body_bgr[0] * 0.42, body_bgr[1] * 0.42, body_bgr[2] * 0.42)
    return [
        BoxObstacle(
            x_min=cx - hl,
            x_max=cx + hl,
            y_min=cy - hw,
            y_max=cy + hw,
            z_min=0.14,
            height=0.68,
            color_bgr=body_bgr,
        ),
        BoxObstacle(
            x_min=cx - hl * 0.50,
            x_max=cx + hl * 0.36,
            y_min=cy - hw * 0.78,
            y_max=cy + hw * 0.78,
            z_min=0.68,
            height=1.18,
            color_bgr=cabin_bgr,
        ),
    ]


def compute_reverse_parking_trajectory(
    num_frames: int = 24,
    wheelbase: float = 2.85,
    rear_axle_x: float = -1.425,
    parked_center_x: float = -2.65,
    step_m: float = 0.27,
    max_steer_deg: float = 32.0,
) -> List[Tuple[float, float, float, float]]:
    """Compute a kinematically exact, collision-free reverse-parking trajectory.

    Constructed via time-reversible Ackermann bicycle integration starting from
    the parked pose ``(parked_center_x, 0.0, yaw=0.0)`` so the ego vehicle never
    slips laterally and its instantaneous steering angle matches the tangent path
    into the target stall.

    Returns:
        List of ``(ego_x, ego_y, ego_yaw_rad, steer_deg)`` in parking-lot world frame.
    """
    xr = parked_center_x + rear_axle_x
    yr = 0.0
    psi = 0.0
    poses_fwd: List[Tuple[float, float, float, float]] = [
        (xr - rear_axle_x * math.cos(psi), yr - rear_axle_x * math.sin(psi), psi, 0.0)
    ]
    n_steps = max(num_frames - 1, 1)
    for k in range(n_steps):
        u = k / float(max(n_steps - 1, 1))
        if u < 0.24:
            delta = 0.0
        else:
            t = min(1.0, (u - 0.24) / 0.62)
            delta = -max_steer_deg * math.sin(t * math.pi * 0.5)
        dpsi = (step_m / wheelbase) * math.tan(math.radians(delta))
        psi_mid = psi + 0.5 * dpsi
        xr += step_m * math.cos(psi_mid)
        yr += step_m * math.sin(psi_mid)
        psi += dpsi
        xc = xr - rear_axle_x * math.cos(psi)
        yc = yr - rear_axle_x * math.sin(psi)
        poses_fwd.append((xc, yc, psi, float(delta)))

    return list(reversed(poses_fwd))


def _intersect_cylinder(
    origin: np.ndarray,
    dirs: np.ndarray,
    cyl: CylinderObstacle,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ray-finite-vertical-cylinder intersection (side + top cap)."""
    ox = origin[0] - cyl.x
    oy = origin[1] - cyl.y
    oz = origin[2]

    dx = dirs[..., 0]
    dy = dirs[..., 1]
    dz = dirs[..., 2]

    a = dx * dx + dy * dy
    b = 2.0 * (ox * dx + oy * dy)
    c = ox * ox + oy * oy - cyl.radius * cyl.radius
    disc = b * b - 4.0 * a * c

    t_best = np.full(dx.shape, np.inf, dtype=np.float64)
    n_best = np.zeros(dirs.shape, dtype=np.float64)

    valid_quad = (a > 1e-12) & (disc >= 0.0)
    sqrt_disc = np.sqrt(np.where(valid_quad, disc, 0.0))
    safe_a = np.where(a > 1e-12, a, 1.0)

    for sign in (-1.0, 1.0):
        t = (-b + sign * sqrt_disc) / (2.0 * safe_a)
        zh = oz + t * dz
        hit = valid_quad & (t > 1e-4) & (t < t_best) & (zh >= 0.0) & (zh <= cyl.height)
        if np.any(hit):
            t_best[hit] = t[hit]
            nx = (ox + t[hit] * dx[hit]) / cyl.radius
            ny = (oy + t[hit] * dy[hit]) / cyl.radius
            n_best[hit, 0] = nx
            n_best[hit, 1] = ny
            n_best[hit, 2] = 0.0

    # Top cap at Z = height
    hit_cap_cand = np.abs(dz) > 1e-9
    t_cap = np.where(hit_cap_cand, (cyl.height - oz) / np.where(hit_cap_cand, dz, 1.0), np.inf)
    hx = ox + t_cap * dx
    hy = oy + t_cap * dy
    hit_cap = hit_cap_cand & (t_cap > 1e-4) & (t_cap < t_best) & (hx * hx + hy * hy <= cyl.radius * cyl.radius)
    if np.any(hit_cap):
        t_best[hit_cap] = t_cap[hit_cap]
        n_best[hit_cap] = (0.0, 0.0, 1.0)

    hit_z = oz + t_best * dz
    col = np.empty(dirs.shape, dtype=np.float32)
    col[...] = np.array(cyl.color_b, dtype=np.float32)
    finite_hit = np.isfinite(t_best)
    if np.any(finite_hit):
        stripe_vals = np.floor(np.maximum(hit_z[finite_hit], 0.0) / cyl.stripe_height).astype(np.int32)
        stripe_mask = (stripe_vals % 2) == 0
        col_hit = col[finite_hit]
        col_hit[stripe_mask] = np.array(cyl.color_a, dtype=np.float32)
        col[finite_hit] = col_hit
    return t_best, n_best, col


def _intersect_box(
    origin: np.ndarray,
    dirs: np.ndarray,
    box: BoxObstacle,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slab-method ray-AABB intersection for 3D rectangular obstacles."""
    bounds_min = np.array([box.x_min, box.y_min, box.z_min], dtype=np.float64)
    bounds_max = np.array([box.x_max, box.y_max, box.height], dtype=np.float64)

    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), 1e30)
    t0 = (bounds_min - origin) * inv_d
    t1 = (bounds_max - origin) * inv_d
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)

    t_enter = np.max(tmin, axis=-1)
    t_exit = np.min(tmax, axis=-1)
    hit = (t_exit >= np.maximum(t_enter, 1e-4)) & (t_enter > 1e-4)

    t_best = np.where(hit, t_enter, np.inf)
    n_best = np.zeros(dirs.shape, dtype=np.float64)
    if np.any(hit):
        axis = np.argmax(tmin, axis=-1)
        for ax in range(3):
            m = hit & (axis == ax)
            if np.any(m):
                n_best[m, ax] = -np.sign(dirs[m, ax])

    col = np.empty(dirs.shape, dtype=np.float32)
    col[...] = np.array(box.color_bgr, dtype=np.float32)
    return t_best, n_best, col


def render_fisheye_scene(
    K: np.ndarray,
    D: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    img_w: int,
    img_h: int,
    pads: Sequence[GroundCheckerboard] = (),
    cylinders: Sequence[CylinderObstacle] = (),
    boxes: Sequence[BoxObstacle] = (),
    show_metric_grid: bool = True,
    show_parking_lines: bool = True,
    exposure_scale: float = 1.0,
    color_gains_bgr: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    vignetting_coeffs: Optional[Tuple[float, float]] = None,
    specular_strength: float = 0.0,
    noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a synthetic equidistant fisheye BGR image from world geometry."""
    rays_cam, valid_fov = pixel_rays_cam(img_w, img_h, K, D)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    origin = (-R.T @ t).ravel()
    dirs_w = rays_cam @ R  # R^T applied to column vectors

    img = np.empty((img_h, img_w, 3), dtype=np.float32)
    # Sky gradient above horizon
    sky_t = np.clip(dirs_w[..., 2], 0.0, 1.0)[..., np.newaxis]
    img[...] = (1.0 - sky_t) * np.array([215.0, 200.0, 185.0]) + sky_t * np.array([185.0, 130.0, 85.0])

    # Closest hit buffer
    t_min = np.full((img_h, img_w), np.inf, dtype=np.float64)

    sun_dir = np.array([0.35, 0.25, 0.90], dtype=np.float64)
    sun_dir /= np.linalg.norm(sun_dir)

    # Ground plane Z = 0
    dz = dirs_w[..., 2]
    hit_g = valid_fov & (dz < -1e-6)
    t_g = np.where(hit_g, -origin[2] / np.where(hit_g, dz, -1.0), np.inf)
    hit_g = hit_g & (t_g > 1e-4) & (t_g < 45.0)
    if np.any(hit_g):
        gx = origin[0] + t_g[hit_g] * dirs_w[hit_g, 0]
        gy = origin[1] + t_g[hit_g] * dirs_w[hit_g, 1]
        ground_col = _shade_ground(
            gx,
            gy,
            pads=pads,
            show_metric_grid=show_metric_grid,
            show_parking_lines=show_parking_lines,
        )
        if specular_strength > 0.0:
            # View-dependent Blinn-Phong wet-asphalt reflection breaks Lambertian assumption
            view_dir = -dirs_w[hit_g]
            half_vec = sun_dir[None, :] + view_dir
            half_norm = np.linalg.norm(half_vec, axis=-1, keepdims=True)
            half_vec = half_vec / np.maximum(half_norm, 1e-8)
            spec = np.power(np.clip(half_vec[:, 2], 0.0, 1.0), 24.0) * float(specular_strength) * 165.0
            ground_col = ground_col + spec[:, np.newaxis].astype(np.float32)
        img[hit_g] = ground_col
        t_min[hit_g] = t_g[hit_g]

    for cyl in cylinders:
        tc, nc, cc = _intersect_cylinder(origin, dirs_w, cyl)
        m = valid_fov & (tc < t_min)
        if np.any(m):
            ndotl = np.clip(np.sum(nc[m] * sun_dir, axis=-1), 0.0, 1.0)
            shade = (0.45 + 0.55 * ndotl).astype(np.float32)[..., np.newaxis]
            img[m] = cc[m] * shade
            t_min[m] = tc[m]

    for box in boxes:
        tb, nb, cb = _intersect_box(origin, dirs_w, box)
        m = valid_fov & (tb < t_min)
        if np.any(m):
            ndotl = np.clip(np.sum(nb[m] * sun_dir, axis=-1), 0.0, 1.0)
            shade = (0.45 + 0.55 * ndotl).astype(np.float32)[..., np.newaxis]
            img[m] = cb[m] * shade
            t_min[m] = tb[m]

    # Mask pixels outside valid fisheye circle
    img[~valid_fov] = 0.0

    # Optical radial vignetting falloff V(r) = 1 + v1*r^2 + v2*r^4
    if vignetting_coeffs is not None:
        v1, v2 = vignetting_coeffs
        cx_v, cy_v = float(K[0, 2]), float(K[1, 2])
        r_max = max(float(np.hypot(cx_v, cy_v)), 1.0)
        uu, vv = np.meshgrid(np.arange(img_w, dtype=np.float32), np.arange(img_h, dtype=np.float32))
        r2 = ((uu - cx_v) ** 2 + (vv - cy_v) ** 2) / (r_max * r_max)
        vig = np.clip(1.0 + float(v1) * r2 + float(v2) * (r2 * r2), 0.15, 1.2)
        img *= vig[..., np.newaxis]

    # Photometric exposure / white-balance perturbation
    gains = np.array(color_gains_bgr, dtype=np.float32).reshape(1, 1, 3) * float(exposure_scale)
    img *= gains

    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        img += gen.normal(0.0, noise_std, size=img.shape).astype(np.float32)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def render_intrinsic_checkerboard(
    K: np.ndarray,
    D: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    img_w: int,
    img_h: int,
    pattern_w: int = 7,
    pattern_h: int = 7,
    square_size: float = 0.25,
    noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a planar checkerboard at Z = 0 for fisheye intrinsic calibration."""
    rays_cam, valid_fov = pixel_rays_cam(img_w, img_h, K, D)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    origin = (-R.T @ t).ravel()
    dirs_w = rays_cam @ R

    img = np.full((img_h, img_w, 3), 185.0, dtype=np.float32)
    dz = dirs_w[..., 2]
    hit = valid_fov & (dz < -1e-6)
    t_hit = np.where(hit, -origin[2] / np.where(hit, dz, -1.0), np.inf)
    hit &= t_hit > 1e-4

    if np.any(hit):
        gx = origin[0] + t_hit[hit] * dirs_w[hit, 0]
        gy = origin[1] + t_hit[hit] * dirs_w[hit, 1]

        # Inner corners span [0..(pattern_w-1)*sq] x [0..(pattern_h-1)*sq]
        # Outer board adds one square on each side + small white quiet zone
        u = gx / square_size
        v = gy / square_size
        in_board = (u >= -1.0) & (u < pattern_w) & (v >= -1.0) & (v < pattern_h)
        in_quiet = (u >= -1.35) & (u < pattern_w + 0.35) & (v >= -1.35) & (v < pattern_h + 0.35)

        col = np.full((gx.shape[0], 3), 185.0, dtype=np.float32)
        col[in_quiet] = 245.0
        if np.any(in_board):
            ci = np.floor(u[in_board]).astype(np.int32)
            ri = np.floor(v[in_board]).astype(np.int32)
            dark = ((ci + ri) % 2) == 0
            col[in_board] = np.where(dark[..., np.newaxis], 20.0, 245.0).astype(np.float32)
        img[hit] = col

    img[~valid_fov] = 0.0
    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        img += gen.normal(0.0, noise_std, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def default_intrinsic_view_poses(
    pattern_w: int = 7,
    pattern_h: int = 7,
    square_size: float = 0.25,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate 15 diverse checkerboard poses (distance, tilt, roll, off-center)."""
    cx = (pattern_w - 1) * square_size * 0.5
    cy = (pattern_h - 1) * square_size * 0.5

    specs = [
        # (offset_x, offset_y, height, tilt_x_deg, tilt_y_deg, roll_deg)
        # Group A: Centered distance sweep
        (0.0, 0.0, 1.00, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.72, 0.0, 0.0, 20.0),
        (0.0, 0.0, 1.45, 0.0, 0.0, -35.0),
        # Group B: Off-center views pushing corners toward lens periphery (constrains k1-k4)
        (0.65, 0.45, 0.90, -24.0, 28.0, 0.0),
        (-0.65, 0.45, 0.90, -24.0, -28.0, 0.0),
        (0.65, -0.45, 0.90, 24.0, 28.0, 0.0),
        (-0.65, -0.45, 0.90, 24.0, -28.0, 0.0),
        # Group C: Steep oblique tilts
        (0.95, 0.0, 0.95, 0.0, 40.0, 10.0),
        (-0.95, 0.0, 0.95, 0.0, -40.0, -10.0),
        (0.0, 0.78, 0.95, -36.0, 0.0, 15.0),
        (0.0, -0.78, 0.95, 36.0, 0.0, -15.0),
        # Group D: Diagonal + roll diversity
        (0.50, 0.45, 1.15, -18.0, 20.0, 40.0),
        (-0.50, 0.45, 1.15, -18.0, -20.0, -40.0),
        (0.50, -0.45, 1.15, 18.0, 20.0, -45.0),
        (-0.50, -0.45, 1.15, 18.0, -20.0, 45.0),
    ]
    poses = []
    # Base camera looks straight down at Z=0: +Z_c = -Z_w, +X_c = +X_w, +Y_c = -Y_w
    R_down = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    for ox, oy, h, rx, ry, rz in specs:
        cam_pos = np.array([cx + ox, cy + oy, h], dtype=np.float64).reshape(3, 1)
        R_tilt = Rotation.from_euler("ZYX", [rz, ry, rx], degrees=True).as_matrix()
        R_cw = R_tilt @ R_down
        R_wc = R_cw.T
        rvec, _ = cv2.Rodrigues(R_wc)
        tvec = (-R_wc @ cam_pos).reshape(3, 1)
        poses.append((rvec.astype(np.float64), tvec.astype(np.float64)))
    return poses


def generate_synthetic_dataset(
    data_dir: str,
    img_w: int = 1280,
    img_h: int = 960,
    pad_centers: Optional[Dict[str, Tuple[float, float]]] = None,
    intr_pattern_w: int = 7,
    intr_pattern_h: int = 7,
    intr_square_size: float = 0.25,
    extr_pattern_w: int = 7,
    extr_pattern_h: int = 5,
    extr_square_size: float = 0.25,
    exposure_scales: Optional[Dict[str, float]] = None,
    color_gains_bgr: Optional[Dict[str, Tuple[float, float, float]]] = None,
    noise_std: float = 0.0,
    include_obstacles: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate a full synthetic dataset (intrinsic + extrinsic + eval + GT JSON)."""
    import os
    from svm.io import ProjectPaths, save_json

    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.intrinsic_images_dir, exist_ok=True)
    os.makedirs(paths.extrinsic_images_dir, exist_ok=True)
    os.makedirs(paths.extrinsic_eval_images_dir, exist_ok=True)

    K, D, extrinsics = default_surround_rig(img_w=img_w, img_h=img_h)
    centers = pad_centers or {
        "Cam_Front": (3.5, 0.0),
        "Cam_Back": (-3.5, 0.0),
        "Cam_Left": (0.0, 2.0),
        "Cam_Right": (0.0, -2.0),
    }
    pads = default_calibration_pads(
        centers, pattern_w=extr_pattern_w, pattern_h=extr_pattern_h, square_size=extr_square_size
    )
    cylinders, boxes = default_parking_obstacles() if include_obstacles else ([], [])
    rng = np.random.default_rng(seed)

    # 1. Intrinsic calibration captures
    intr_poses = default_intrinsic_view_poses(intr_pattern_w, intr_pattern_h, intr_square_size)
    for i, (rvec, tvec) in enumerate(intr_poses):
        img = render_intrinsic_checkerboard(
            K,
            D,
            rvec,
            tvec,
            img_w,
            img_h,
            pattern_w=intr_pattern_w,
            pattern_h=intr_pattern_h,
            square_size=intr_square_size,
            noise_std=noise_std,
            rng=rng,
        )
        cv2.imwrite(os.path.join(paths.intrinsic_images_dir, f"intrinsic_calib_{i:02d}.png"), img)

    # 2. Extrinsic calibration captures (each camera sees only its own pad cleanly)
    for cam, (rvec, tvec) in extrinsics.items():
        own_pad = [p for p in pads if p.cam_name == cam]
        img = render_fisheye_scene(
            K,
            D,
            rvec,
            tvec,
            img_w,
            img_h,
            pads=own_pad,
            cylinders=(),
            boxes=(),
            show_metric_grid=False,
            show_parking_lines=False,
            exposure_scale=1.0,
            noise_std=noise_std,
            rng=rng,
        )
        cv2.imwrite(os.path.join(paths.extrinsic_images_dir, f"{cam}.png"), img)

    # 3. Evaluation & stitching captures (consistent scene visibility across all cameras)
    for cam, (rvec, tvec) in extrinsics.items():
        exp = exposure_scales.get(cam, 1.0) if exposure_scales else 1.0
        cg = color_gains_bgr.get(cam, (1.0, 1.0, 1.0)) if color_gains_bgr else (1.0, 1.0, 1.0)
        img = render_fisheye_scene(
            K,
            D,
            rvec,
            tvec,
            img_w,
            img_h,
            pads=(),
            cylinders=cylinders,
            boxes=boxes,
            show_metric_grid=True,
            show_parking_lines=True,
            exposure_scale=exp,
            color_gains_bgr=cg,
            noise_std=noise_std,
            rng=rng,
        )
        cv2.imwrite(os.path.join(paths.extrinsic_eval_images_dir, f"{cam}.png"), img)

    gt = {
        "image_size": [img_w, img_h],
        "K": K.tolist(),
        "D": D.tolist(),
        "extrinsics": {
            cam: {"rvec": r.ravel().tolist(), "tvec": t.ravel().tolist()}
            for cam, (r, t) in extrinsics.items()
        },
        "noise_std": noise_std,
        "include_obstacles": include_obstacles,
        "exposure_scales": exposure_scales,
        "color_gains_bgr": {k: list(v) for k, v in color_gains_bgr.items()} if color_gains_bgr else None,
        "seed": seed,
    }
    gt_path = os.path.join(data_dir, "ground_truth.json")
    save_json(gt_path, gt)
    return gt


def render_parking_maneuver_sequence(
    num_frames: int = 24,
    img_w: int = 640,
    img_h: int = 480,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray]], List[Dict[str, object]]]:
    """Render a kinematically exact reverse-parking maneuver with realistic environment.

    Uses true Ackermann bicycle-model integration to back the ego vehicle from
    the driving aisle into a 2.7 m x 5.2 m covered bay flanked by parked sedans,
    a rear wheel stop, concrete garage walls/columns, and realistic canopy
    exposure drop on ``Cam_Back`` (down to 0.63x).
    """
    K, D, extrinsics = default_surround_rig(img_w=img_w, img_h=img_h)
    rays_cam, valid_fov = pixel_rays_cam(img_w, img_h, K, D)
    sun_dir = np.array([0.35, 0.25, 0.90], dtype=np.float64)
    sun_dir /= np.linalg.norm(sun_dir)

    cam_rays = {}
    for cam, (rvec, tvec) in extrinsics.items():
        R, _ = cv2.Rodrigues(rvec)
        origin = (-R.T @ tvec).ravel()
        cam_rays[cam] = (origin, rays_cam @ R)

    # Realistic parking-lot surroundings in fixed lot world coordinates
    lot_boxes: List[BoxObstacle] = []
    # Two adjacent parked sedans centered inside neighboring 2.7 m bays (Y = +-2.75 m)
    lot_boxes.extend(_parked_sedan_boxes(cx=-2.70, cy=2.82, body_bgr=(120.0, 96.0, 76.0)))
    lot_boxes.extend(_parked_sedan_boxes(cx=-2.70, cy=-2.82, body_bgr=(80.0, 96.0, 122.0)))
    # Concrete wheel-stop curb cleanly behind rear tires (rear tires stop at ~-4.42 m)
    lot_boxes.append(
        BoxObstacle(
            x_min=-4.68, x_max=-4.50, y_min=-0.95, y_max=0.95,
            z_min=0.0, height=0.11, color_bgr=(60.0, 180.0, 215.0),
        )
    )
    # Parking garage concrete perimeter walls (prevents unnatural empty sky ring on 3D bowl)
    lot_boxes.extend(
        [
            BoxObstacle(x_min=-6.2, x_max=-5.8, y_min=-12.0, y_max=12.0, z_min=0.0, height=2.6, color_bgr=(92.0, 95.0, 98.0)),
            BoxObstacle(x_min=11.5, x_max=12.0, y_min=-12.0, y_max=12.0, z_min=0.0, height=2.6, color_bgr=(102.0, 105.0, 108.0)),
            BoxObstacle(x_min=-6.2, x_max=12.0, y_min=9.2, y_max=9.6, z_min=0.0, height=2.6, color_bgr=(96.0, 99.0, 102.0)),
            BoxObstacle(x_min=-6.2, x_max=12.0, y_min=-9.6, y_max=-9.2, z_min=0.0, height=2.6, color_bgr=(96.0, 99.0, 102.0)),
        ]
    )
    # Safety bollards cleanly outside the rear stall corners
    lot_cyls = [
        CylinderObstacle(x=-5.55, y=1.42, radius=0.13, height=1.15),
        CylinderObstacle(x=-5.55, y=-1.42, radius=0.13, height=1.15),
    ]

    trajectory = compute_reverse_parking_trajectory(num_frames=num_frames)
    seq: List[Dict[str, object]] = []

    for f_idx, (ego_x, ego_y, ego_yaw, steer_deg) in enumerate(trajectory):
        u = f_idx / float(max(num_frames - 1, 1))
        cos_y, sin_y = math.cos(ego_yaw), math.sin(ego_yaw)

        # Realistic exposure drop as rear enters covered parking bay canopy
        cam_exposures = {
            "Cam_Front": 1.05 + 0.15 * u,
            "Cam_Left": 1.00 - 0.12 * u,
            "Cam_Right": 1.02 - 0.08 * u,
            "Cam_Back": 1.05 - 0.42 * u,  # drops smoothly to 0.63x under bay shadow
        }

        frames_bgr: Dict[str, np.ndarray] = {}
        for cam, (origin, dirs_w) in cam_rays.items():
            img = np.empty((img_h, img_w, 3), dtype=np.float32)
            # Subtle parking-garage ceiling / overcast horizon gradient
            sky_t = np.clip(dirs_w[..., 2], 0.0, 1.0)[..., np.newaxis]
            img[...] = (1.0 - sky_t) * np.array([108.0, 112.0, 116.0]) + sky_t * np.array([72.0, 76.0, 82.0])
            t_min = np.full((img_h, img_w), np.inf, dtype=np.float64)

            o_lot = np.array(
                [
                    ego_x + cos_y * origin[0] - sin_y * origin[1],
                    ego_y + sin_y * origin[0] + cos_y * origin[1],
                    origin[2],
                ],
                dtype=np.float64,
            )
            dirs_lot = np.stack(
                (
                    cos_y * dirs_w[..., 0] - sin_y * dirs_w[..., 1],
                    sin_y * dirs_w[..., 0] + cos_y * dirs_w[..., 1],
                    dirs_w[..., 2],
                ),
                axis=-1,
            )

            dz = dirs_lot[..., 2]
            hit_g = valid_fov & (dz < -1e-6)
            t_g = np.where(hit_g, -o_lot[2] / np.where(hit_g, dz, -1.0), np.inf)
            hit_g &= (t_g > 1e-4) & (t_g < 45.0)
            if np.any(hit_g):
                bx = o_lot[0] + t_g[hit_g] * dirs_lot[hit_g, 0]
                by = o_lot[1] + t_g[hit_g] * dirs_lot[hit_g, 1]
                vx = origin[0] + t_g[hit_g] * dirs_w[hit_g, 0]
                vy = origin[1] + t_g[hit_g] * dirs_w[hit_g, 1]
                img[hit_g] = _shade_parking_lot_ground(bx, by, vx, vy)
                t_min[hit_g] = t_g[hit_g]

            for cyl in lot_cyls:
                tc, nc, cc = _intersect_cylinder(o_lot, dirs_lot, cyl)
                m = valid_fov & (tc < t_min)
                if np.any(m):
                    ndotl = np.clip(np.sum(nc[m] * sun_dir, axis=-1), 0.0, 1.0)
                    img[m] = cc[m] * (0.45 + 0.55 * ndotl).astype(np.float32)[..., np.newaxis]
                    t_min[m] = tc[m]

            for box in lot_boxes:
                tb, nb, cb = _intersect_box(o_lot, dirs_lot, box)
                m = valid_fov & (tb < t_min)
                if np.any(m):
                    ndotl = np.clip(np.sum(nb[m] * sun_dir, axis=-1), 0.0, 1.0)
                    img[m] = cb[m] * (0.45 + 0.55 * ndotl).astype(np.float32)[..., np.newaxis]
                    t_min[m] = tb[m]

            img[~valid_fov] = 0.0
            img *= float(cam_exposures[cam])
            frames_bgr[cam] = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

        seq.append(
            {
                "frame_idx": f_idx,
                "ego_pose": (float(ego_x), float(ego_y), float(math.degrees(ego_yaw))),
                "steering_deg": float(steer_deg),
                "exposures": cam_exposures,
                "frames_bgr": frames_bgr,
            }
        )

    return K, D, extrinsics, seq
