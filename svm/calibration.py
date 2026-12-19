"""Fisheye chessboard detection, extrinsic pose solving, and calibration metrics."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Canonical camera optical frame aligned with vehicle frame (+X forward, +Y left, +Z up):
# Camera axes in OpenCV convention: +Z_c forward (+X_v), +X_c right (-Y_v), +Y_c down (-Z_v).
R_CAM_TO_VEHICLE_BASE = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def detect_chessboard_corners(
    gray: np.ndarray,
    pattern_size: Tuple[int, int],
    use_sb: bool = True,
    clahe_fallback: bool = True,
) -> Tuple[bool, Optional[np.ndarray]]:
    """Detect chessboard inner corners with sub-pixel accuracy.

    Attempts OpenCV 4's sector-based detector (more robust to fisheye distortion),
    then optionally falls back to CLAHE-enhanced classical detection + cornerSubPix.
    """
    if use_sb and hasattr(cv2, "findChessboardCornersSB"):
        ret, corners = cv2.findChessboardCornersSB(
            gray,
            pattern_size,
            cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
        )
        if ret:
            return True, corners.astype(np.float32)

    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if clahe_fallback:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        target = clahe.apply(gray)
    else:
        target = gray

    ret, corners = cv2.findChessboardCorners(target, pattern_size, flags)
    if not ret:
        return False, None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners_refined.astype(np.float32)


def camera_position_world(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Compute camera optical center position in world coordinates: C = -R^T t."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    return (-R.T @ t).ravel()


def pose_to_vehicle_euler(rvec: np.ndarray) -> Tuple[float, float, float]:
    """Convert OpenCV world->camera rvec into vehicle-frame (yaw, pitch, roll) degrees (ZYX)."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    R_cw = R.T
    R_veh = R_cw @ R_CAM_TO_VEHICLE_BASE.T
    yaw, pitch, roll = Rotation.from_matrix(R_veh).as_euler("ZYX", degrees=True)
    return float(yaw), float(pitch), float(roll)


def project_fisheye_equidistant_numpy(
    obj_pts: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy reference implementation of the Kannala-Brandt equidistant model.

    Matches ``cv2.fisheye.projectPoints`` equations explicitly for learning:
        [X_c, Y_c, Z_c]^T = R * X_w + t
        a = X_c / Z_c,  b = Y_c / Z_c,  r = sqrt(a^2 + b^2)
        theta = atan(r)
        theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
        x_d = (theta_d / r) * a,  y_d = (theta_d / r) * b
        u = fx * x_d + skew * y_d + cx,  v = fy * y_d + cy
    """
    pts = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(1, 3)
    cam_pts = pts @ R.T + t

    # Use atan2 so angles >= 90 deg remain mathematically well-defined
    x_c = cam_pts[:, 0]
    y_c = cam_pts[:, 1]
    z_c = cam_pts[:, 2]
    r_xy = np.hypot(x_c, y_c)
    theta = np.arctan2(r_xy, z_c)

    k1, k2, k3, k4 = np.asarray(D, dtype=np.float64).ravel()[:4]
    t2 = theta * theta
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)

    scale = np.where(r_xy > 1e-12, theta_d / np.where(r_xy > 1e-12, r_xy, 1.0), 1.0)
    x_d = scale * x_c
    y_d = scale * y_c

    fx = float(K[0, 0])
    skew = float(K[0, 1])
    cx = float(K[0, 2])
    fy = float(K[1, 1])
    cy = float(K[1, 2])

    u = fx * x_d + skew * y_d + cx
    v = fy * y_d + cy
    return np.stack((u, v), axis=-1)


def refine_camera_pose_fisheye(
    obj_pts: np.ndarray,
    ordered_corners: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    rvec_init: np.ndarray,
    tvec_init: np.ndarray,
    loss: str = "soft_l1",
    f_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Refine extrinsics directly on the distorted fisheye image plane.

    ``SOLVEPNP_SQPNP`` runs on undistorted pinhole coordinates, so errors near
    the high-distortion lens periphery are unevenly weighted relative to true
    raw pixel residuals. This step performs robust non-linear least-squares
    optimization (TRF) minimizing ``||projectPoints(X) - x_det||``.
    """
    obj_f64 = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 1, 3)
    det_f64 = np.asarray(ordered_corners, dtype=np.float64).reshape(-1, 2)
    x0 = np.concatenate(
        [
            np.asarray(rvec_init, dtype=np.float64).ravel(),
            np.asarray(tvec_init, dtype=np.float64).ravel(),
        ]
    )

    def _residual(params: np.ndarray) -> np.ndarray:
        rvec = params[:3].reshape(3, 1)
        tvec = params[3:].reshape(3, 1)
        proj, _ = cv2.fisheye.projectPoints(obj_f64, rvec, tvec, K, D)
        return (proj.reshape(-1, 2) - det_f64).ravel()

    res = least_squares(_residual, x0, method="trf", loss=loss, f_scale=f_scale)
    return res.x[:3].reshape(3, 1), res.x[3:].reshape(3, 1)


def solve_camera_pose(
    obj_pts: np.ndarray,
    corners: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    refine: bool = False,
    refine_loss: str = "soft_l1",
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Solve fisheye camera extrinsics via undistortPoints + SOLVEPNP_SQPNP.

    Evaluates both forward and reversed corner orderings because OpenCV
    detectors may return 180°-rotated indices on symmetric ground pads. Selects
    the physically valid pose whose camera center is closer to the vehicle
    origin (0, 0) in the X-Y plane (and prefers Z > 0 above ground).

    Args:
        refine: If True, runs direct fisheye image-plane non-linear refinement
            after selecting the SQPNP initial pose.

    Returns:
        (rvec, tvec, ordered_corners, was_reversed) or None if PnP failed.
    """
    obj_pts_f64 = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    corners_fwd = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    corners_rev = corners_fwd[::-1].copy()

    def _eval(ordered: np.ndarray):
        undist = cv2.fisheye.undistortPoints(ordered, K, D, P=K)
        ok, rvec, tvec = cv2.solvePnP(
            obj_pts_f64, undist, K, None, flags=cv2.SOLVEPNP_SQPNP
        )
        if not ok:
            return None
        pos = camera_position_world(rvec, tvec)
        xy_dist = float(np.hypot(pos[0], pos[1]))
        # Prefer above-ground camera centers if one ordering flips Z < 0
        penalty = 0.0 if pos[2] >= 0.0 else 1e6
        return (rvec.astype(np.float64), tvec.astype(np.float64), pos), xy_dist + penalty

    res_fwd = _eval(corners_fwd)
    res_rev = _eval(corners_rev)

    if res_fwd is None and res_rev is None:
        return None
    if res_rev is None or (res_fwd is not None and res_fwd[1] <= res_rev[1]):
        rvec, tvec, ordered, was_rev = res_fwd[0][0], res_fwd[0][1], corners_fwd, False
    else:
        rvec, tvec, ordered, was_rev = res_rev[0][0], res_rev[0][1], corners_rev, True

    if refine:
        rvec, tvec = refine_camera_pose_fisheye(
            obj_pts_f64, ordered, K, D, rvec, tvec, loss=refine_loss
        )
    return rvec, tvec, ordered, was_rev


def compute_reprojection_error(
    obj_pts: np.ndarray,
    detected_corners: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    allow_reverse: bool = True,
) -> Dict[str, object]:
    """Compute fisheye reprojection error (mean, max, rmse in pixels)."""
    obj_reshaped = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 1, 3)
    projected, _ = cv2.fisheye.projectPoints(obj_reshaped, rvec, tvec, K, D)
    projected = projected.reshape(-1, 2)

    det = np.asarray(detected_corners, dtype=np.float64).reshape(-1, 2)
    err_fwd = np.linalg.norm(det - projected, axis=1)
    was_reversed = False
    err = err_fwd

    if allow_reverse:
        err_rev = np.linalg.norm(det[::-1] - projected, axis=1)
        if float(np.mean(err_rev)) < float(np.mean(err_fwd)):
            err = err_rev
            was_reversed = True

    return {
        "mean_px": float(np.mean(err)),
        "max_px": float(np.max(err)),
        "rmse_px": float(np.sqrt(np.mean(err * err))),
        "projected_pts": projected,
        "was_reversed": was_reversed,
    }


def compute_plumbline_metrics(
    corners: np.ndarray,
    pattern_w: int,
    pattern_h: int,
    K: np.ndarray,
    D: np.ndarray,
    new_K: np.ndarray,
) -> Dict[str, object]:
    """Compute row/column straightness deviation after fisheye undistortion."""
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    undist_pts = cv2.fisheye.undistortPoints(pts, K, D, P=new_K)
    grid = undist_pts.reshape(pattern_h, pattern_w, 2)

    errors = []
    for i in range(pattern_h):
        row = grid[i, :, :]
        vx, vy, x0, y0 = cv2.fitLine(row, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        denom = float(np.hypot(vx, vy))
        for j in range(pattern_w):
            pt = row[j]
            errors.append(abs((pt[0] - x0) * vy - (pt[1] - y0) * vx) / denom)

    for j in range(pattern_w):
        col = grid[:, j, :]
        vx, vy, x0, y0 = cv2.fitLine(col, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        denom = float(np.hypot(vx, vy))
        for i in range(pattern_h):
            pt = col[i]
            errors.append(abs((pt[0] - x0) * vy - (pt[1] - y0) * vx) / denom)

    err_arr = np.asarray(errors, dtype=np.float64)
    return {
        "mean_px": float(np.mean(err_arr)),
        "max_px": float(np.max(err_arr)),
        "variance_px2": float(np.var(err_arr)),
        "undistorted_grid": grid,
    }
