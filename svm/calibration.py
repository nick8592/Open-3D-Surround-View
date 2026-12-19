"""Fisheye chessboard detection, extrinsic pose solving, and calibration metrics."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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


def _bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exact unquantized float64 bilinear interpolation (avoids cv2.remap 1/32-px snapping)."""
    h, w = img.shape[:2]
    uf = np.clip(u, 0.0, float(w - 1))
    vf = np.clip(v, 0.0, float(h - 1))
    x0 = np.floor(uf).astype(np.int32)
    y0 = np.floor(vf).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = uf - x0
    wy = vf - y0
    return (
        (1.0 - wx) * (1.0 - wy) * img[y0, x0]
        + wx * (1.0 - wy) * img[y0, x1]
        + (1.0 - wx) * wy * img[y1, x0]
        + wx * wy * img[y1, x1]
    )


def refine_extrinsics_photometric(
    images: Mapping[str, np.ndarray],
    initial_extrinsics: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    K: np.ndarray,
    D: np.ndarray,
    pts_3d_hw3: np.ndarray,
    cameras: Optional[Sequence[str]] = None,
    anchor_cam: Optional[str] = "Cam_Front",
    optimize_translation: bool = False,
    max_samples_per_pair: int = 500,
    pose_prior_weight: float = 0.0,
    max_nfev: int = 300,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Self-calibrate drifted camera extrinsics using Z=0 overlap texture alignment.

    Runs coarse-to-fine (blurred -> sharp) Trust-Region Reflective optimization
    minimizing intensity-normalized photometric residuals at high-gradient ground
    points observed by adjacent camera pairs, without checkerboards. Uses
    unquantized float64 bilinear sampling so finite-difference Jacobians remain smooth.

    Args:
        anchor_cam: Camera held fixed to anchor the vehicle frame gauge (or None
            to optimize all cameras).
        optimize_translation: If False (default), holds each camera's optical
            center fixed and solves 3-DoF rotational mount drift, which avoids
            planar depth-rotation ambiguity on narrow ground strips.
    """
    from svm.projection import project_world_to_camera

    cam_list = list(cameras) if cameras is not None else list(initial_extrinsics.keys())
    if len(cam_list) < 2:
        return dict(initial_extrinsics)

    raw_grays = {
        cam: cv2.cvtColor(images[cam], cv2.COLOR_BGR2GRAY).astype(np.float64)
        for cam in cam_list
    }
    coarse_grays = {cam: cv2.GaussianBlur(g, (0, 0), 2.5) for cam, g in raw_grays.items()}
    fine_grays = {cam: cv2.GaussianBlur(g, (0, 0), 0.8) for cam, g in raw_grays.items()}

    # Pre-project ground points to locate textured overlap correspondences
    proj_masks = {}
    gx_by_cam = {}
    for cam in cam_list:
        r0, t0 = initial_extrinsics[cam]
        ih, iw = fine_grays[cam].shape[:2]
        mx, my, valid = project_world_to_camera(pts_3d_hw3, K, D, r0, t0, iw, ih)
        warped = cv2.remap(
            fine_grays[cam].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        sx = cv2.Sobel(warped, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(warped, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(sx, sy)
        valid_inner = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        proj_masks[cam] = valid_inner
        gx_by_cam[cam] = (warped, gmag)

    pair_pts: List[Tuple[int, int, np.ndarray, float]] = []
    for i in range(len(cam_list)):
        ci = cam_list[i]
        for j in range(i + 1, len(cam_list)):
            cj = cam_list[j]
            ov = proj_masks[ci] & proj_masks[cj]
            if int(np.count_nonzero(ov)) < 50:
                continue
            score = np.minimum(gx_by_cam[ci][1], gx_by_cam[cj][1])
            ys, xs = np.nonzero(ov & (score > 4.0))
            if len(ys) < 40:
                ys, xs = np.nonzero(ov)
            if len(ys) > max_samples_per_pair:
                idx = np.linspace(0, len(ys) - 1, max_samples_per_pair, dtype=np.int64)
                ys, xs = ys[idx], xs[idx]

            pts = pts_3d_hw3[ys, xs].reshape(-1, 1, 3).astype(np.float64)
            mi = max(float(np.mean(gx_by_cam[ci][0][ys, xs])), 1.0)
            mj = max(float(np.mean(gx_by_cam[cj][0][ys, xs])), 1.0)
            pair_scale = mj / mi
            pair_pts.append((i, j, pts, pair_scale))

    if not pair_pts:
        return dict(initial_extrinsics)

    opt_indices = [idx for idx, c in enumerate(cam_list) if c != anchor_cam]
    if not opt_indices:
        return dict(initial_extrinsics)

    fixed_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    R0_by_idx: Dict[int, np.ndarray] = {}
    C0_by_idx: Dict[int, np.ndarray] = {}
    for idx, c in enumerate(cam_list):
        r0 = np.asarray(initial_extrinsics[c][0], dtype=np.float64).reshape(3, 1)
        t0 = np.asarray(initial_extrinsics[c][1], dtype=np.float64).reshape(3, 1)
        fixed_poses[idx] = (r0, t0)
        R0, _ = cv2.Rodrigues(r0)
        R0_by_idx[idx] = R0
        C0_by_idx[idx] = (-R0.T @ t0).reshape(3, 1)

    dof = 6 if optimize_translation else 3
    if optimize_translation:
        x0_list = []
        for idx in opt_indices:
            r0, t0 = fixed_poses[idx]
            x0_list.extend(r0.ravel().tolist())
            x0_list.extend(t0.ravel().tolist())
        x_curr = np.asarray(x0_list, dtype=np.float64)
    else:
        x_curr = np.zeros(len(opt_indices) * 3, dtype=np.float64)
    x0 = x_curr.copy()

    def _unpack(params: np.ndarray) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        poses = dict(fixed_poses)
        for k, cam_idx in enumerate(opt_indices):
            off = k * dof
            if optimize_translation:
                poses[cam_idx] = (
                    params[off : off + 3].reshape(3, 1),
                    params[off + 3 : off + 6].reshape(3, 1),
                )
            else:
                dR, _ = cv2.Rodrigues(params[off : off + 3].reshape(3, 1))
                R = dR @ R0_by_idx[cam_idx]
                rvec, _ = cv2.Rodrigues(R)
                tvec = (-R @ C0_by_idx[cam_idx]).reshape(3, 1)
                poses[cam_idx] = (rvec, tvec)
        return poses

    for active_grays, nfev_budget in ((coarse_grays, max_nfev // 2), (fine_grays, max_nfev)):
        def _residuals(params: np.ndarray) -> np.ndarray:
            poses = _unpack(params)
            res_parts = []
            for i, j, pts_3d, pair_scale in pair_pts:
                ri, ti = poses[i]
                rj, tj = poses[j]
                pi, _ = cv2.fisheye.projectPoints(pts_3d, ri, ti, K, D)
                pj, _ = cv2.fisheye.projectPoints(pts_3d, rj, tj, K, D)
                pi2 = pi.reshape(-1, 2)
                pj2 = pj.reshape(-1, 2)
                vi = _bilinear_sample(active_grays[cam_list[i]], pi2[:, 0], pi2[:, 1])
                vj = _bilinear_sample(active_grays[cam_list[j]], pj2[:, 0], pj2[:, 1])
                res_parts.append(vi * pair_scale - vj)

            if pose_prior_weight > 0.0:
                res_parts.append((params - x0) * (pose_prior_weight * 255.0))
            return np.concatenate(res_parts)

        sol = least_squares(
            _residuals, x_curr, method="trf", loss="huber", f_scale=12.0,
            max_nfev=max(40, nfev_budget), diff_step=1e-4,
        )
        x_curr = sol.x

    final_poses = _unpack(x_curr)
    return {cam_list[idx]: final_poses[idx] for idx in range(len(cam_list))}


def validate_eol_calibration(
    K: np.ndarray,
    extrinsics: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    reproj_metrics: Mapping[str, Mapping[str, object]],
    intrinsic_rms_px: Optional[float] = None,
    max_intrinsic_rms_px: float = 0.75,
    max_extrinsic_reproj_px: float = 1.0,
    min_cam_height_m: float = 0.30,
    max_cam_height_m: float = 2.50,
    expected_yaw_deg: Optional[Mapping[str, float]] = None,
    max_yaw_dev_deg: float = 15.0,
) -> Dict[str, object]:
    """Validate automotive End-of-Line (EOL) factory calibration tolerance gates."""
    default_yaws = {
        "Cam_Front": 0.0,
        "Cam_Left": 90.0,
        "Cam_Back": 180.0,
        "Cam_Right": -90.0,
    }
    yaw_targets = expected_yaw_deg or default_yaws
    failures: List[str] = []
    cam_checks: Dict[str, Dict[str, object]] = {}

    if intrinsic_rms_px is not None and intrinsic_rms_px > max_intrinsic_rms_px:
        failures.append(
            f"Intrinsic RMS {intrinsic_rms_px:.4f} px exceeds limit {max_intrinsic_rms_px:.4f} px"
        )

    for cam, (rvec, tvec) in extrinsics.items():
        pos = camera_position_world(rvec, tvec)
        yaw, pitch, roll = pose_to_vehicle_euler(rvec)
        rep = reproj_metrics.get(cam, {})
        mean_px = rep.get("mean_px")

        cam_ok = True
        reasons = []
        if not (min_cam_height_m <= pos[2] <= max_cam_height_m):
            cam_ok = False
            reasons.append(f"Z={pos[2]:.3f}m outside [{min_cam_height_m}, {max_cam_height_m}]m")
        if mean_px is None or float(mean_px) > max_extrinsic_reproj_px:
            cam_ok = False
            reasons.append(f"reproj={mean_px} > {max_extrinsic_reproj_px}px")
        if cam in yaw_targets:
            dyaw = abs((yaw - yaw_targets[cam] + 180.0) % 360.0 - 180.0)
            if dyaw > max_yaw_dev_deg:
                cam_ok = False
                reasons.append(f"yaw dev {dyaw:.2f}deg > {max_yaw_dev_deg}deg")
        if not (5.0 <= pitch <= 75.0):
            cam_ok = False
            reasons.append(f"pitch={pitch:.2f}deg outside [5, 75]deg")

        if not cam_ok:
            failures.append(f"{cam}: " + "; ".join(reasons))
        cam_checks[cam] = {
            "passed": cam_ok,
            "position_m": [float(v) for v in pos],
            "euler_zyx_deg": {"yaw": yaw, "pitch": pitch, "roll": roll},
            "reproj_mean_px": mean_px,
            "reasons": reasons,
        }

    return {
        "passed": len(failures) == 0,
        "intrinsic_rms_px": intrinsic_rms_px,
        "aspect_fx_fy": float(K[0, 0] / K[1, 1]) if abs(K[1, 1]) > 1e-9 else None,
        "cameras": cam_checks,
        "failures": failures,
    }
