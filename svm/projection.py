"""Fisheye projection, blending masks, LUT generation, and real-time composition."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from svm.photometric import blend_multiband


# Nominal outward viewing angle (radians) of each surround camera in vehicle frame
CAMERA_YAW_RAD: Dict[str, float] = {
    "Cam_Front": 0.0,
    "Cam_Left": np.pi / 2.0,
    "Cam_Back": np.pi,
    "Cam_Right": -np.pi / 2.0,
}


def compute_camera_weight(
    map_x: np.ndarray,
    map_y: np.ndarray,
    img_w: int,
    img_h: int,
    valid_mask: np.ndarray,
    world_x: Optional[np.ndarray] = None,
    world_y: Optional[np.ndarray] = None,
    cam_name: Optional[str] = None,
    mask_radius_scale: float = 1.05,
    mask_mode: str = "elliptical",
    blend_mode: str = "radial",
    seam_feather_deg: float = 15.0,
    seam_angle_deg: float = 45.0,
) -> np.ndarray:
    """Compute per-pixel pre-normalized blending weight for a single camera.

    Args:
        map_x, map_y: Projected pixel coordinates on the source fisheye image.
        img_w, img_h: Source fisheye image dimensions.
        valid_mask:   Boolean mask of physically valid pixels (z_cam > 0 and in bounds).
        world_x, world_y: Required only for ``blend_mode="seam_feather"``.
        cam_name:     Required only for ``blend_mode="seam_feather"``.
        mask_radius_scale: >1.0 retains more pixels near the sensor perimeter.
        mask_mode:    "elliptical" (normalizes x by w/2, y by h/2) or "circular".
        blend_mode:   "radial" (quadratic 1 - r^2 falloff) or "seam_feather"
                      (smooth angular transition centered on the seams at ``seam_angle_deg``).
        seam_feather_deg: Half-width of the angular feather band in degrees.
        seam_angle_deg: Seam direction measured from +X. Front/back cameras own
                      ``|theta| < seam_angle`` around their axis, side cameras own
                      ``90 - seam_angle``. Use the vehicle-corner angle
                      ``atan2(W/2, L/2)`` so seams run toward the car corners.
    """
    cx = (img_w - 1) / 2.0
    cy = (img_h - 1) / 2.0

    if mask_mode == "elliptical":
        rx = (img_w / 2.0) * mask_radius_scale
        ry = (img_h / 2.0) * mask_radius_scale
        radial_dist = np.sqrt(((map_x - cx) / rx) ** 2 + ((map_y - cy) / ry) ** 2)
    elif mask_mode == "circular":
        max_radius = (min(img_w, img_h) / 2.0) * mask_radius_scale
        radial_dist = np.sqrt((map_x - cx) ** 2 + (map_y - cy) ** 2) / max_radius
    else:
        raise ValueError(f"Unknown mask_mode: {mask_mode!r}")

    radial_weight = np.clip(1.0 - radial_dist * radial_dist, 0.0, 1.0)

    if blend_mode == "radial":
        weight = radial_weight
    elif blend_mode == "seam_feather":
        if world_x is None or world_y is None or cam_name not in CAMERA_YAW_RAD:
            raise ValueError(
                "blend_mode='seam_feather' requires world_x, world_y, and known cam_name"
            )
        theta = np.arctan2(world_y, world_x)
        cam_yaw = CAMERA_YAW_RAD[cam_name]
        # Wrapped angular distance from camera optical axis in [0, pi]
        ang_diff = np.abs(np.arctan2(np.sin(theta - cam_yaw), np.cos(theta - cam_yaw)))
        if not 0.0 < seam_angle_deg < 90.0:
            raise ValueError("seam_angle_deg must lie in (0, 90)")
        seam = np.deg2rad(seam_angle_deg)
        half_sector = seam if cam_name in ("Cam_Front", "Cam_Back") else (np.pi / 2.0 - seam)
        feather = np.deg2rad(max(seam_feather_deg, 1e-3))
        feather = min(feather, 0.5 * min(seam, np.pi / 2.0 - seam) + 1e-6)
        # Smoothstep transition: 1 inside sector, tiny floor outside so occluded
        # areas inside the vehicle footprint do not leave a dark bowtie artifact.
        t = np.clip((ang_diff - (half_sector - feather)) / (2.0 * feather), 0.0, 1.0)
        angular_weight = np.maximum(1.0 - (t * t * (3.0 - 2.0 * t)), 1e-4)
        # Keep mild radial modulation so extreme edge pixels never dominate
        weight = angular_weight * np.maximum(radial_weight, 1e-3)
    else:
        raise ValueError(f"Unknown blend_mode: {blend_mode!r}")

    return (weight * valid_mask.astype(np.float64)).astype(np.float32)


def project_world_to_camera(
    pts_3d_hw3: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    img_w: int,
    img_h: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project a grid of world 3D points (H, W, 3) onto a fisheye camera image.

    Returns:
        map_x:      (H, W) float32 x-pixel coordinates (invalid points set to -1.0)
        map_y:      (H, W) float32 y-pixel coordinates (invalid points set to -1.0)
        valid_mask: (H, W) bool mask where point is in front of camera and inside image
    """
    h, w = pts_3d_hw3.shape[:2]
    pts_flat = pts_3d_hw3.reshape(-1, 1, 3).astype(np.float64)

    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    pts_cam = R @ pts_flat.reshape(-1, 3).T + t
    z_cam = pts_cam[2, :].reshape(h, w)

    pts_2d, _ = cv2.fisheye.projectPoints(pts_flat, rvec, tvec, K, D)
    pts_2d = pts_2d.reshape(h, w, 2)

    raw_x = pts_2d[..., 0]
    raw_y = pts_2d[..., 1]

    finite = np.isfinite(raw_x) & np.isfinite(raw_y) & np.isfinite(z_cam)
    valid_mask = (
        finite
        & (z_cam > 0.0)
        & (raw_x >= 0.0)
        & (raw_x <= img_w - 1.0)
        & (raw_y >= 0.0)
        & (raw_y <= img_h - 1.0)
    )

    map_x = np.where(valid_mask, raw_x, -1.0).astype(np.float32)
    map_y = np.where(valid_mask, raw_y, -1.0).astype(np.float32)
    return map_x, map_y, valid_mask


def build_camera_lut(
    pts_3d_hw3: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    img_w: int,
    img_h: int,
    cam_name: Optional[str] = None,
    mask_radius_scale: float = 1.05,
    mask_mode: str = "elliptical",
    blend_mode: str = "radial",
    seam_feather_deg: float = 15.0,
    seam_angle_deg: float = 45.0,
) -> Dict[str, np.ndarray]:
    """Build projection map_x/map_y, valid_mask, and unnormalized weight for one camera."""
    map_x, map_y, valid_mask = project_world_to_camera(
        pts_3d_hw3, K, D, rvec, tvec, img_w, img_h
    )
    weight = compute_camera_weight(
        map_x,
        map_y,
        img_w,
        img_h,
        valid_mask,
        world_x=pts_3d_hw3[..., 0],
        world_y=pts_3d_hw3[..., 1],
        cam_name=cam_name,
        mask_radius_scale=mask_radius_scale,
        mask_mode=mask_mode,
        blend_mode=blend_mode,
        seam_feather_deg=seam_feather_deg,
        seam_angle_deg=seam_angle_deg,
    )
    return {
        "map_x": map_x,
        "map_y": map_y,
        "valid_mask": valid_mask,
        "weight": weight,
        "image_size": np.array([img_w, img_h], dtype=np.int32),
    }


def normalize_lut_weights(
    luts: Mapping[str, Dict[str, np.ndarray]]
) -> Dict[str, Dict[str, np.ndarray]]:
    """Normalize blending weights across cameras so overlapping valid pixels sum to 1.0."""
    if not luts:
        return {}
    first = next(iter(luts.values()))
    total = np.zeros_like(first["weight"], dtype=np.float32)
    for data in luts.values():
        total += data["weight"]

    safe_total = np.where(total > 1e-6, total, 1.0)
    normalized: Dict[str, Dict[str, np.ndarray]] = {}
    for cam, data in luts.items():
        w_norm = np.where(data["weight"] > 0.0, data["weight"] / safe_total, 0.0).astype(
            np.float32
        )
        entry = dict(data)
        entry["weight"] = w_norm
        normalized[cam] = entry
    return normalized


def compose_from_luts(
    frames: Mapping[str, np.ndarray],
    luts: Mapping[str, Mapping[str, np.ndarray]],
    cameras: Optional[Sequence[str]] = None,
    return_alpha: bool = False,
    gains_override: Optional[Mapping[str, np.ndarray]] = None,
) -> np.ndarray:
    """Composite surround-view image from raw camera frames and normalized LUTs."""
    cam_list = list(cameras) if cameras is not None else [c for c in luts if c in frames]
    if not cam_list:
        raise ValueError("No matching cameras between frames and luts")

    h, w = luts[cam_list[0]]["map_x"].shape
    acc = np.zeros((h, w, 3), dtype=np.float32)
    alpha_acc = np.zeros((h, w), dtype=np.float32)

    for cam in cam_list:
        lut = luts[cam]
        img = frames[cam]
        warped = cv2.remap(
            img,
            lut["map_x"],
            lut["map_y"],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        weight = lut["weight"]
        gain = gains_override.get(cam) if gains_override is not None else lut.get("gain")
        if gain is not None and weight.ndim == 2:
            # Per-channel BGR photometric gain (stitching-time or online override)
            warped = warped.astype(np.float32) * np.asarray(gain, dtype=np.float32).reshape(1, 1, 3)
        elif gains_override is not None and weight.ndim == 3:
            warped = warped.astype(np.float32) * np.asarray(gain, dtype=np.float32).reshape(1, 1, 3)
        if weight.ndim == 2:
            acc += warped.astype(np.float32) * weight[..., np.newaxis]
            alpha_acc += weight
        else:
            acc += warped.astype(np.float32) * weight
            alpha_acc += weight[..., 0]

    bgr = np.clip(np.rint(acc), 0.0, 255.0).astype(np.uint8)
    if not return_alpha:
        return bgr

    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[..., 3] = np.clip(np.rint(alpha_acc * 255.0), 0.0, 255.0).astype(np.uint8)
    return bgra


def compose_multiband_from_luts(
    frames: Mapping[str, np.ndarray],
    luts: Mapping[str, Mapping[str, np.ndarray]],
    cameras: Optional[Sequence[str]] = None,
    levels: int = 4,
    gains_override: Optional[Mapping[str, np.ndarray]] = None,
    return_alpha: bool = False,
) -> np.ndarray:
    """Real-time CPU multi-band Laplacian pyramid composition directly from LUTs."""
    cam_list = list(cameras) if cameras is not None else [c for c in luts if c in frames]
    if not cam_list:
        raise ValueError("No matching cameras between frames and luts")

    warped_frames: Dict[str, np.ndarray] = {}
    weights: Dict[str, np.ndarray] = {}
    valid_masks: Dict[str, np.ndarray] = {}

    for cam in cam_list:
        lut = luts[cam]
        warped = cv2.remap(
            frames[cam],
            lut["map_x"],
            lut["map_y"],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        gain = gains_override.get(cam) if gains_override is not None else lut.get("gain")
        if gain is not None:
            g = np.asarray(gain, dtype=np.float32).reshape(1, 1, 3)
            warped = np.clip(np.rint(warped.astype(np.float32) * g), 0.0, 255.0).astype(np.uint8)
        warped_frames[cam] = warped
        w = lut["weight"]
        weights[cam] = w[..., 0] if w.ndim == 3 else w
        valid_masks[cam] = (
            np.asarray(lut["valid_mask"], dtype=bool)
            if "valid_mask" in lut
            else (weights[cam] > 1e-6)
        )

    bgr = blend_multiband(
        warped_frames, weights, cameras=cam_list, levels=levels, valid_masks=valid_masks
    )
    if not return_alpha:
        return bgr

    total_w = np.clip(sum(weights[c] for c in cam_list), 0.0, 1.0)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[..., 3] = np.clip(np.rint(total_w * 255.0), 0.0, 255.0).astype(np.uint8)
    return bgra


def create_car_overlay(
    bev_width: int,
    bev_height: int,
    car_length: float,
    car_width: float,
    pixels_per_meter: float,
    label: str = "FRONT",
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a centered vehicle bounding-box overlay and boolean mask."""
    overlay = np.zeros((bev_height, bev_width, 3), dtype=np.uint8)
    car_top = int(round(bev_height / 2.0 - (car_length / 2.0) * pixels_per_meter))
    car_bot = int(round(bev_height / 2.0 + (car_length / 2.0) * pixels_per_meter))
    car_left = int(round(bev_width / 2.0 - (car_width / 2.0) * pixels_per_meter))
    car_right = int(round(bev_width / 2.0 + (car_width / 2.0) * pixels_per_meter))

    cv2.rectangle(overlay, (car_left, car_top), (car_right, car_bot), (30, 30, 30), -1)
    cv2.rectangle(overlay, (car_left, car_top), (car_right, car_bot), (255, 255, 255), 3)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.putText(
        overlay,
        label,
        (int(bev_width / 2 - tw / 2), car_top + th + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    mask = np.any(overlay > 0, axis=2)
    return overlay, mask


def draw_car_overlay(
    image: np.ndarray,
    car_length: float,
    car_width: float,
    pixels_per_meter: float,
    label: str = "FRONT",
) -> np.ndarray:
    """Return a copy of ``image`` with the vehicle bounding-box overlay drawn."""
    out = image.copy()
    h, w = out.shape[:2]
    overlay, mask = create_car_overlay(w, h, car_length, car_width, pixels_per_meter, label)
    if out.shape[2] == 4:
        out[mask, :3] = overlay[mask]
        out[mask, 3] = 255
    else:
        out[mask] = overlay[mask]
    return out
