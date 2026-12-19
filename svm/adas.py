"""Automotive ADAS overlays: Ackermann steering trajectories & 3D vehicle chassis proxy.

Computes exact kinematic bicycle-model wheel trajectories, swept vehicle clearance
envelopes, and metric distance markers (0.5 m / 1.0 m / 2.0 m / 3.0 m) in the
shared vehicle-center ground frame (+X Forward, +Y Left, +Z Up), plus a sleek
low-poly 3D sedan proxy mesh for OpenGL infotainment views.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def compute_ackermann_trajectories(
    steering_deg: float,
    reverse: bool = True,
    travel_dist_m: float = 3.5,
    car_length: float = 4.8,
    car_width: float = 1.9,
    wheelbase: float = 2.85,
    track_width: float = 1.62,
    rear_axle_x: float = -1.425,
    num_steps: int = 48,
    z_offset: float = 0.02,
) -> Dict[str, object]:
    """Compute dynamic Ackermann steering paths and distance rungs in vehicle world coords."""
    bumper_x = -0.5 * car_length if reverse else 0.5 * car_length
    s_sign = -1.0 if reverse else 1.0
    s_vals = np.linspace(0.0, s_sign * travel_dist_m, num_steps)

    # Outer bumper corner reference points for static & dynamic guides
    half_t = 0.5 * track_width
    half_w = 0.5 * car_width

    def _sweep_point(x0: float, y0: float, y_icr: Optional[float]) -> np.ndarray:
        if y_icr is None:
            xs = x0 + s_vals
            ys = np.full_like(xs, y0)
        else:
            dx = x0 - rear_axle_x
            dy = y0 - y_icr
            rad = math.hypot(dx, dy)
            phi0 = math.atan2(dy, dx)
            phis = phi0 + s_vals / y_icr
            xs = rear_axle_x + rad * np.cos(phis)
            ys = y_icr + rad * np.sin(phis)
        zs = np.full_like(xs, z_offset)
        return np.stack((xs, ys, zs), axis=-1).astype(np.float32)

    if abs(steering_deg) < 0.05:
        y_icr: Optional[float] = None
    else:
        steer_rad = math.radians(steering_deg)
        y_icr = wheelbase / math.tan(steer_rad)

    left_wheel = _sweep_point(bumper_x, half_t, y_icr)
    right_wheel = _sweep_point(bumper_x, -half_t, y_icr)
    left_body = _sweep_point(bumper_x, half_w, y_icr)
    right_body = _sweep_point(bumper_x, -half_w, y_icr)

    # Static straight clearance box (matches dual-mode production parking UI)
    static_left = _sweep_point(bumper_x, half_w, None)
    static_right = _sweep_point(bumper_x, -half_w, None)

    # Metric distance rungs (0.5 m red, 1.0 m amber, 2.0 m / 3.0 m green)
    rung_specs = (
        (0.5, (1.0, 0.22, 0.22)),
        (1.0, (1.0, 0.72, 0.12)),
        (2.0, (0.20, 0.90, 0.38)),
        (3.0, (0.20, 0.90, 0.38)),
    )
    rungs: List[Dict[str, object]] = []
    for dist_m, col_rgb in rung_specs:
        if dist_m > travel_dist_m:
            continue
        frac = dist_m / travel_dist_m
        idx = int(round(frac * (num_steps - 1)))
        rungs.append(
            {
                "distance_m": dist_m,
                "color_rgb": col_rgb,
                "left": left_body[idx],
                "right": right_body[idx],
            }
        )

    return {
        "steering_deg": float(steering_deg),
        "reverse": bool(reverse),
        "y_icr_m": y_icr,
        "left_wheel": left_wheel,
        "right_wheel": right_wheel,
        "left_body": left_body,
        "right_body": right_body,
        "static_left": static_left,
        "static_right": static_right,
        "rungs": rungs,
    }


def build_adas_gl_lines(trajectories: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:
    """Pack Ackermann trajectories into interleaved (x, y, z, r, g, b) GL_LINES vertices."""
    verts: List[float] = []

    def _add_polyline(pts: np.ndarray, rgb: Tuple[float, float, float]) -> None:
        for k in range(len(pts) - 1):
            p0, p1 = pts[k], pts[k + 1]
            verts.extend([float(p0[0]), float(p0[1]), float(p0[2]), *rgb])
            verts.extend([float(p1[0]), float(p1[1]), float(p1[2]), *rgb])

    # Static straight guidelines (subtle cyan-gray)
    _add_polyline(trajectories["static_left"], (0.35, 0.55, 0.65))
    _add_polyline(trajectories["static_right"], (0.35, 0.55, 0.65))

    # Dynamic wheel tracks (amber-yellow) and outer body sweep (bright cyan/green)
    _add_polyline(trajectories["left_wheel"], (0.98, 0.78, 0.18))
    _add_polyline(trajectories["right_wheel"], (0.98, 0.78, 0.18))
    _add_polyline(trajectories["left_body"], (0.18, 0.92, 0.48))
    _add_polyline(trajectories["right_body"], (0.18, 0.92, 0.48))

    # Distance rungs
    for rung in trajectories["rungs"]:
        p0 = rung["left"]
        p1 = rung["right"]
        col = rung["color_rgb"]
        verts.extend([float(p0[0]), float(p0[1]), float(p0[2]), *col])
        verts.extend([float(p1[0]), float(p1[1]), float(p1[2]), *col])

    arr = np.asarray(verts, dtype=np.float32)
    return arr, np.arange(len(arr) // 6, dtype=np.uint32)


def build_adas_gl_ribbons(
    trajectories: Dict[str, object],
    width_m: float = 0.055,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack Ackermann trajectories into thick 3D ground ribbon triangles.

    Returns interleaved (x, y, z, r, g, b, nx, ny, nz) float32 vertices (stride 9)
    and uint32 triangle indices so both the vehicle chassis and guidelines share
    one shader layout without relying on deprecated ``glLineWidth``.
    """
    verts: List[float] = []
    indices: List[int] = []

    def _add_segment(p0: np.ndarray, p1: np.ndarray, rgb: Tuple[float, float, float], w: float) -> None:
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            return
        nx_p = -dy / seg_len * (0.5 * w)
        ny_p = dx / seg_len * (0.5 * w)
        base = len(verts) // 9
        corners = (
            (float(p0[0]) - nx_p, float(p0[1]) - ny_p, float(p0[2])),
            (float(p0[0]) + nx_p, float(p0[1]) + ny_p, float(p0[2])),
            (float(p1[0]) + nx_p, float(p1[1]) + ny_p, float(p1[2])),
            (float(p1[0]) - nx_p, float(p1[1]) - ny_p, float(p1[2])),
        )
        for cx, cy, cz in corners:
            verts.extend([cx, cy, cz, *rgb, 0.0, 0.0, 1.0])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def _add_poly(pts: np.ndarray, rgb: Tuple[float, float, float], w: float) -> None:
        for k in range(len(pts) - 1):
            _add_segment(pts[k], pts[k + 1], rgb, w)

    _add_poly(trajectories["static_left"], (0.35, 0.55, 0.65), width_m * 0.7)
    _add_poly(trajectories["static_right"], (0.35, 0.55, 0.65), width_m * 0.7)
    _add_poly(trajectories["left_wheel"], (0.98, 0.78, 0.18), width_m * 0.85)
    _add_poly(trajectories["right_wheel"], (0.98, 0.78, 0.18), width_m * 0.85)
    _add_poly(trajectories["left_body"], (0.18, 0.92, 0.48), width_m)
    _add_poly(trajectories["right_body"], (0.18, 0.92, 0.48), width_m)

    for rung in trajectories["rungs"]:
        _add_segment(rung["left"], rung["right"], rung["color_rgb"], width_m * 0.9)

    return np.asarray(verts, dtype=np.float32), np.asarray(indices, dtype=np.uint32)


def draw_adas_overlay(
    image: np.ndarray,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    steering_deg: float,
    reverse: bool = True,
    car_length: float = 4.8,
    car_width: float = 1.9,
    wheelbase: float = 2.85,
    track_width: float = 1.62,
    rear_axle_x: float = -1.425,
    travel_dist_m: float = 3.5,
) -> np.ndarray:
    """Draw anti-aliased Ackermann predictive trajectories onto a 2D BEV/bowl image."""
    traj = compute_ackermann_trajectories(
        steering_deg=steering_deg,
        reverse=reverse,
        travel_dist_m=travel_dist_m,
        car_length=car_length,
        car_width=car_width,
        wheelbase=wheelbase,
        track_width=track_width,
        rear_axle_x=rear_axle_x,
    )
    out = image.copy()
    is_bgra = out.ndim == 3 and out.shape[2] == 4
    canvas = out[:, :, :3].copy() if is_bgra else out

    h, w = canvas.shape[:2]

    def _world_to_px(pts_xyz: np.ndarray) -> np.ndarray:
        col = ((y_range[1] - pts_xyz[:, 1]) / (y_range[1] - y_range[0])) * w - 0.5
        row = ((x_range[1] - pts_xyz[:, 0]) / (x_range[1] - x_range[0])) * h - 0.5
        return np.stack((col, row), axis=-1).round().astype(np.int32)

    def _draw_poly(pts_xyz: np.ndarray, bgr: Tuple[int, int, int], thickness: int) -> None:
        pts_px = _world_to_px(pts_xyz).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts_px], isClosed=False, color=bgr, thickness=thickness, lineType=cv2.LINE_AA)

    _draw_poly(traj["static_left"], (140, 120, 80), 2)
    _draw_poly(traj["static_right"], (140, 120, 80), 2)
    _draw_poly(traj["left_wheel"], (45, 200, 250), 2)
    _draw_poly(traj["right_wheel"], (45, 200, 250), 2)
    _draw_poly(traj["left_body"], (110, 235, 80), 3)
    _draw_poly(traj["right_body"], (110, 235, 80), 3)

    for rung in traj["rungs"]:
        p0 = _world_to_px(rung["left"][None, :])[0]
        p1 = _world_to_px(rung["right"][None, :])[0]
        r, g, b = rung["color_rgb"]
        bgr = (int(b * 255), int(g * 255), int(r * 255))
        cv2.line(canvas, tuple(p0), tuple(p1), bgr, 2, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{rung['distance_m']:.1f}m",
            (int((p0[0] + p1[0]) * 0.5) - 18, int((p0[1] + p1[1]) * 0.5) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            bgr,
            1,
            cv2.LINE_AA,
        )

    if is_bgra:
        # Ensure drawn trajectory lines remain opaque if image has alpha
        diff_mask = np.any(canvas != out[:, :, :3], axis=2)
        out[:, :, :3] = canvas
        out[diff_mask, 3] = 255
        return out
    return canvas


def build_vehicle_proxy_mesh(
    car_length: float = 4.8,
    car_width: float = 1.9,
    car_height: float = 1.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a low-poly 3D sedan proxy mesh for OpenGL infotainment rendering.

    Returns:
        vertices: flat float32 array of (x, y, z, r, g, b, nx, ny, nz) per vertex (stride 9)
        indices:  flat uint32 triangle indices
    """
    hl = 0.5 * car_length
    hw = 0.5 * car_width

    verts: List[float] = []
    indices: List[int] = []

    def _add_box(
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float,
        z1: float,
        rgb: Tuple[float, float, float],
    ) -> None:
        nonlocal verts, indices
        faces_spec = (
            ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), (1.0, 0.0, 0.0)),   # +X front
            ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (-1.0, 0.0, 0.0)),  # -X rear
            ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1), (0.0, 1.0, 0.0)),   # +Y left
            ((x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (0.0, -1.0, 0.0)),  # -Y right
            ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0)),   # +Z roof
            ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (0.0, 0.0, -1.0)),  # -Z bottom
        )
        for p0, p1, p2, p3, nrm in faces_spec:
            base = len(verts) // 9
            for p in (p0, p1, p2, p3):
                verts.extend([p[0], p[1], p[2], *rgb, *nrm])
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    # Lower body chassis
    _add_box(-hl, hl, -hw, hw, 0.18, car_height * 0.56, (0.18, 0.21, 0.26))
    # Cabin / greenhouse
    _add_box(-hl * 0.52, hl * 0.34, -hw * 0.84, hw * 0.84, car_height * 0.56, car_height, (0.09, 0.11, 0.14))
    # Subtle front headlights & rear taillights
    _add_box(hl - 0.04, hl + 0.02, hw * 0.48, hw * 0.88, 0.42, 0.58, (0.95, 0.96, 1.00))
    _add_box(hl - 0.04, hl + 0.02, -hw * 0.88, -hw * 0.48, 0.42, 0.58, (0.95, 0.96, 1.00))
    _add_box(-hl - 0.02, -hl + 0.04, hw * 0.48, hw * 0.88, 0.44, 0.60, (0.92, 0.16, 0.16))
    _add_box(-hl - 0.02, -hl + 0.04, -hw * 0.88, -hw * 0.48, 0.44, 0.60, (0.92, 0.16, 0.16))
    # Four wheels (subtle dark tire blocks)
    ax_f, ax_r = 0.29 * car_length, -0.29 * car_length
    for wx in (ax_f, ax_r):
        for sy in (-1.0, 1.0):
            wy0 = sy * (hw - 0.24)
            wy1 = sy * (hw + 0.02)
            _add_box(wx - 0.34, wx + 0.34, min(wy0, wy1), max(wy0, wy1), 0.02, 0.64, (0.05, 0.05, 0.06))

    return np.asarray(verts, dtype=np.float32), np.asarray(indices, dtype=np.uint32)
