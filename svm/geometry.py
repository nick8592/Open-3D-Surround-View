"""Vehicle coordinate geometry, 3D bowl surface, and calibration pad definitions.

All functions use a right-handed ground-plane vehicle frame with ISO 8855 axis
directions: +X Forward, +Y Left, +Z Up, origin (0, 0, 0) at vehicle center on
the ground plane (Z = 0).

Note: Formal ISO 8855 defines the vehicle origin at the rear-axle midpoint (or
a manufacturer datum). Here we intentionally place the origin at the geometric
center of the vehicle footprint for symmetry across the 4 surround cameras.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def make_bev_grid(
    bev_width: int,
    bev_height: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate pixel-center world (X, Y) grids of shape (bev_height, bev_width).

    Row 0 corresponds to +X_max (front/top of BEV image), and column 0
    corresponds to +Y_max (left of BEV image).
    """
    x_step = (x_range[1] - x_range[0]) / float(bev_height)
    y_step = (y_range[1] - y_range[0]) / float(bev_width)
    xs = x_range[1] - (np.arange(bev_height, dtype=np.float64) + 0.5) * x_step
    ys = y_range[1] - (np.arange(bev_width, dtype=np.float64) + 0.5) * y_step
    Y, X = np.meshgrid(ys, xs)
    return X, Y


def world_xy_to_gl_uv(
    x: np.ndarray | float,
    y: np.ndarray | float,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Map vehicle world (X, Y) coordinates to OpenGL/OBJ texture (u, v) coordinates.

    Matches the pixel-center convention of ``make_bev_grid`` when uploaded with
    OpenGL bottom-left origin (i.e. NumPy image flipped vertically via flipud):
    - u = 0 at Y = y_range[1] (left edge), u = 1 at Y = y_range[0] (right edge)
    - v = 0 at X = x_range[0] (bottom/rear), v = 1 at X = x_range[1] (top/front)
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    u = (y_range[1] - y_arr) / (y_range[1] - y_range[0])
    v = (x_arr - x_range[0]) / (x_range[1] - x_range[0])
    return u, v


def bowl_z(
    x: np.ndarray | float,
    y: np.ndarray | float,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
) -> np.ndarray:
    """Evaluate the shared C^1 rounded-rectangle 3D bowl height Z(x, y).

    Inside the Minkowski-sum rounded rectangle
        dx = max(|x| - flat_rect_x, 0)
        dy = max(|y| - flat_rect_y, 0)
        r  = sqrt(dx^2 + dy^2) <= flat_margin
    the surface stays strictly flat at Z = 0 to prevent parallax ghosting on
    the ground plane around the car. Outside, it curves parabolically upward:
        Z = steepness * (r - flat_margin)^2
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    dx = np.maximum(np.abs(x_arr) - flat_rect_x, 0.0)
    dy = np.maximum(np.abs(y_arr) - flat_rect_y, 0.0)
    r = np.sqrt(dx * dx + dy * dy)
    excess = np.maximum(r - flat_margin, 0.0)
    return steepness * excess * excess


def bowl_gradient(
    x: np.ndarray | float,
    y: np.ndarray | float,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact analytical partial derivatives (dz/dx, dz/dy) of ``bowl_z``."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    dx = np.maximum(np.abs(x_arr) - flat_rect_x, 0.0)
    dy = np.maximum(np.abs(y_arr) - flat_rect_y, 0.0)
    r = np.sqrt(dx * dx + dy * dy)

    dz_dr = np.where(r > flat_margin, 2.0 * steepness * (r - flat_margin), 0.0)
    safe_r = np.where(r > 1e-12, r, 1.0)
    dz_dx = np.where(r > 1e-12, dz_dr * (dx / safe_r) * np.sign(x_arr), 0.0)
    dz_dy = np.where(r > 1e-12, dz_dr * (dy / safe_r) * np.sign(y_arr), 0.0)
    return dz_dx, dz_dy


def bowl_normals(
    x: np.ndarray | float,
    y: np.ndarray | float,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
) -> np.ndarray:
    """Return upward-pointing unit surface normals of shape (..., 3) for ``bowl_z``."""
    dz_dx, dz_dy = bowl_gradient(x, y, flat_rect_x, flat_rect_y, flat_margin, steepness)
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack((nx / norm, ny / norm, nz / norm), axis=-1)


def bowl_surface_arc_length(
    x: np.ndarray | float,
    y: np.ndarray | float,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
    num_quad: int = 32,
) -> np.ndarray:
    """Compute radial 3D surface arc length s(x, y) from the vehicle origin along ray (x, y).

    Integrates ds = sqrt(1 + (dz/dr)^2) dr along the ray (t*x, t*y) for t in [0, 1]
    using Gauss-Legendre quadrature:
        s(x, y) = int_0^1 sqrt(r_xy^2 + (x * dz/dx + y * dz/dy)^2) dt
    On the flat floor (Z = 0), s(x, y) equals Euclidean radius sqrt(x^2 + y^2).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    shape = np.broadcast_shapes(x_arr.shape, y_arr.shape)
    x_b = np.broadcast_to(x_arr, shape)
    y_b = np.broadcast_to(y_arr, shape)

    nodes, weights = np.polynomial.legendre.leggauss(num_quad)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights

    r_xy2 = x_b * x_b + y_b * y_b
    acc = np.zeros(shape, dtype=np.float64)
    for t, w in zip(ts, ws):
        xt = t * x_b
        yt = t * y_b
        gx, gy = bowl_gradient(xt, yt, flat_rect_x, flat_rect_y, flat_margin, steepness)
        dz_dt = x_b * gx + y_b * gy
        acc += w * np.sqrt(r_xy2 + dz_dt * dz_dt)
    return acc


def _max_rim_arc_length(
    max_radius: float,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
    num_angles: int = 360,
) -> float:
    thetas = np.linspace(0.0, 2.0 * np.pi, num_angles, endpoint=False)
    s_rim = bowl_surface_arc_length(
        max_radius * np.cos(thetas),
        max_radius * np.sin(thetas),
        flat_rect_x,
        flat_rect_y,
        flat_margin,
        steepness,
    )
    return float(np.max(s_rim))


def arc_length_world_to_tex_xy(
    x: np.ndarray | float,
    y: np.ndarray | float,
    max_radius: float,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map world (x, y) on the bowl to arc-length-parameterized texture-plane (x_t, y_t)."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    r = np.hypot(x_arr, y_arr)
    s = bowl_surface_arc_length(
        x_arr, y_arr, flat_rect_x, flat_rect_y, flat_margin, steepness
    )
    s_max = max(
        _max_rim_arc_length(max_radius, flat_rect_x, flat_rect_y, flat_margin, steepness),
        1e-9,
    )
    r_tex = (s / s_max) * max_radius
    safe_r = np.where(r > 1e-12, r, 1.0)
    scale = np.where(r > 1e-12, r_tex / safe_r, 0.0)
    return x_arr * scale, y_arr * scale


def arc_length_tex_grid_to_world_3d(
    x_tex: np.ndarray,
    y_tex: np.ndarray,
    max_radius: float,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
    num_angles: int = 360,
    num_radii: int = 256,
) -> np.ndarray:
    """Invert arc-length texture-plane (x_tex, y_tex) back to 3D world points (H, W, 3).

    Builds a polar forward lookup table s(theta, r) up to 1.15 * max_radius and
    inverts it cleanly via vectorized searchsorted + bilinear angle interpolation.
    """
    r_limit = max_radius * 1.15
    thetas = np.linspace(0.0, 2.0 * np.pi, num_angles, endpoint=False)
    radii = np.linspace(0.0, r_limit, num_radii)

    RR, TT = np.meshgrid(radii, thetas)  # (A, R)
    s_table = bowl_surface_arc_length(
        RR * np.cos(TT), RR * np.sin(TT), flat_rect_x, flat_rect_y, flat_margin, steepness
    )
    s_max = max(
        _max_rim_arc_length(max_radius, flat_rect_x, flat_rect_y, flat_margin, steepness),
        1e-9,
    )
    r_tex_table = (s_table / s_max) * max_radius

    # Wrap theta=2pi to theta=0 for periodic interpolation
    r_tex_wrap = np.vstack([r_tex_table, r_tex_table[:1, :]])

    r_t = np.hypot(x_tex, y_tex)
    theta_q = np.mod(np.arctan2(y_tex, x_tex), 2.0 * np.pi)
    ang_pos = theta_q / (2.0 * np.pi) * num_angles
    a0 = np.floor(ang_pos).astype(np.int32)
    wa = ang_pos - a0
    a1 = a0 + 1

    # Invert monotonically along radial rows for neighboring angle bins
    def _invert_row(a_idx: np.ndarray) -> np.ndarray:
        out = np.empty_like(r_t, dtype=np.float64)
        flat_a = a_idx.ravel()
        flat_rt = r_t.ravel()
        flat_out = out.ravel()
        for idx_val in np.unique(flat_a):
            sel = flat_a == idx_val
            col = r_tex_wrap[idx_val]
            flat_out[sel] = np.interp(flat_rt[sel], col, radii)
        return out

    r_w0 = _invert_row(a0)
    r_w1 = _invert_row(a1)
    r_w = (1.0 - wa) * r_w0 + wa * r_w1

    x_w = r_w * np.cos(theta_q)
    y_w = r_w * np.sin(theta_q)
    z_w = bowl_z(x_w, y_w, flat_rect_x, flat_rect_y, flat_margin, steepness)
    return np.stack((x_w, y_w, z_w), axis=-1)


def build_bowl_mesh(
    max_radius: float,
    num_rings: int,
    num_slices: int,
    flat_rect_x: float,
    flat_rect_y: float,
    flat_margin: float,
    steepness: float,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    uv_mode: str = "planar_xy",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a polar-clipped 3D bowl mesh whose Z(x, y) exactly matches ``stitching_bowl``.

    Args:
        uv_mode: ``"planar_xy"`` (top-down XY UVs) or ``"arc_length"`` (equal
            radial surface arc-length spacing to preserve steep-wall texel density).

    Returns:
        vertices: (V, 3) float64 XYZ in vehicle frame
        uvs:      (V, 2) float64 OpenGL UVs aligned with ``make_bev_grid``
        normals:  (V, 3) float64 analytical upward unit normals
        faces:    (F, 3) int32 triangle indices with CCW (+Z) outward winding
    """
    xs = [0.0]
    ys = [0.0]

    for r_idx in range(1, num_rings + 1):
        radius = (r_idx / float(num_rings)) * max_radius
        for s_idx in range(num_slices):
            theta = (s_idx / float(num_slices)) * 2.0 * np.pi
            xs.append(radius * np.cos(theta))
            ys.append(radius * np.sin(theta))

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    z_arr = bowl_z(x_arr, y_arr, flat_rect_x, flat_rect_y, flat_margin, steepness)

    vertices = np.stack((x_arr, y_arr, z_arr), axis=-1)
    if uv_mode == "planar_xy":
        u_arr, v_arr = world_xy_to_gl_uv(x_arr, y_arr, x_range, y_range)
    elif uv_mode == "arc_length":
        xt, yt = arc_length_world_to_tex_xy(
            x_arr, y_arr, max_radius, flat_rect_x, flat_rect_y, flat_margin, steepness
        )
        u_arr, v_arr = world_xy_to_gl_uv(xt, yt, x_range, y_range)
    else:
        raise ValueError(f"Unknown uv_mode: {uv_mode!r}")
    uvs = np.stack((u_arr, v_arr), axis=-1)
    normals = bowl_normals(x_arr, y_arr, flat_rect_x, flat_rect_y, flat_margin, steepness)

    faces = []
    # Center fan: (origin, ring1[s], ring1[s+1]) has +Z normal via right-hand rule
    for s_idx in range(num_slices):
        v0 = 0
        v1 = 1 + s_idx
        v2 = 1 + ((s_idx + 1) % num_slices)
        faces.append((v0, v1, v2))

    # Concentric ring quads split into CCW (+Z) triangles
    for r_idx in range(1, num_rings):
        ring_start = 1 + (r_idx - 1) * num_slices
        next_ring_start = 1 + r_idx * num_slices
        for s_idx in range(num_slices):
            next_s = (s_idx + 1) % num_slices
            bl = ring_start + s_idx
            br = ring_start + next_s
            tl = next_ring_start + s_idx
            tr = next_ring_start + next_s
            # (tl - bl) x (br - bl) = r_hat x theta_hat = +Z
            faces.append((bl, tl, br))
            # (tl - br) x (tr - br) = (r_hat - theta_hat) x r_hat = +Z
            faces.append((br, tl, tr))

    return vertices, uvs, normals, np.asarray(faces, dtype=np.int32)


def get_pad_3d_points(
    center_x: float,
    center_y: float,
    cam_name: str,
    pattern_w: int,
    pattern_h: int,
    square_size: float,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Compute world 3D inner-corner coordinates (Z = 0) for a ground calibration pad.

    Parametric for any (pattern_w, pattern_h) and square_size.
    Corners are ordered row-major from the top-left of the corresponding camera's
    canonical image view.
    """
    half_w = (pattern_w - 1) / 2.0
    half_h = (pattern_h - 1) / 2.0

    # Grid indices: i runs top->bottom (0..pattern_h-1), j runs left->right (0..pattern_w-1)
    ii, jj = np.meshgrid(
        np.arange(pattern_h, dtype=np.float64),
        np.arange(pattern_w, dtype=np.float64),
        indexing="ij",
    )
    objp = np.zeros((pattern_h * pattern_w, 3), dtype=np.float32)

    if cam_name == "Cam_Front":
        # Image top -> +X, image left -> +Y
        x = (center_x + half_h * square_size) - ii * square_size
        y = (center_y + half_w * square_size) - jj * square_size
    elif cam_name == "Cam_Back":
        # Image top -> -X, image left -> -Y
        x = (center_x - half_h * square_size) + ii * square_size
        y = (center_y - half_w * square_size) + jj * square_size
    elif cam_name == "Cam_Right":
        # Image top -> -Y, image left -> +X
        x = (center_x + half_w * square_size) - jj * square_size
        y = (center_y - half_h * square_size) + ii * square_size
    elif cam_name == "Cam_Left":
        # Image top -> +Y, image left -> -X
        x = (center_x - half_w * square_size) + jj * square_size
        y = (center_y + half_h * square_size) - ii * square_size
    else:
        raise ValueError(f"Unsupported camera name: {cam_name}")

    objp[:, 0] = x.ravel()
    objp[:, 1] = y.ravel()
    return objp, (pattern_w, pattern_h)


def ray_surface_intersection(
    origin: np.ndarray,
    direction: np.ndarray,
    surface_z,
    t_max: float = 100.0,
    num_samples: int = 20000,
    max_radius: float | None = None,
) -> np.ndarray | None:
    """First intersection of the ray ``origin + t * direction`` (t > 0) with ``z = surface_z(x, y)``.

    Dense sampling brackets the first sign change of ``ray_z - surface_z``, then
    bisection refines it. Returns the 3D hit point, or ``None`` if the ray never
    reaches the surface within ``t_max`` (or beyond ``max_radius`` from the origin
    of the vehicle frame, i.e. outside the rendered mesh).
    """
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    d = d / np.linalg.norm(d)

    def f(t):
        p = o[None, :] + np.asarray(t, dtype=np.float64).reshape(-1, 1) * d[None, :]
        return p[:, 2] - surface_z(p[:, 0], p[:, 1]), p

    ts = np.linspace(1e-6, t_max, num_samples)
    vals, pts = f(ts)
    if vals[0] < 0.0:
        return None  # origin already below the surface
    crossing = np.nonzero(vals <= 0.0)[0]
    if crossing.size == 0:
        return None
    k = int(crossing[0])
    lo, hi = ts[k - 1], ts[k]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid)[0][0] > 0.0:
            lo = mid
        else:
            hi = mid
    hit = o + hi * d
    if max_radius is not None and float(np.hypot(hit[0], hit[1])) > max_radius:
        return None
    return hit
