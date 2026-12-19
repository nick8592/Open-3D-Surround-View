"""Unit tests for vehicle geometry, 3D bowl surface, winding, and pad definitions."""

import numpy as np
import pytest

from svm.geometry import (
    bowl_gradient,
    bowl_normals,
    bowl_z,
    build_bowl_mesh,
    get_pad_3d_points,
    make_bev_grid,
    world_xy_to_gl_uv,
)


def test_bowl_z_flat_and_curved_zones():
    kwargs = dict(flat_rect_x=2.5, flat_rect_y=2.5, flat_margin=1.5, steepness=0.5)
    # Inside inner rectangle and within margin
    assert bowl_z(0.0, 0.0, **kwargs) == pytest.approx(0.0)
    assert bowl_z(4.0, 0.0, **kwargs) == pytest.approx(0.0)
    assert bowl_z(0.0, -4.0, **kwargs) == pytest.approx(0.0)
    # Corner (2.5 + 1.5/sqrt(2), 2.5 + 1.5/sqrt(2)) lies right on the rounded boundary
    d = 1.5 / np.sqrt(2.0)
    assert bowl_z(2.5 + d, 2.5 + d, **kwargs) == pytest.approx(0.0, abs=1e-12)
    # Outside margin along +X: r = 4.8 - 2.5 = 2.3 -> excess = 0.8 -> z = 0.5 * 0.64 = 0.32
    assert bowl_z(4.8, 0.0, **kwargs) == pytest.approx(0.32)
    assert bowl_z(-4.8, 0.0, **kwargs) == pytest.approx(0.32)
    assert bowl_z(0.0, 4.8, **kwargs) == pytest.approx(0.32)
    assert bowl_z(0.0, -4.8, **kwargs) == pytest.approx(0.32)


def test_bowl_gradient_and_normals_match_finite_difference():
    kwargs = dict(flat_rect_x=2.0, flat_rect_y=1.5, flat_margin=1.0, steepness=0.6)
    test_pts = [
        (0.0, 0.0),
        (3.5, 0.0),
        (-3.5, 2.8),
        (2.8, -2.5),
        (0.5, 2.9),
    ]
    eps = 1e-6
    for x, y in test_pts:
        gx, gy = bowl_gradient(x, y, **kwargs)
        num_gx = (bowl_z(x + eps, y, **kwargs) - bowl_z(x - eps, y, **kwargs)) / (2.0 * eps)
        num_gy = (bowl_z(x, y + eps, **kwargs) - bowl_z(x, y - eps, **kwargs)) / (2.0 * eps)
        assert gx == pytest.approx(num_gx, abs=1e-5)
        assert gy == pytest.approx(num_gy, abs=1e-5)

        n = bowl_normals(x, y, **kwargs)
        assert np.linalg.norm(n) == pytest.approx(1.0, abs=1e-12)
        assert n[2] > 0.0


def test_bowl_mesh_matches_bowl_z_and_has_outward_ccw_winding():
    kwargs = dict(flat_rect_x=2.5, flat_rect_y=2.5, flat_margin=1.5, steepness=0.5)
    verts, uvs, normals, faces = build_bowl_mesh(
        max_radius=4.8,
        num_rings=20,
        num_slices=48,
        x_range=(-5.0, 5.0),
        y_range=(-5.0, 5.0),
        **kwargs,
    )
    # Exact Z consistency with stitching surface
    expected_z = bowl_z(verts[:, 0], verts[:, 1], **kwargs)
    np.testing.assert_allclose(verts[:, 2], expected_z, atol=1e-12)

    # Analytical normals match
    expected_n = bowl_normals(verts[:, 0], verts[:, 1], **kwargs)
    np.testing.assert_allclose(normals, expected_n, atol=1e-12)

    # Every triangle must have CCW winding pointing along the outward/upward normal
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    avg_n = normals[faces[:, 0]] + normals[faces[:, 1]] + normals[faces[:, 2]]
    dots = np.sum(face_n * avg_n, axis=1)
    assert np.all(dots > 0.0), f"Found inverted faces: min dot={dots.min()}"

    # UVs strictly inside [0, 1]
    assert np.all((uvs >= 0.0) & (uvs <= 1.0))


def test_bev_grid_symmetry_and_uv_roundtrip():
    X, Y = make_bev_grid(100, 120, (-5.0, 5.0), (-4.0, 4.0))
    assert X.shape == (120, 100)
    assert Y.shape == (120, 100)
    # Strict symmetry about origin
    np.testing.assert_allclose(X, -X[::-1, :], atol=1e-12)
    np.testing.assert_allclose(Y, -Y[:, ::-1], atol=1e-12)

    # Round-trip pixel centers through world_xy_to_gl_uv
    u, v = world_xy_to_gl_uv(X, Y, (-5.0, 5.0), (-4.0, 4.0))
    assert u[0, 0] == pytest.approx(0.5 / 100.0)
    assert v[0, 0] == pytest.approx(1.0 - 0.5 / 120.0)
    assert u[-1, -1] == pytest.approx(1.0 - 0.5 / 100.0)
    assert v[-1, -1] == pytest.approx(0.5 / 120.0)


@pytest.mark.parametrize("pattern_w,pattern_h", [(7, 5), (9, 6), (6, 4), (5, 5)])
@pytest.mark.parametrize("cam", ["Cam_Front", "Cam_Back", "Cam_Left", "Cam_Right"])
def test_get_pad_3d_points_parametric_centering(pattern_w, pattern_h, cam):
    cx, cy, sq = 3.25, -1.5, 0.3
    pts, size = get_pad_3d_points(cx, cy, cam, pattern_w, pattern_h, sq)
    assert size == (pattern_w, pattern_h)
    assert pts.shape == (pattern_w * pattern_h, 3)
    # Centroid must equal the pad center on Z=0 regardless of pattern size
    np.testing.assert_allclose(pts.mean(axis=0), [cx, cy, 0.0], atol=1e-5)
    # Adjacent points must be spaced by exactly square_size
    grid = pts.reshape(pattern_h, pattern_w, 3)
    row_step = np.linalg.norm(grid[:, 1:] - grid[:, :-1], axis=-1)
    col_step = np.linalg.norm(grid[1:, :] - grid[:-1, :], axis=-1)
    np.testing.assert_allclose(row_step, sq, atol=1e-5)
    np.testing.assert_allclose(col_step, sq, atol=1e-5)
