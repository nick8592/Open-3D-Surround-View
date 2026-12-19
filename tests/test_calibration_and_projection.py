"""Unit tests for fisheye calibration, pose disambiguation, projection, and LUTs."""

import os

import cv2
import numpy as np
import pytest

from svm.calibration import compute_reprojection_error, solve_camera_pose
from svm.geometry import bowl_z, get_pad_3d_points
from svm.io import load_extrinsics_all, load_sample_yaml, save_extrinsics_all
from svm.projection import (
    build_camera_lut,
    compose_from_luts,
    compute_camera_weight,
    normalize_lut_weights,
    project_world_to_camera,
)

SAMPLE_YAML = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../data/sample/calibration.yaml")
)


def _ray_intersect_plane_z0(pixel_uv, K, D, rvec, tvec):
    """Unproject a 2D fisheye pixel back onto the Z=0 ground plane."""
    pt = np.array([[pixel_uv]], dtype=np.float64)
    norm_xy = cv2.fisheye.undistortPoints(pt, K, D).reshape(2)
    ray_cam = np.array([norm_xy[0], norm_xy[1], 1.0], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    ray_world = R.T @ ray_cam
    cam_origin = (-R.T @ tvec).ravel()
    s = -cam_origin[2] / ray_world[2]
    return cam_origin + s * ray_world


def test_fisheye_ground_plane_roundtrip():
    K, D, ext = load_sample_yaml(SAMPLE_YAML)
    rvec, tvec = ext["front"]
    pts_world = np.array(
        [[[3.0, -0.5, 0.0], [3.5, 0.0, 0.0], [4.2, 0.8, 0.0], [2.9, 1.0, 0.0]]],
        dtype=np.float64,
    )
    map_x, map_y, valid = project_world_to_camera(pts_world, K, D, rvec, tvec, 1920, 1536)
    assert np.all(valid)

    for j in range(pts_world.shape[1]):
        recovered = _ray_intersect_plane_z0((map_x[0, j], map_y[0, j]), K, D, rvec, tvec)
        np.testing.assert_allclose(recovered, pts_world[0, j], atol=1e-4)


def test_fisheye_bowl_point_projection_matches_ray():
    K, D, ext = load_sample_yaml(SAMPLE_YAML)
    rvec, tvec = ext["front"]
    x, y = 4.6, 0.4
    z = float(bowl_z(x, y, 2.5, 2.5, 1.5, 0.5))
    assert z > 0.0
    pts_world = np.array([[[x, y, z]]], dtype=np.float64)
    map_x, map_y, valid = project_world_to_camera(pts_world, K, D, rvec, tvec, 1920, 1536)
    assert bool(valid[0, 0])

    # Unprojected ray must pass through the exact 3D bowl point (x, y, z)
    norm_xy = cv2.fisheye.undistortPoints(
        np.array([[[map_x[0, 0], map_y[0, 0]]]], dtype=np.float64), K, D
    ).reshape(2)
    ray_cam = np.array([norm_xy[0], norm_xy[1], 1.0])
    R, _ = cv2.Rodrigues(rvec)
    ray_world = R.T @ ray_cam
    cam_origin = (-R.T @ tvec).ravel()
    diff = pts_world[0, 0] - cam_origin
    perp = np.linalg.norm(np.cross(diff, ray_world / np.linalg.norm(ray_world)))
    assert perp < 1e-4


@pytest.mark.parametrize("reverse_input", [False, True])
def test_solve_camera_pose_and_reprojection_with_reversed_corners(reverse_input):
    K, D, ext = load_sample_yaml(SAMPLE_YAML)
    rvec_gt, tvec_gt = ext["front"]
    obj_pts, _ = get_pad_3d_points(3.5, 0.0, "Cam_Front", 9, 6, 0.25)

    proj, _ = cv2.fisheye.projectPoints(
        obj_pts.reshape(-1, 1, 3).astype(np.float64), rvec_gt, tvec_gt, K, D
    )
    corners = proj.astype(np.float32)
    if reverse_input:
        corners = corners[::-1].copy()

    result = solve_camera_pose(obj_pts, corners, K, D)
    assert result is not None
    rvec, tvec, _, was_reversed = result
    assert was_reversed is reverse_input

    metrics = compute_reprojection_error(obj_pts, corners, rvec, tvec, K, D, allow_reverse=True)
    assert metrics["mean_px"] < 1e-2
    assert metrics["max_px"] < 5e-2


def test_elliptical_mask_keeps_horizontal_edge_pixels():
    img_w, img_h = 1920, 1536
    # Pixel near horizontal edge (x=1800, y=768): distance from center is 840 px (> 768 circular radius)
    map_x = np.array([[1800.0]], dtype=np.float32)
    map_y = np.array([[768.0]], dtype=np.float32)
    valid = np.array([[True]])

    w_circ = compute_camera_weight(map_x, map_y, img_w, img_h, valid, mask_mode="circular")
    w_ellip = compute_camera_weight(map_x, map_y, img_w, img_h, valid, mask_mode="elliptical")
    assert w_circ[0, 0] == pytest.approx(0.0)
    assert w_ellip[0, 0] > 0.2


@pytest.mark.parametrize("blend_mode", ["radial", "seam_feather"])
def test_normalized_lut_weights_sum_to_one_and_compose_matches(blend_mode):
    K, D, ext = load_sample_yaml(SAMPLE_YAML)
    xs = np.linspace(4.5, -4.5, 40)
    ys = np.linspace(4.5, -4.5, 40)
    Y, X = np.meshgrid(ys, xs)
    pts = np.stack((X, Y, np.zeros_like(X)), axis=-1)

    cam_map = {
        "front": "Cam_Front",
        "left": "Cam_Left",
        "back": "Cam_Back",
        "right": "Cam_Right",
    }
    raw_luts = {}
    frames = {}
    for s_name, f_name in cam_map.items():
        rvec, tvec = ext[s_name]
        raw_luts[f_name] = build_camera_lut(
            pts, K, D, rvec, tvec, 1920, 1536, cam_name=f_name, blend_mode=blend_mode
        )
        # Constant color per camera
        frames[f_name] = np.full((1536, 1920, 3), 200, dtype=np.uint8)

    norm_luts = normalize_lut_weights(raw_luts)
    total_w = sum(d["weight"] for d in norm_luts.values())
    any_positive = total_w > 0.0
    assert np.any(any_positive)
    np.testing.assert_allclose(total_w[any_positive], 1.0, atol=1e-5)

    composed = compose_from_luts(frames, norm_luts)
    # Uniform input of 200 must stay 200 everywhere weights sum to 1
    np.testing.assert_allclose(composed[any_positive], 200, atol=1)


def test_extrinsics_all_roundtrip_without_pickle(tmp_path):
    path = str(tmp_path / "extrinsics_all.npz")
    payload = {
        "Cam_Front": (np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 3.0])),
        "Cam_Back": (np.array([-0.1, 0.4, -0.2]), np.array([-1.0, 0.5, 2.5])),
    }
    save_extrinsics_all(path, payload)
    loaded = load_extrinsics_all(path)
    assert set(loaded.keys()) == {"Cam_Front", "Cam_Back"}
    for k, (r, t) in payload.items():
        np.testing.assert_allclose(loaded[k][0].ravel(), r)
        np.testing.assert_allclose(loaded[k][1].ravel(), t)
