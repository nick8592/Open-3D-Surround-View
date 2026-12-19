"""Tests for research-grade additions: metrics, equidistant reference, TRF refinement,
multi-band blending, and pure-Python synthetic fisheye simulator."""

import os

import cv2
import numpy as np
import pytest

from svm.calibration import (
    compute_reprojection_error,
    project_fisheye_equidistant_numpy,
    solve_camera_pose,
)
from svm.geometry import get_pad_3d_points
from svm.metrics import (
    compare_images,
    compute_overlap_metrics,
    compute_seam_discontinuity,
    compute_ssim,
    rotation_geodesic_error_deg,
    translation_error_m,
)
from svm.photometric import blend_multiband, hard_seam_weights
from svm.synthetic import (
    default_surround_rig,
    make_camera_pose,
    pixel_rays_cam,
    render_fisheye_scene,
)


def test_numpy_equidistant_matches_opencv_project_points():
    K, D, ext = default_surround_rig(img_w=1280, img_h=960)
    rvec, tvec = ext["Cam_Front"]
    obj_pts = np.array(
        [
            [3.2, 0.0, 0.0],
            [4.5, 1.2, 0.0],
            [4.5, -1.2, 0.0],
            [3.8, 0.7, 0.4],
            [5.0, -0.5, 0.2],
        ],
        dtype=np.float64,
    )
    proj_np = project_fisheye_equidistant_numpy(obj_pts, rvec, tvec, K, D)
    proj_cv, _ = cv2.fisheye.projectPoints(
        obj_pts.reshape(-1, 1, 3), rvec, tvec, K, D
    )
    np.testing.assert_allclose(proj_np, proj_cv.reshape(-1, 2), atol=1e-6)


def test_pixel_rays_invert_equidistant_projection():
    K, D, _ = default_surround_rig(img_w=640, img_h=480)
    rays, valid = pixel_rays_cam(640, 480, K, D)
    assert rays.shape == (480, 640, 3)

    # Sample valid interior pixels and project their 3D rays back onto the sensor
    sample_uv = np.array([[320, 240], [100, 120], [540, 360], [320, 60]], dtype=np.int32)
    pts_cam = np.array([rays[v, u] * 2.5 for u, v in sample_uv], dtype=np.float64)
    for (u, v), pt in zip(sample_uv, pts_cam):
        assert valid[v, u]
        proj = project_fisheye_equidistant_numpy(
            pt[None, :], np.zeros(3), np.zeros(3), K, D
        )[0]
        np.testing.assert_allclose(proj, [u, v], atol=1e-4)


def test_fisheye_trf_refinement_improves_noisy_reprojection():
    K, _, ext = default_surround_rig(img_w=1280, img_h=960)
    D_strong = np.array([[0.06], [-0.04], [0.012], [-0.002]], dtype=np.float64)
    r_gt, t_gt = ext["Cam_Left"]
    obj_pts, _ = get_pad_3d_points(0.0, 2.0, "Cam_Left", 7, 5, 0.25)

    proj = project_fisheye_equidistant_numpy(obj_pts, r_gt, t_gt, K, D_strong)
    rng = np.random.default_rng(7)
    noisy = proj + rng.normal(0.0, 1.5, size=proj.shape)

    res_sq = solve_camera_pose(obj_pts, noisy, K, D_strong, refine=False)
    res_rf = solve_camera_pose(obj_pts, noisy, K, D_strong, refine=True, refine_loss="linear")
    assert res_sq is not None and res_rf is not None

    err_sq = compute_reprojection_error(obj_pts, noisy, res_sq[0], res_sq[1], K, D_strong)["rmse_px"]
    err_rf = compute_reprojection_error(obj_pts, noisy, res_rf[0], res_rf[1], K, D_strong)["rmse_px"]
    assert err_rf <= err_sq + 1e-6


def test_pose_error_metrics_zero_and_known_angle():
    r1, t1 = make_camera_pose((2.0, 0.0, 1.0), yaw_deg=0.0, pitch_deg=25.0)
    r2, t2 = make_camera_pose((2.3, 0.4, 1.0), yaw_deg=10.0, pitch_deg=25.0)
    assert rotation_geodesic_error_deg(r1, r1) == pytest.approx(0.0, abs=1e-5)
    assert translation_error_m(r1, t1, r1, t1) == pytest.approx(0.0, abs=1e-9)
    assert rotation_geodesic_error_deg(r2, r1) == pytest.approx(10.0, abs=1e-3)
    assert translation_error_m(r2, t2, r1, t1) == pytest.approx(0.5, abs=1e-6)


def test_ssim_overlap_and_compare_images():
    rng = np.random.default_rng(0)
    img = rng.integers(20, 220, size=(80, 80, 3), dtype=np.uint8)
    assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-6)

    noisy = np.clip(img.astype(np.float32) + rng.normal(0, 15.0, img.shape), 0, 255).astype(np.uint8)
    mask = np.ones((80, 80), dtype=bool)
    ov = compute_overlap_metrics(img, noisy, mask)
    assert ov["ssim"] is not None and 0.6 < ov["ssim"] < 0.99
    assert ov["psnr_db"] is not None and 20.0 < ov["psnr_db"] < 30.0

    cmp_same = compare_images(img, img)
    assert cmp_same["mae_255"] == pytest.approx(0.0)
    assert cmp_same["psnr_db"] is None


def test_multiband_blend_preserves_constant_and_smooths_seam():
    h, w = 96, 96
    left_img = np.full((h, w, 3), 100, dtype=np.uint8)
    right_img = np.full((h, w, 3), 200, dtype=np.uint8)
    w_left = np.zeros((h, w), dtype=np.float32)
    w_right = np.zeros((h, w), dtype=np.float32)
    w_left[:, :64] = 1.0
    w_right[:, 32:] = 1.0
    # Ramp inside overlap so argmax places seam at column 48
    w_left[:, 32:64] = np.linspace(1.0, 0.0, 32)
    w_right[:, 32:64] = np.linspace(0.0, 1.0, 32)

    hard_w = hard_seam_weights({"L": w_left, "R": w_right})
    hard_img = (
        left_img.astype(np.float32) * hard_w["L"][..., None]
        + right_img.astype(np.float32) * hard_w["R"][..., None]
    ).astype(np.uint8)
    mb_img = blend_multiband({"L": left_img, "R": right_img}, {"L": w_left, "R": w_right}, levels=4)

    sd_hard = compute_seam_discontinuity(hard_img, hard_w, band_px=2)
    sd_mb = compute_seam_discontinuity(mb_img, hard_w, band_px=2)
    assert sd_mb["seam_grad_mean"] < sd_hard["seam_grad_mean"] * 0.4

    # Identical constant input must remain constant under multiband blend
    const_img = np.full((h, w, 3), 140, dtype=np.uint8)
    out = blend_multiband({"L": const_img, "R": const_img}, {"L": w_left, "R": w_right}, levels=4)
    np.testing.assert_allclose(out, 140, atol=1)


def test_synthetic_render_smoke_and_exposure():
    K, D, ext = default_surround_rig(img_w=320, img_h=240)
    rvec, tvec = ext["Cam_Front"]
    img_dark = render_fisheye_scene(K, D, rvec, tvec, 320, 240, exposure_scale=0.6)
    img_bright = render_fisheye_scene(K, D, rvec, tvec, 320, 240, exposure_scale=1.2)
    assert img_dark.shape == (240, 320, 3)
    assert img_bright.mean() > img_dark.mean() * 1.5
