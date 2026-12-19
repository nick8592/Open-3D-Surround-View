"""Tests for v0.4 production-vehicle & research extensions."""

import os
import sys

import cv2
import numpy as np
import pytest

import config
from svm.adas import (
    build_adas_gl_ribbons,
    build_vehicle_proxy_mesh,
    compute_ackermann_trajectories,
    draw_adas_overlay,
)
from svm.calibration import refine_extrinsics_photometric, validate_eol_calibration
from svm.geometry import (
    arc_length_tex_grid_to_world_3d,
    arc_length_world_to_tex_xy,
    bowl_surface_arc_length,
    bowl_z,
    make_bev_grid,
)
from svm.metrics import (
    compute_overlap_metrics,
    rotation_geodesic_error_deg,
)
from svm.photometric import (
    OnlineGainCompensator,
    apply_radial_vignetting_correction,
    estimate_radial_vignetting,
)
from svm.projection import (
    build_camera_lut,
    compose_multiband_from_luts,
    normalize_lut_weights,
)
from svm.synthetic import (
    default_surround_rig,
    make_camera_pose,
    render_fisheye_scene,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pipeline.gpu_render.export_gpu_assets import export_gpu_assets
from svm.io import ProjectPaths, load_json, save_lut


def test_online_gain_compensator_tracks_drift_and_rejects_outliers():
    K, D, ext = default_surround_rig(img_w=480, img_h=360)
    X, Y = make_bev_grid(200, 200, (-5.0, 5.0), (-5.0, 5.0))
    pts = np.stack((X, Y, np.zeros_like(X)), axis=-1)

    raw_luts = {
        cam: build_camera_lut(pts, K, D, ext[cam][0], ext[cam][1], 480, 360, cam_name=cam)
        for cam in config.CAMERA_NAMES
    }
    norm_luts = normalize_lut_weights(raw_luts)

    exposures = {"Cam_Front": 1.0, "Cam_Left": 1.35, "Cam_Back": 0.70, "Cam_Right": 1.10}
    frames = {
        cam: render_fisheye_scene(K, D, ext[cam][0], ext[cam][1], 480, 360, exposure_scale=exposures[cam])
        for cam in config.CAMERA_NAMES
    }

    tracker = OnlineGainCompensator(norm_luts, cameras=config.CAMERA_NAMES, ema_alpha=1.0)
    gains = tracker.update(frames)

    # Estimated gain ratios must closely match inverse exposure ratios
    ratio_back_front = float(gains["Cam_Back"][0] / gains["Cam_Front"][0])
    expected_ratio = exposures["Cam_Front"] / exposures["Cam_Back"]
    assert ratio_back_front == pytest.approx(expected_ratio, rel=0.12)

    # Inject a localized bright flare outlier patch into 5% of Cam_Back pixels
    corrupted = dict(frames)
    cb = corrupted["Cam_Back"].copy()
    cb[:40, :40] = 255
    corrupted["Cam_Back"] = cb
    gains_robust = tracker.update(corrupted)
    assert float(gains_robust["Cam_Back"][0] / gains_robust["Cam_Front"][0]) == pytest.approx(
        expected_ratio, rel=0.15
    )


def test_compose_multiband_from_luts_preserves_constant_and_alpha():
    h, w = 64, 64
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    wt_l = np.zeros((h, w), dtype=np.float32)
    wt_r = np.zeros((h, w), dtype=np.float32)
    wt_l[:, :40] = 1.0
    wt_r[:, 24:] = 1.0
    luts = normalize_lut_weights(
        {
            "Cam_Left": {"map_x": mx, "map_y": my, "weight": wt_l, "valid_mask": wt_l > 0},
            "Cam_Right": {"map_x": mx, "map_y": my, "weight": wt_r, "valid_mask": wt_r > 0},
        }
    )
    frames = {
        "Cam_Left": np.full((h, w, 3), 130, dtype=np.uint8),
        "Cam_Right": np.full((h, w, 3), 130, dtype=np.uint8),
    }
    bgra = compose_multiband_from_luts(frames, luts, return_alpha=True)
    assert bgra.shape == (h, w, 4)
    np.testing.assert_allclose(bgra[..., :3], 130, atol=1)
    assert int(bgra[..., 3].min()) == 255


def test_arc_length_bowl_uv_matches_flat_floor_and_inverts_cleanly():
    kwargs = dict(flat_rect_x=3.0, flat_rect_y=1.5, flat_margin=1.5, steepness=0.25)
    # On flat floor along +X (x <= 4.5), arc length equals Euclidean radius
    s_flat = bowl_surface_arc_length(np.array([0.0, 2.0, 4.4]), np.zeros(3), **kwargs)
    np.testing.assert_allclose(s_flat, [0.0, 2.0, 4.4], atol=1e-4)

    # On rising wall (x = 9.0), 3D surface arc length strictly exceeds planar radius
    s_wall = float(bowl_surface_arc_length(9.0, 0.0, **kwargs))
    assert s_wall > 9.0 + 1.5

    # Round-trip world -> tex -> world inside bowl
    X, Y = make_bev_grid(80, 80, (-10.0, 10.0), (-10.0, 10.0))
    pts3d = arc_length_tex_grid_to_world_3d(X, Y, max_radius=9.5, **kwargs)
    xt, yt = arc_length_world_to_tex_xy(pts3d[..., 0], pts3d[..., 1], max_radius=9.5, **kwargs)
    inside = np.hypot(X, Y) < 7.0
    np.testing.assert_allclose(xt[inside], X[inside], atol=5e-2)
    np.testing.assert_allclose(yt[inside], Y[inside], atol=5e-2)
    np.testing.assert_allclose(
        pts3d[..., 2], bowl_z(pts3d[..., 0], pts3d[..., 1], **kwargs), atol=1e-6
    )


def test_ackermann_adas_trajectories_and_proxy_mesh():
    straight = compute_ackermann_trajectories(0.0, reverse=True)
    assert straight["y_icr_m"] is None
    np.testing.assert_allclose(straight["left_wheel"][:, 1], 0.81, atol=1e-5)

    left_turn = compute_ackermann_trajectories(25.0, reverse=True, wheelbase=2.85)
    assert left_turn["y_icr_m"] == pytest.approx(2.85 / np.tan(np.deg2rad(25.0)))
    # Reversing with positive (left) steering swings rear bumper toward +Y
    assert left_turn["left_wheel"][-1, 1] > left_turn["left_wheel"][0, 1]

    verts, idx = build_adas_gl_ribbons(left_turn)
    assert verts.ndim == 1 and len(verts) % 9 == 0
    assert len(idx) > 0 and len(idx) % 3 == 0

    car_v, car_i = build_vehicle_proxy_mesh()
    assert len(car_v) % 9 == 0 and len(car_i) % 3 == 0

    canvas = np.zeros((200, 200, 3), dtype=np.uint8)
    drawn = draw_adas_overlay(canvas, (-5.0, 5.0), (-5.0, 5.0), steering_deg=-18.0)
    assert int(drawn.sum()) > 0


def test_photometric_self_calibration_recovers_bumped_side_camera():
    K, D, ext_gt = default_surround_rig(img_w=640, img_h=480)
    imgs = {
        cam: render_fisheye_scene(K, D, ext_gt[cam][0], ext_gt[cam][1], 640, 480)
        for cam in config.CAMERA_NAMES
    }

    # Simulate 1.5 deg pitch + 1.2 deg yaw mount bump on Cam_Left
    drifted = dict(ext_gt)
    drifted["Cam_Left"] = make_camera_pose((0.55, 1.05, 1.25), yaw_deg=91.2, pitch_deg=35.5, roll_deg=0.8)

    X, Y = make_bev_grid(300, 300, (-5.0, 5.0), (-5.0, 5.0))
    pts = np.stack((X, Y, np.zeros_like(X)), axis=-1)

    err_before = rotation_geodesic_error_deg(drifted["Cam_Left"][0], ext_gt["Cam_Left"][0])
    recovered = refine_extrinsics_photometric(
        imgs, drifted, K, D, pts, cameras=config.CAMERA_NAMES, anchor_cam="Cam_Front"
    )
    err_after = rotation_geodesic_error_deg(recovered["Cam_Left"][0], ext_gt["Cam_Left"][0])
    assert err_after < err_before * 0.35


def test_eol_validation_gate_passes_and_catches_bad_mount():
    K, _, ext = default_surround_rig()
    rep = {c: {"mean_px": 0.25} for c in ext}
    ok = validate_eol_calibration(K, ext, rep, intrinsic_rms_px=0.22)
    assert ok["passed"] is True

    bad_ext = dict(ext)
    bad_ext["Cam_Left"] = make_camera_pose((0.5, 1.0, 0.1), yaw_deg=90.0, pitch_deg=34.0)
    fail = validate_eol_calibration(K, bad_ext, rep, intrinsic_rms_px=0.22)
    assert fail["passed"] is False and any("Cam_Left" in m for m in fail["failures"])


def test_radial_vignetting_estimation_and_correction():
    K, D, ext = default_surround_rig(img_w=480, img_h=360)
    true_v1, true_v2 = -0.32, -0.10
    imgs_vig = {
        cam: render_fisheye_scene(
            K, D, ext[cam][0], ext[cam][1], 480, 360, vignetting_coeffs=(true_v1, true_v2)
        )
        for cam in config.CAMERA_NAMES
    }
    X, Y = make_bev_grid(240, 240, (-5.0, 5.0), (-5.0, 5.0))
    pts = np.stack((X, Y, np.zeros_like(X)), axis=-1)
    luts = normalize_lut_weights(
        {
            cam: build_camera_lut(pts, K, D, ext[cam][0], ext[cam][1], 480, 360, cam_name=cam)
            for cam in config.CAMERA_NAMES
        }
    )
    warped_before = {
        c: cv2.remap(imgs_vig[c], luts[c]["map_x"], luts[c]["map_y"], cv2.INTER_LINEAR)
        for c in config.CAMERA_NAMES
    }
    ov_mask = luts["Cam_Front"]["valid_mask"] & luts["Cam_Left"]["valid_mask"]
    mae_before = compute_overlap_metrics(warped_before["Cam_Front"], warped_before["Cam_Left"], ov_mask)["mae_255"]

    v1_est, v2_est = estimate_radial_vignetting(warped_before, luts, cameras=config.CAMERA_NAMES)
    assert v1_est < -0.1

    imgs_fixed = {
        c: apply_radial_vignetting_correction(imgs_vig[c], v1_est, v2_est)
        for c in config.CAMERA_NAMES
    }
    warped_after = {
        c: cv2.remap(imgs_fixed[c], luts[c]["map_x"], luts[c]["map_y"], cv2.INTER_LINEAR)
        for c in config.CAMERA_NAMES
    }
    mae_after = compute_overlap_metrics(warped_after["Cam_Front"], warped_after["Cam_Left"], ov_mask)["mae_255"]
    assert mae_after < mae_before * 0.75


def test_export_gpu_assets_float16_halves_bytes_and_preserves_sentinel(tmp_path):
    paths = ProjectPaths.default(str(tmp_path))
    h, w = 16, 24
    for cam in ("Cam_Front", "Cam_Back", "Cam_Left", "Cam_Right"):
        mx = np.full((h, w), 320.0, dtype=np.float32)
        my = np.full((h, w), 240.0, dtype=np.float32)
        wt = np.full((h, w), 0.25, dtype=np.float32)
        valid = np.ones((h, w), dtype=bool)
        valid[0, 0] = False
        wt[0, 0] = 0.0
        save_lut(
            os.path.join(paths.bowl_luts_dir, f"lut_bowl_{cam}.npz"),
            mx, my, wt, valid_mask=valid, image_size=(640, 480),
        )

    meta = export_gpu_assets(data_dir=str(tmp_path), lut_precision="float16")
    assert meta["lut_dtype"] == "float16"
    assert os.path.getsize(os.path.join(paths.gpu_assets_dir, "lut_Front.bin")) == h * w * 2 * 2
    arr = np.fromfile(os.path.join(paths.gpu_assets_dir, "lut_Front.bin"), dtype=np.float16).reshape(h, w, 2)
    np.testing.assert_allclose(arr[0, 0], [-1.0, -1.0])
    np.testing.assert_allclose(arr[4, 4], [320.5 / 640.0, 240.5 / 480.0], atol=1e-3)
