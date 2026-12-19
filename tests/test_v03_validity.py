"""Tests for the v0.3 research-validity fixes."""

import os

import numpy as np
import pytest

import config
from svm.geometry import bowl_z, ray_surface_intersection
from svm.io import load_lut, save_lut
from svm.metrics import (
    blend_evaluation_region,
    error_field_gradient,
    ghost_fraction,
)
from svm.projection import compose_from_luts, compute_camera_weight


def _bowl(x, y):
    return bowl_z(x, y, config.BOWL_FLAT_RECT_X, config.BOWL_FLAT_RECT_Y,
                  config.BOWL_FLAT_MARGIN, config.BOWL_STEEPNESS)


def test_default_bowl_rises_in_every_direction():
    """Regression: v0.2 defaults left the bowl flat on the diagonals (z = 0 at 45 deg)."""
    for deg in range(0, 360, 15):
        t = np.deg2rad(deg)
        z = float(_bowl(config.BOWL_MAX_RADIUS * np.cos(t), config.BOWL_MAX_RADIUS * np.sin(t)))
        assert z > 1.0, f"bowl rim only {z:.2f} m high at {deg} deg"


def test_default_bowl_keeps_calibration_pads_flat():
    sq = config.EXTRINSIC_CALIB_SQUARE_SIZE
    for cam, (cx, cy) in config.CALIB_PAD_CENTER.items():
        half_x = (config.EXTRINSIC_CALIB_PATTERN_H + 1) / 2.0 * sq
        half_y = (config.EXTRINSIC_CALIB_PATTERN_W + 1) / 2.0 * sq
        if cam in ("Cam_Left", "Cam_Right"):
            half_x, half_y = half_y, half_x
        for sx in (-1, 1):
            for sy in (-1, 1):
                assert float(_bowl(cx + sx * half_x, cy + sy * half_y)) == 0.0


def test_bowl_texture_grid_covers_mesh():
    assert config.BOWL_X_RANGE[1] >= config.BOWL_MAX_RADIUS
    assert config.BOWL_Y_RANGE[1] >= config.BOWL_MAX_RADIUS
    assert config.BOWL_CLIP_RADIUS >= config.BOWL_MAX_RADIUS


def test_ray_surface_intersection_matches_flat_analytic():
    C = np.array([0.0, 0.0, 1.25])
    P = np.array([2.5, 0.0, 0.5])
    hit = ray_surface_intersection(C, P - C, lambda x, y: np.zeros_like(x))
    expected_x = 2.5 * 1.25 / (1.25 - 0.5)
    assert hit is not None
    assert hit[0] == pytest.approx(expected_x, abs=1e-6)
    assert hit[2] == pytest.approx(0.0, abs=1e-6)


def test_ray_surface_intersection_bowl_hits_wall_earlier_and_on_surface():
    C = np.array([2.35, 0.0, 0.78])
    P = np.array([5.0, 0.0, 0.5])
    flat = ray_surface_intersection(C, P - C, lambda x, y: np.zeros_like(x))
    bowl = ray_surface_intersection(C, P - C, _bowl)
    assert bowl is not None and flat is not None
    assert bowl[0] < flat[0]
    assert bowl[2] == pytest.approx(float(_bowl(bowl[0], bowl[1])), abs=1e-6)


def test_ray_pointing_up_never_hits_flat_ground():
    C = np.array([0.0, 0.0, 1.0])
    assert ray_surface_intersection(C, np.array([1.0, 0.0, 0.2]), lambda x, y: np.zeros_like(x)) is None


def test_seam_feather_sector_follows_seam_angle():
    """Front camera owns |theta| < seam angle; a point at 30 deg belongs to the side camera
    when the seam is at the car-corner angle (21.6 deg) but to the front camera at 45 deg."""
    theta = np.deg2rad(30.0)
    wx = np.array([[5.0 * np.cos(theta)]])
    wy = np.array([[5.0 * np.sin(theta)]])
    mx = np.array([[480.0]], dtype=np.float32)
    my = np.array([[360.0]], dtype=np.float32)
    valid = np.array([[True]])

    def w(cam, seam):
        return float(compute_camera_weight(
            mx, my, 960, 720, valid, world_x=wx, world_y=wy, cam_name=cam,
            blend_mode="seam_feather", seam_feather_deg=5.0, seam_angle_deg=seam,
        )[0, 0])

    assert w("Cam_Front", 45.0) > w("Cam_Left", 45.0)
    assert w("Cam_Left", config.SEAM_ANGLE_DEG) > w("Cam_Front", config.SEAM_ANGLE_DEG)
    assert config.SEAM_ANGLE_DEG == pytest.approx(
        np.degrees(np.arctan2(config.CAR_WIDTH / 2, config.CAR_LENGTH / 2))
    )


def test_seam_angle_out_of_range_raises():
    one = np.ones((1, 1))
    with pytest.raises(ValueError):
        compute_camera_weight(one.astype(np.float32), one.astype(np.float32), 10, 10,
                              one.astype(bool), world_x=one, world_y=one, cam_name="Cam_Front",
                              blend_mode="seam_feather", seam_angle_deg=90.0)


def test_lut_gain_roundtrip_and_realtime_compose(tmp_path):
    h, w = 4, 5
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    path = os.path.join(tmp_path, "lut.npz")
    save_lut(path, mx, my, np.ones((h, w), np.float32), gain=[0.5, 1.0, 2.0])
    lut = load_lut(path)
    np.testing.assert_allclose(lut["gain"], [0.5, 1.0, 2.0])

    frame = np.full((h, w, 3), 100, np.uint8)
    out = compose_from_luts({"Cam_Front": frame}, {"Cam_Front": lut}, cameras=["Cam_Front"])
    np.testing.assert_array_equal(out[0, 0], [50, 100, 200])


def test_lut_without_gain_defaults_to_unity(tmp_path):
    path = os.path.join(tmp_path, "old.npz")
    z = np.zeros((2, 2), np.float32)
    np.savez_compressed(path, map_x=z, map_y=z, weight=z)
    np.testing.assert_allclose(load_lut(path)["gain"], [1.0, 1.0, 1.0])


def test_blend_region_requires_two_views():
    a = np.zeros((20, 20), bool); a[:, :12] = True
    b = np.zeros((20, 20), bool); b[:, 8:] = True
    r = blend_evaluation_region({"A": a, "B": b}, erode_px=0)
    assert r[:, 8:12].all() and not r[:, :8].any() and not r[:, 12:].any()


def test_error_field_gradient_penalises_step_not_content():
    h, w = 64, 64
    rng = np.random.default_rng(0)
    content = rng.integers(0, 255, size=(h, w, 3)).astype(np.float32)
    region = np.ones((h, w), bool)
    step = content.copy(); step[:, w // 2:] += 40
    ramp = content + np.linspace(0, 40, w, dtype=np.float32)[None, :, None]
    g_step = error_field_gradient(np.clip(step, 0, 255).astype(np.uint8),
                                  content.astype(np.uint8), region)["p99"]
    g_ramp = error_field_gradient(np.clip(ramp, 0, 255).astype(np.uint8),
                                  content.astype(np.uint8), region)["p99"]
    g_same = error_field_gradient(content.astype(np.uint8), content.astype(np.uint8), region)["p99"]
    assert g_same == pytest.approx(0.0, abs=1e-3)
    assert g_step > 2.0 * g_ramp


def test_ghost_fraction_zero_for_hard_choice_one_for_average():
    h, w = 10, 10
    a = np.zeros((h, w, 3), np.uint8)
    b = np.full((h, w, 3), 200, np.uint8)
    masks = {"A": np.ones((h, w), bool), "B": np.ones((h, w), bool)}
    region = np.ones((h, w), bool)
    pick = ghost_fraction(a, {"A": a, "B": b}, masks, region)
    avg = ghost_fraction(np.full((h, w, 3), 100, np.uint8), {"A": a, "B": b}, masks, region)
    assert pick["ghost_fraction"] == 0.0
    assert avg["ghost_fraction"] == 1.0


def test_compose_rounds_to_nearest_like_gpu():
    """GPU writes to RGBA8 with round-to-nearest; the CPU path must not truncate."""
    h, w = 2, 2
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    lut = {"map_x": mx, "map_y": my, "weight": np.ones((h, w), np.float32),
           "gain": np.array([1.009, 1.0, 1.0], np.float32)}
    frame = np.full((h, w, 3), 100, np.uint8)  # 100 * 1.009 = 100.9 -> 101, not 100
    out = compose_from_luts({"Cam_Front": frame}, {"Cam_Front": lut}, cameras=["Cam_Front"])
    assert int(out[0, 0, 0]) == 101
