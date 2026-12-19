"""Unit and integration tests for photometric gain, GPU export, OBJ loading, and demo isolation."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo.demo import run_demo
from pipeline.gpu_render.export_gpu_assets import export_gpu_assets
from svm.io import ProjectPaths, load_json, load_obj, save_lut
from svm.photometric import apply_gain_compensation, solve_gain_compensation


def test_gain_compensation_recovers_exposure_mismatch():
    rng = np.random.default_rng(42)
    h, w = 80, 80
    # Textured base scene kept below saturation after scaling by 1.4x
    base = rng.uniform(50.0, 160.0, size=(h, w, 3)).astype(np.float32)

    true_scales = {
        "Cam_Front": 1.0,
        "Cam_Left": 1.4,
        "Cam_Back": 0.75,
        "Cam_Right": 1.15,
    }
    masks = {
        "Cam_Front": np.zeros((h, w), dtype=bool),
        "Cam_Left": np.zeros((h, w), dtype=bool),
        "Cam_Back": np.zeros((h, w), dtype=bool),
        "Cam_Right": np.zeros((h, w), dtype=bool),
    }
    masks["Cam_Front"][:50, :] = True
    masks["Cam_Left"][:, :50] = True
    masks["Cam_Back"][30:, :] = True
    masks["Cam_Right"][:, 30:] = True

    warped = {
        cam: np.clip(base * scale, 0, 255).astype(np.uint8)
        for cam, scale in true_scales.items()
    }

    overlap = masks["Cam_Front"] & masks["Cam_Left"]
    mae_before = float(
        np.mean(
            np.abs(
                warped["Cam_Front"][overlap].astype(np.float32)
                - warped["Cam_Left"][overlap].astype(np.float32)
            )
        )
    )

    gains = solve_gain_compensation(warped, masks, reg_lambda=1e-4)
    fixed = {c: apply_gain_compensation(warped[c], gains[c]) for c in warped}
    mae_after = float(
        np.mean(
            np.abs(
                fixed["Cam_Front"][overlap].astype(np.float32)
                - fixed["Cam_Left"][overlap].astype(np.float32)
            )
        )
    )

    assert mae_after < mae_before * 0.1


def test_export_gpu_assets_dynamic_size_and_sentinel(tmp_path):
    paths = ProjectPaths.default(str(tmp_path))
    h, w = 20, 30
    img_w, img_h = 1280, 960  # Non-1920x1536 resolution

    for cam in ("Cam_Front", "Cam_Back", "Cam_Left", "Cam_Right"):
        map_x = np.full((h, w), 640.0, dtype=np.float32)
        map_y = np.full((h, w), 480.0, dtype=np.float32)
        weight = np.full((h, w), 0.25, dtype=np.float32)
        valid = np.ones((h, w), dtype=bool)
        # Invalidate top-left pixel with garbage coordinate
        valid[0, 0] = False
        map_x[0, 0] = -9999.0
        map_y[0, 0] = 99999.0
        weight[0, 0] = 0.0
        save_lut(
            os.path.join(paths.bowl_luts_dir, f"lut_bowl_{cam}.npz"),
            map_x,
            map_y,
            weight,
            valid_mask=valid,
            image_size=(img_w, img_h),
        )

    meta = export_gpu_assets(data_dir=str(tmp_path))
    assert meta["lut_width"] == w
    assert meta["lut_height"] == h
    assert meta["camera_sizes"]["Front"] == [img_w, img_h]

    lut_f = np.fromfile(
        os.path.join(paths.gpu_assets_dir, "lut_Front.bin"), dtype=np.float32
    ).reshape(h, w, 2)
    assert np.all(np.isfinite(lut_f))
    # Invalid sentinel
    np.testing.assert_allclose(lut_f[0, 0], [-1.0, -1.0])
    # Valid texel-center UV: (640 + 0.5)/1280, (480 + 0.5)/960
    np.testing.assert_allclose(
        lut_f[5, 5], [640.5 / img_w, 480.5 / img_h], atol=1e-6
    )


def test_load_obj_handles_non_identical_indices_and_quads(tmp_path):
    obj = tmp_path / "quad.obj"
    obj.write_text(
        "\n".join(
            [
                "v 0 0 0",
                "v 1 0 0",
                "v 1 1 0",
                "v 0 1 0",
                "vt 0 0",
                "vt 1 1",
                "vn 0 0 1",
                "f 1/1/1 2/2/1 3/2/1 4/1/1",
            ]
        ),
        encoding="utf-8",
    )
    verts, indices = load_obj(str(obj))
    assert verts.shape == (4 * 8,)
    assert indices.shape == (6,)  # Quad triangulated into 2 triangles


def test_demo_is_isolated_from_data_calibration(tmp_path):
    repo_calib_dir = os.path.join(ROOT, "data", "calibration")
    existed_before = os.path.exists(repo_calib_dir)

    workspace = tmp_path / "ws"
    out_dir = tmp_path / "out"
    res = run_demo(workspace_dir=str(workspace), output_dir=str(out_dir))

    assert os.path.exists(res["demo_bev"])
    assert os.path.exists(res["demo_bowl"])
    assert os.path.exists(workspace / "gpu_assets" / "meta.json")
    meta = load_json(str(workspace / "gpu_assets" / "meta.json"))
    assert meta["camera_sizes"]["Front"] == [1920, 1536]
    assert os.path.exists(repo_calib_dir) == existed_before
