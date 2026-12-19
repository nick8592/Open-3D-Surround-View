"""Generate 3D bowl texture and pre-normalized projection LUTs.

Projects every BEV-grid point (X, Y, bowl_z(X, Y)) onto the 4 fisheye cameras
using the exact same surface geometry as ``build_bowl.py``.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.geometry import arc_length_tex_grid_to_world_3d, bowl_z, make_bev_grid
from svm.io import (
    ProjectPaths,
    load_extrinsic,
    load_intrinsics,
    save_json,
    save_lut,
)
from svm.photometric import (
    apply_gain_compensation,
    blend_multiband,
    hard_seam_weights,
    solve_gain_compensation,
)
from svm.projection import (
    build_camera_lut,
    draw_car_overlay,
    normalize_lut_weights,
)


def stitch_bowl(
    data_dir: str | None = None,
    blend_mode: str | None = None,
    mask_mode: str | None = None,
    uv_mode: str | None = None,
    gain_comp: bool = False,
    gain_comp_per_channel: bool = False,
    prefer_eval_images: bool = True,
    debug: bool = False,
) -> str:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.bowl_dir, exist_ok=True)
    os.makedirs(paths.bowl_luts_dir, exist_ok=True)
    if debug:
        os.makedirs(paths.bowl_debug_dir, exist_ok=True)

    K, D = load_intrinsics(paths.intrinsic_params_npz)
    images_dir = paths.resolve_stitch_images_dir(prefer_eval=prefer_eval_images)
    active_blend = blend_mode or config.BLEND_MODE
    active_mask = mask_mode or config.MASK_MODE
    active_uv = uv_mode or config.BOWL_UV_MODE
    lut_blend_mode = "radial" if active_blend in ("hard_seam", "multiband") else active_blend

    X, Y = make_bev_grid(
        config.BOWL_TEX_WIDTH, config.BOWL_TEX_HEIGHT, config.BOWL_X_RANGE, config.BOWL_Y_RANGE
    )
    if active_uv == "planar_xy":
        Z = bowl_z(
            X,
            Y,
            flat_rect_x=config.BOWL_FLAT_RECT_X,
            flat_rect_y=config.BOWL_FLAT_RECT_Y,
            flat_margin=config.BOWL_FLAT_MARGIN,
            steepness=config.BOWL_STEEPNESS,
        )
        pts_3d = np.stack((X, Y, Z), axis=-1)
    elif active_uv == "arc_length":
        pts_3d = arc_length_tex_grid_to_world_3d(
            X,
            Y,
            max_radius=config.BOWL_MAX_RADIUS,
            flat_rect_x=config.BOWL_FLAT_RECT_X,
            flat_rect_y=config.BOWL_FLAT_RECT_Y,
            flat_margin=config.BOWL_FLAT_MARGIN,
            steepness=config.BOWL_STEEPNESS,
        )
    else:
        raise ValueError(f"Unknown uv_mode: {active_uv!r}")

    raw_luts = {}
    frames = {}
    warped_frames = {}
    valid_masks = {}

    print(
        f"Stitching 3D bowl ({active_mask} mask, {active_blend} blend, {active_uv} UV) "
        f"from {images_dir}..."
    )
    for cam in config.CAMERA_NAMES:
        ext_path = paths.extrinsic_npz(cam)
        img_path = os.path.join(images_dir, f"{cam}.png")
        if not os.path.exists(ext_path) or not os.path.exists(img_path):
            print(f"  [Skip] {cam} (missing extrinsic or image)")
            continue

        rvec, tvec = load_extrinsic(ext_path)
        img = cv2.imread(img_path)
        if img is None:
            print(f"  [Skip] {cam} (failed to read {img_path})")
            continue
        img_h, img_w = img.shape[:2]

        lut = build_camera_lut(
            pts_3d_hw3=pts_3d,
            K=K,
            D=D,
            rvec=rvec,
            tvec=tvec,
            img_w=img_w,
            img_h=img_h,
            cam_name=cam,
            mask_radius_scale=config.MASK_RADIUS_SCALE,
            mask_mode=active_mask,
            blend_mode=lut_blend_mode,
            seam_feather_deg=config.SEAM_FEATHER_DEG,
            seam_angle_deg=config.SEAM_ANGLE_DEG,
        )
        warped = cv2.remap(
            img,
            lut["map_x"],
            lut["map_y"],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        raw_luts[cam] = lut
        frames[cam] = img
        warped_frames[cam] = warped
        valid_masks[cam] = lut["valid_mask"]
        print(f"  [Processing] {cam}: {int(np.count_nonzero(lut['valid_mask']))} valid pixels")

        if debug:
            cv2.imwrite(os.path.join(paths.bowl_debug_dir, f"{cam}_project_bowl.png"), warped)
            cv2.imwrite(
                os.path.join(paths.bowl_debug_dir, f"{cam}_weight.png"),
                (lut["weight"] * 255).astype(np.uint8),
            )

    if not raw_luts:
        raise RuntimeError("No cameras were processed; cannot build 3D bowl texture.")

    unscaled_warps = dict(warped_frames)
    gains = None
    if gain_comp:
        gains = solve_gain_compensation(
            warped_frames,
            valid_masks,
            cameras=list(raw_luts.keys()),
            per_channel=gain_comp_per_channel,
        )
        mode_lbl = "per-channel BGR" if gain_comp_per_channel else "scalar luminance"
        print(f"Applied photometric gain compensation ({mode_lbl}):")
        for cam, g in gains.items():
            warped_frames[cam] = apply_gain_compensation(warped_frames[cam], g)
            print(f"  {cam}: gain={[round(float(v), 4) for v in g]}")

    if active_blend == "hard_seam":
        raw_w = {c: l["weight"] for c, l in raw_luts.items()}
        hard_w = hard_seam_weights(raw_w, cameras=list(raw_luts.keys()))
        norm_luts = {c: {**l, "weight": hard_w[c]} for c, l in raw_luts.items()}
    else:
        norm_luts = normalize_lut_weights(raw_luts)

    for cam, lut in norm_luts.items():
        lut_path = os.path.join(paths.bowl_luts_dir, f"lut_bowl_{cam}.npz")
        save_lut(
            lut_path,
            map_x=lut["map_x"],
            map_y=lut["map_y"],
            weight=lut["weight"],
            valid_mask=lut["valid_mask"],
            image_size=tuple(int(v) for v in lut["image_size"]),
            gain=gains.get(cam) if gains else None,
        )
        print(f"  Saved LUT -> {lut_path}")

    if active_blend == "multiband":
        raw_w = {c: l["weight"] for c, l in raw_luts.items()}
        bowl_tex = blend_multiband(
            warped_frames,
            raw_w,
            cameras=list(raw_luts.keys()),
            levels=5,
            valid_masks=valid_masks,
        )
    else:
        acc = np.zeros((config.BOWL_TEX_HEIGHT, config.BOWL_TEX_WIDTH, 3), dtype=np.float32)
        for cam, lut in norm_luts.items():
            # Same arithmetic as the real-time CPU/GPU path: float gain, round once
            src = unscaled_warps[cam].astype(np.float32)
            if gains:
                src = src * np.asarray(gains[cam], dtype=np.float32).reshape(1, 1, 3)
            acc += src * lut["weight"][..., np.newaxis]
        bowl_tex = np.clip(np.rint(acc), 0.0, 255.0).astype(np.uint8)
    if config.DRAW_CAR_MASK:
        bowl_tex = draw_car_overlay(
            bowl_tex, config.CAR_LENGTH, config.CAR_WIDTH, config.BOWL_PIXELS_PER_METER
        )

    cv2.imwrite(paths.bowl_texture_path, bowl_tex)
    save_json(
        os.path.join(paths.bowl_dir, "meta.json"),
        {
            "tex_width": config.BOWL_TEX_WIDTH,
            "tex_height": config.BOWL_TEX_HEIGHT,
            "x_range": list(config.BOWL_X_RANGE),
            "y_range": list(config.BOWL_Y_RANGE),
            "pixels_per_meter": config.BOWL_PIXELS_PER_METER,
            "bowl_max_radius": config.BOWL_MAX_RADIUS,
            "bowl_flat_rect_x": config.BOWL_FLAT_RECT_X,
            "bowl_flat_rect_y": config.BOWL_FLAT_RECT_Y,
            "bowl_flat_margin": config.BOWL_FLAT_MARGIN,
            "bowl_steepness": config.BOWL_STEEPNESS,
            "uv_mode": active_uv,
            "mask_mode": active_mask,
            "blend_mode": active_blend,
            "gain_comp": gain_comp,
            "gains": {c: g.tolist() for c, g in gains.items()} if gains else None,
            "cameras": list(norm_luts.keys()),
            "realtime_note": (
                "LUT weights are radial/seam_feather/hard_seam; multiband blending is "
                "offline-only (bowl_texture.png). Gains ARE stored per LUT and applied in real time."
            ),
        },
    )
    print(f"Saved 3D bowl texture -> {paths.bowl_texture_path}")
    return paths.bowl_texture_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stitch 3D bowl texture and generate LUTs.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument(
        "--blend-mode",
        choices=("radial", "seam_feather", "hard_seam", "multiband"),
        default=None,
    )
    parser.add_argument("--mask-mode", choices=("elliptical", "circular"), default=None)
    parser.add_argument(
        "--uv-mode",
        choices=("planar_xy", "arc_length"),
        default=None,
        help="Bowl UV parameterization (default: config.BOWL_UV_MODE)",
    )
    parser.add_argument("--gain-comp", action="store_true", help="Enable exposure gain compensation")
    parser.add_argument(
        "--gain-comp-per-channel",
        action="store_true",
        help="Solve independent BGR channel gains (implies --gain-comp)",
    )
    parser.add_argument("--debug", action="store_true", help="Write per-camera debug visualizations")
    args = parser.parse_args(argv)
    stitch_bowl(
        data_dir=args.data_dir,
        blend_mode=args.blend_mode,
        mask_mode=args.mask_mode,
        uv_mode=args.uv_mode,
        gain_comp=args.gain_comp or args.gain_comp_per_channel,
        gain_comp_per_channel=args.gain_comp_per_channel,
        debug=args.debug,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
