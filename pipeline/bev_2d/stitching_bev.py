"""Generate 2D flat-ground (Z = 0) Bird's-Eye View image and LUTs."""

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
from svm.geometry import make_bev_grid
from svm.io import (
    ProjectPaths,
    load_extrinsic,
    load_intrinsics,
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


def stitch_bev(
    data_dir: str | None = None,
    blend_mode: str | None = None,
    mask_mode: str | None = None,
    gain_comp: bool = False,
    gain_comp_per_channel: bool = False,
    prefer_eval_images: bool = True,
    debug: bool = False,
) -> str:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.bev_dir, exist_ok=True)
    os.makedirs(paths.bev_luts_dir, exist_ok=True)
    if debug:
        os.makedirs(paths.bev_debug_dir, exist_ok=True)

    K, D = load_intrinsics(paths.intrinsic_params_npz)
    images_dir = paths.resolve_stitch_images_dir(prefer_eval=prefer_eval_images)
    active_blend = blend_mode or config.BLEND_MODE
    active_mask = mask_mode or config.MASK_MODE
    lut_blend_mode = "radial" if active_blend in ("hard_seam", "multiband") else active_blend

    X, Y = make_bev_grid(config.BEV_WIDTH, config.BEV_HEIGHT, config.X_RANGE, config.Y_RANGE)
    Z = np.zeros_like(X)
    pts_3d = np.stack((X, Y, Z), axis=-1)

    raw_luts = {}
    warped_frames = {}
    valid_masks = {}

    print(f"Stitching 2D BEV ({active_mask} mask, {active_blend} blend) from {images_dir}...")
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
        warped_frames[cam] = warped
        valid_masks[cam] = lut["valid_mask"]
        print(f"  [Processing] {cam}: {int(np.count_nonzero(lut['valid_mask']))} valid pixels")

        if debug:
            new_K = K.copy()
            new_K[0, 0] *= 0.5
            new_K[1, 1] *= 0.5
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), new_K, (img_w, img_h), cv2.CV_16SC2
            )
            undist = cv2.remap(
                img, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            cv2.imwrite(os.path.join(paths.bev_debug_dir, f"{cam}_01_undistorted.png"), undist)
            cv2.imwrite(os.path.join(paths.bev_debug_dir, f"{cam}_02_project_bev.png"), warped)
            cv2.imwrite(
                os.path.join(paths.bev_debug_dir, f"{cam}_03_mask_before_weight.png"),
                (lut["valid_mask"] * 255).astype(np.uint8),
            )
            cv2.imwrite(
                os.path.join(paths.bev_debug_dir, f"{cam}_04_mask_after_weight.png"),
                (lut["weight"] * 255).astype(np.uint8),
            )
            weighted_vis = (warped.astype(np.float32) * lut["weight"][..., np.newaxis]).astype(
                np.uint8
            )
            cv2.imwrite(
                os.path.join(paths.bev_debug_dir, f"{cam}_05_weighted_project_bev.png"),
                weighted_vis,
            )

    if not raw_luts:
        raise RuntimeError("No cameras were processed; cannot build 2D BEV.")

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
        lut_path = os.path.join(paths.bev_luts_dir, f"lut_{cam}.npz")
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
        bev_img = blend_multiband(
            warped_frames,
            raw_w,
            cameras=list(raw_luts.keys()),
            levels=5,
            valid_masks=valid_masks,
        )
    else:
        acc = np.zeros((config.BEV_HEIGHT, config.BEV_WIDTH, 3), dtype=np.float32)
        for cam, lut in norm_luts.items():
            # Same arithmetic as the real-time CPU/GPU path: float gain, round once
            src = unscaled_warps[cam].astype(np.float32)
            if gains:
                src = src * np.asarray(gains[cam], dtype=np.float32).reshape(1, 1, 3)
            acc += src * lut["weight"][..., np.newaxis]
        bev_img = np.clip(np.rint(acc), 0.0, 255.0).astype(np.uint8)
    if config.DRAW_CAR_MASK:
        bev_img = draw_car_overlay(
            bev_img, config.CAR_LENGTH, config.CAR_WIDTH, config.PIXELS_PER_METER
        )

    output_path = os.path.join(paths.bev_dir, "bev.png")
    cv2.imwrite(output_path, bev_img)
    print(f"Saved 2D BEV -> {output_path}")
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stitch 2D BEV image and generate LUTs.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument(
        "--blend-mode",
        choices=("radial", "seam_feather", "hard_seam", "multiband"),
        default=None,
    )
    parser.add_argument("--mask-mode", choices=("elliptical", "circular"), default=None)
    parser.add_argument("--gain-comp", action="store_true", help="Enable exposure gain compensation")
    parser.add_argument(
        "--gain-comp-per-channel",
        action="store_true",
        help="Solve independent BGR channel gains (implies --gain-comp)",
    )
    parser.add_argument("--debug", action="store_true", help="Write per-camera debug visualizations")
    args = parser.parse_args(argv)
    stitch_bev(
        data_dir=args.data_dir,
        blend_mode=args.blend_mode,
        mask_mode=args.mask_mode,
        gain_comp=args.gain_comp or args.gain_comp_per_channel,
        gain_comp_per_channel=args.gain_comp_per_channel,
        debug=args.debug,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
