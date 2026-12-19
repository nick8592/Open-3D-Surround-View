"""Generate a complete Blender-free synthetic surround-view dataset with ground truth.

Outputs under ``--data-dir``:
- ``calibration/intrinsic/images/intrinsic_calib_XX.png``
- ``calibration/extrinsic/images/Cam_*.png``      (isolated pads for calibration)
- ``calibration/extrinsic/images_eval/Cam_*.png`` (consistent scene for stitching/eval)
- ``ground_truth.json``                           (exact K, D, rvec, tvec)
"""

from __future__ import annotations

import argparse
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.synthetic import generate_synthetic_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate pure-Python synthetic fisheye dataset with exact ground truth."
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.join(BASE_DIR, "data_synth"),
        help="Target dataset directory (default: ./data_synth)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Fisheye image width")
    parser.add_argument("--height", type=int, default=960, help="Fisheye image height")
    parser.add_argument("--noise-std", type=float, default=0.0, help="Gaussian pixel noise std")
    parser.add_argument(
        "--exposure-mismatch",
        action="store_true",
        help="Apply realistic per-camera exposure & color-balance drift to images_eval/",
    )
    parser.add_argument("--no-obstacles", action="store_true", help="Flat ground scene only (Z=0)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    exposure_scales = None
    color_gains = None
    if args.exposure_mismatch:
        exposure_scales = {
            "Cam_Front": 1.00,
            "Cam_Left": 1.28,
            "Cam_Back": 0.78,
            "Cam_Right": 1.12,
        }
        color_gains = {
            "Cam_Front": (1.00, 1.00, 1.00),
            "Cam_Left": (0.94, 1.02, 1.06),
            "Cam_Back": (1.06, 0.99, 0.92),
            "Cam_Right": (0.97, 1.03, 1.02),
        }

    print(f"Generating synthetic dataset ({args.width}x{args.height}) -> {args.data_dir}")
    gt = generate_synthetic_dataset(
        data_dir=args.data_dir,
        img_w=args.width,
        img_h=args.height,
        pad_centers=config.CALIB_PAD_CENTER,
        intr_pattern_w=config.INTRINSIC_CALIB_PATTERN_W,
        intr_pattern_h=config.INTRINSIC_CALIB_PATTERN_H,
        intr_square_size=config.INTRINSIC_CALIB_SQUARE_SIZE,
        extr_pattern_w=config.EXTRINSIC_CALIB_PATTERN_W,
        extr_pattern_h=config.EXTRINSIC_CALIB_PATTERN_H,
        extr_square_size=config.EXTRINSIC_CALIB_SQUARE_SIZE,
        exposure_scales=exposure_scales,
        color_gains_bgr=color_gains,
        noise_std=args.noise_std,
        include_obstacles=not args.no_obstacles,
        seed=args.seed,
    )
    print(f"Done. Ground truth saved to {os.path.join(args.data_dir, 'ground_truth.json')}")
    print(f"  K fx={gt['K'][0][0]:.2f}, fy={gt['K'][1][1]:.2f}, cx={gt['K'][0][2]:.2f}, cy={gt['K'][1][2]:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
