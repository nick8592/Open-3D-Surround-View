"""Evaluate extrinsic calibration via fisheye 3D->2D reprojection error.

Shares the exact same chessboard detector, corner-ordering handling, and pad
geometry definition as ``calibrate_extrinsic.py``.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.calibration import (
    compute_reprojection_error,
    detect_chessboard_corners,
    validate_eol_calibration,
)
from svm.geometry import get_pad_3d_points
from svm.io import ProjectPaths, load_extrinsic, load_intrinsics, load_json, save_json


def evaluate_extrinsic(
    data_dir: str | None = None,
    eol_check: bool = False,
) -> dict:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.extrinsic_debug_dir, exist_ok=True)

    K, D = load_intrinsics(paths.intrinsic_params_npz)
    report = {}
    extrinsics_loaded = {}

    print("\nVerifying Extrinsics via Fisheye Reprojection Error...\n" + "-" * 56)
    for cam, pad_center in config.CALIB_PAD_CENTER.items():
        img_path = os.path.join(paths.extrinsic_images_dir, f"{cam}.png")
        ext_path = paths.extrinsic_npz(cam)
        if not os.path.exists(img_path) or not os.path.exists(ext_path):
            print(f"[{cam}] Missing image or extrinsic parameters.")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"[{cam}] Failed to read image.")
            continue
        rvec, tvec = load_extrinsic(ext_path)
        extrinsics_loaded[cam] = (rvec, tvec)

        obj_pts, pattern_size = get_pad_3d_points(
            pad_center[0],
            pad_center[1],
            cam,
            pattern_w=config.EXTRINSIC_CALIB_PATTERN_W,
            pattern_h=config.EXTRINSIC_CALIB_PATTERN_H,
            square_size=config.EXTRINSIC_CALIB_SQUARE_SIZE,
        )

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = detect_chessboard_corners(gray, pattern_size)

        vis = img.copy()
        if ret and corners is not None:
            metrics = compute_reprojection_error(
                obj_pts, corners, rvec, tvec, K, D, allow_reverse=True
            )
            proj_pts = metrics["projected_pts"]
            print(
                f"[{cam}] Mean={metrics['mean_px']:.4f}px  "
                f"RMSE={metrics['rmse_px']:.4f}px  "
                f"Max={metrics['max_px']:.4f}px  "
                f"(reversed={metrics['was_reversed']})"
            )
            report[cam] = {
                "corners_found": True,
                "mean_px": metrics["mean_px"],
                "rmse_px": metrics["rmse_px"],
                "max_px": metrics["max_px"],
                "was_reversed": metrics["was_reversed"],
            }
            for pt in proj_pts:
                cv2.circle(vis, (int(pt[0]), int(pt[1])), 5, (0, 255, 0), -1)
        else:
            print(f"[{cam}] Could not detect chessboard corners for quantitative error.")
            report[cam] = {"corners_found": False}

        cv2.imwrite(os.path.join(paths.extrinsic_debug_dir, f"reproject_{cam}.png"), vis)

    if eol_check:
        intr_summary_path = os.path.join(paths.intrinsic_params_dir, "intrinsic_summary.json")
        intr_rms = None
        if os.path.exists(intr_summary_path):
            intr_rms = load_json(intr_summary_path).get("rms_px")
        eol = validate_eol_calibration(K, extrinsics_loaded, report, intrinsic_rms_px=intr_rms)
        report["eol_validation"] = eol
        status = "PASS" if eol["passed"] else "FAIL"
        print(f"EOL Tolerance Gate: {status}")
        for msg in eol["failures"]:
            print(f"  [EOL FAIL] {msg}")

    save_json(os.path.join(paths.extrinsic_debug_dir, "extrinsic_eval.json"), report)
    print("-" * 56 + f"\nVisual results saved to: {paths.extrinsic_debug_dir}")
    if eol_check and not report["eol_validation"]["passed"]:
        raise RuntimeError("EOL calibration validation failed")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate extrinsic calibration reprojection error.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument(
        "--eol-check",
        action="store_true",
        help="Enforce End-of-Line (EOL) factory tolerance gates and fail on violation",
    )
    args = parser.parse_args(argv)
    evaluate_extrinsic(data_dir=args.data_dir, eol_check=args.eol_check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
