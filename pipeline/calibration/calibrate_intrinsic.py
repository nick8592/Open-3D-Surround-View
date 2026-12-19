"""Equidistant fisheye intrinsic calibration from checkerboard captures."""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.calibration import detect_chessboard_corners
from svm.io import ProjectPaths, save_intrinsics, save_json


def calibrate_intrinsic(data_dir: str | None = None, debug: bool = True) -> dict:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.intrinsic_params_dir, exist_ok=True)
    if debug:
        os.makedirs(paths.intrinsic_debug_dir, exist_ok=True)

    pattern_w = config.INTRINSIC_CALIB_PATTERN_W
    pattern_h = config.INTRINSIC_CALIB_PATTERN_H
    pattern_size = (pattern_w, pattern_h)

    objp = np.zeros((1, pattern_w * pattern_h, 3), np.float64)
    objp[0, :, :2] = (
        np.mgrid[0:pattern_w, 0:pattern_h].T.reshape(-1, 2)
        * config.INTRINSIC_CALIB_SQUARE_SIZE
    )

    input_pattern = os.path.join(paths.intrinsic_images_dir, "*.png")
    images = sorted(glob.glob(input_pattern))
    if not images:
        raise FileNotFoundError(f"No intrinsic calibration images found: {input_pattern}")

    print(f"Processing {len(images)} intrinsic calibration images...")
    objpoints = []
    imgpoints = []
    image_size = None
    accepted = []

    for fname in images:
        img = cv2.imread(fname)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])

        ret, corners = detect_chessboard_corners(gray, pattern_size)
        if ret and corners is not None:
            objpoints.append(objp)
            imgpoints.append(corners.astype(np.float64).reshape(-1, 1, 2))
            accepted.append(os.path.basename(fname))
            if debug:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, pattern_size, corners, ret)
                cv2.imwrite(
                    os.path.join(paths.intrinsic_debug_dir, f"debug_{os.path.basename(fname)}"),
                    vis,
                )
            print(f"  [OK]   {os.path.basename(fname)}")
        else:
            print(f"  [Skip] {os.path.basename(fname)} (corners not found)")

    if len(objpoints) < 3 or image_size is None:
        raise RuntimeError(
            f"Need at least 3 valid checkerboard views for calibration, found {len(objpoints)}."
        )

    n_ok = len(objpoints)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    # Two-stage coarse-to-fine fisheye calibration avoids high-order polynomial
    # divergence in cv2.fisheye.calibrate when initializing (K, k1..k4) jointly:
    #   Stage 1: solve (K, k1, k2) with k3 = k4 = 0.
    #   Stage 2: refine full (K, k1..k4) using Stage 1 as intrinsic guess.
    K_stage1 = np.zeros((3, 3), dtype=np.float64)
    D_stage1 = np.zeros((4, 1), dtype=np.float64)
    rvecs_1 = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
    tvecs_1 = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
    flags_1 = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
        + cv2.fisheye.CALIB_FIX_SKEW
        + cv2.fisheye.CALIB_FIX_K3
        + cv2.fisheye.CALIB_FIX_K4
    )
    rms_1, K_stage1, D_stage1, _, _ = cv2.fisheye.calibrate(
        objpoints, imgpoints, image_size, K_stage1, D_stage1, rvecs_1, tvecs_1, flags_1, criteria
    )

    K, D, rms, used_stage = K_stage1, D_stage1, float(rms_1), 1
    try:
        K_stage2 = K_stage1.copy()
        D_stage2 = D_stage1.copy()
        rvecs_2 = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
        tvecs_2 = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n_ok)]
        flags_2 = (
            cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
            + cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            + cv2.fisheye.CALIB_FIX_SKEW
        )
        rms_2, K_stage2, D_stage2, _, _ = cv2.fisheye.calibrate(
            objpoints, imgpoints, image_size, K_stage2, D_stage2, rvecs_2, tvecs_2, flags_2, criteria
        )
        # Accept higher-order k3/k4 only when they meaningfully reduce RMS (>= 1%)
        # to avoid overfitting peripheral polynomial terms that hurt ground-edge extrapolation.
        if np.isfinite(rms_2) and rms_2 < rms_1 * 0.99:
            K, D, rms, used_stage = K_stage2, D_stage2, float(rms_2), 2
    except cv2.error:
        pass

    aspect = float(K[0, 0] / K[1, 1]) if abs(K[1, 1]) > 1e-9 else float("nan")
    print("-" * 52)
    print(f"Intrinsic calibration complete ({n_ok}/{len(images)} views, stage {used_stage})")
    print(f"Stage-1 RMS (k1,k2): {rms_1:.6f} px | Selected RMS: {rms:.6f} px")
    print(f"Image size: {image_size[0]}x{image_size[1]} | fx/fy aspect ratio: {aspect:.4f}")
    if abs(aspect - 1.0) > 0.02:
        print(
            "Warning: fx/fy differs significantly from 1.0. Verify whether the "
            "camera sensor uses non-square pixels or an aspect-stretched projection."
        )
    print("K:\n" + np.array2string(K, precision=4, suppress_small=True))
    print("D:\n" + np.array2string(D, precision=6, suppress_small=True))
    print("-" * 52)

    save_intrinsics(
        npz_path=paths.intrinsic_params_npz,
        K=K,
        D=D,
        rms=float(rms),
        image_size=image_size,
        xml_path=paths.intrinsic_params_xml,
    )
    summary = {
        "rms_px": float(rms),
        "rms_stage1_px": float(rms_1),
        "stage_selected": used_stage,
        "num_images_total": len(images),
        "num_images_used": n_ok,
        "accepted_files": accepted,
        "image_size": list(image_size),
        "fx_fy_ratio": aspect,
        "K": K.tolist(),
        "D": D.tolist(),
    }
    save_json(os.path.join(paths.intrinsic_params_dir, "intrinsic_summary.json"), summary)
    print(f"Saved -> {paths.intrinsic_params_npz}")
    print(f"Saved -> {paths.intrinsic_params_xml}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate equidistant fisheye intrinsics.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument("--no-debug", action="store_true", help="Skip saving corner debug images")
    args = parser.parse_args(argv)
    calibrate_intrinsic(data_dir=args.data_dir, debug=not args.no_debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
