"""Evaluate intrinsic fisheye calibration via undistortion and plumb-line straightness."""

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
from svm.calibration import compute_plumbline_metrics, detect_chessboard_corners
from svm.io import ProjectPaths, load_intrinsics, save_json


def evaluate_intrinsic(
    data_dir: str | None = None,
    image_path: str | None = None,
    undistort_scale: float = 0.5,
) -> dict:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.intrinsic_debug_dir, exist_ok=True)

    K, D = load_intrinsics(paths.intrinsic_params_npz)

    if image_path is None:
        preferred = os.path.join(paths.intrinsic_images_dir, "intrinsic_calib_0.png")
        if os.path.exists(preferred):
            image_path = preferred
        else:
            candidates = sorted(glob.glob(os.path.join(paths.intrinsic_images_dir, "*.png")))
            if not candidates:
                raise FileNotFoundError(
                    f"No intrinsic images found in {paths.intrinsic_images_dir}"
                )
            image_path = candidates[0]

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    h, w = img.shape[:2]

    # Preserve calibrated fx/fy aspect ratio when building the undistorted pinhole K
    new_K = np.array(
        [
            [K[0, 0] * undistort_scale, 0.0, w / 2.0],
            [0.0, K[1, 1] * undistort_scale, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), new_K, (w, h), cv2.CV_16SC2
    )
    undistorted = cv2.remap(
        img, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    undist_path = os.path.join(paths.intrinsic_debug_dir, "test_undistort.png")
    cv2.imwrite(undist_path, undistorted)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pattern_w = config.INTRINSIC_CALIB_PATTERN_W
    pattern_h = config.INTRINSIC_CALIB_PATTERN_H
    ret, corners = detect_chessboard_corners(gray, (pattern_w, pattern_h))

    if not ret or corners is None:
        print("Warning: Could not detect checkerboard corners for plumb-line evaluation.")
        return {"image": image_path, "undistorted_path": undist_path, "corners_found": False}

    metrics = compute_plumbline_metrics(corners, pattern_w, pattern_h, K, D, new_K)
    grid = metrics["undistorted_grid"]

    print("\nPlumb-Line Curvature Metrics (Straightness):")
    print("-" * 50)
    print(f"Mean Error:     {metrics['mean_px']:.4f} px")
    print(f"Max Error:      {metrics['max_px']:.4f} px")
    print(f"Error Variance: {metrics['variance_px2']:.6f} px^2")
    print("-" * 50)

    vis = undistorted.copy()
    for i in range(pattern_h):
        cv2.line(
            vis,
            tuple(grid[i, 0].astype(int)),
            tuple(grid[i, pattern_w - 1].astype(int)),
            (0, 255, 0),
            1,
        )
        for j in range(pattern_w):
            cv2.circle(vis, tuple(grid[i, j].astype(int)), 3, (0, 0, 255), -1)
    for j in range(pattern_w):
        cv2.line(
            vis,
            tuple(grid[0, j].astype(int)),
            tuple(grid[pattern_h - 1, j].astype(int)),
            (0, 255, 0),
            1,
        )

    plumbline_path = os.path.join(paths.intrinsic_debug_dir, "test_plumbline.png")
    cv2.imwrite(plumbline_path, vis)

    report = {
        "image": image_path,
        "corners_found": True,
        "mean_px": metrics["mean_px"],
        "max_px": metrics["max_px"],
        "variance_px2": metrics["variance_px2"],
        "undistorted_path": undist_path,
        "plumbline_path": plumbline_path,
    }
    save_json(os.path.join(paths.intrinsic_debug_dir, "intrinsic_eval.json"), report)
    print(f"Saved -> {plumbline_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate intrinsic fisheye calibration.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument("--image", default=None, help="Target image path for plumb-line test")
    parser.add_argument("--scale", type=float, default=0.5, help="Undistorted focal scale")
    args = parser.parse_args(argv)
    evaluate_intrinsic(data_dir=args.data_dir, image_path=args.image, undistort_scale=args.scale)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
