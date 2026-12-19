"""Extrinsic calibration for the 4 surround fisheye cameras using ground pads."""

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
from svm.calibration import (
    camera_position_world,
    detect_chessboard_corners,
    pose_to_vehicle_euler,
    solve_camera_pose,
)
from svm.geometry import get_pad_3d_points
from svm.io import (
    ProjectPaths,
    load_intrinsics,
    save_extrinsic,
    save_extrinsics_all,
    save_json,
)


def calibrate_extrinsic(
    data_dir: str | None = None,
    debug: bool = True,
    refine: bool = False,
) -> dict:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.extrinsic_params_dir, exist_ok=True)
    if debug:
        os.makedirs(paths.extrinsic_debug_dir, exist_ok=True)

    K, D = load_intrinsics(paths.intrinsic_params_npz)
    solved = {}
    summary = {}

    for cam, pad_center in config.CALIB_PAD_CENTER.items():
        print(f"Solving extrinsic for {cam}...")
        img_path = os.path.join(paths.extrinsic_images_dir, f"{cam}.png")
        if not os.path.exists(img_path):
            print(f"  [Skip] Missing image: {img_path}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"  [Skip] Failed to read image: {img_path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        obj_pts, pattern_size = get_pad_3d_points(
            pad_center[0],
            pad_center[1],
            cam,
            pattern_w=config.EXTRINSIC_CALIB_PATTERN_W,
            pattern_h=config.EXTRINSIC_CALIB_PATTERN_H,
            square_size=config.EXTRINSIC_CALIB_SQUARE_SIZE,
        )

        ret, corners = detect_chessboard_corners(gray, pattern_size)
        if not ret or corners is None:
            print(f"  [Fail] {cam}: chessboard corners not found")
            continue

        pose = solve_camera_pose(obj_pts, corners, K, D, refine=refine)
        if pose is None:
            print(f"  [Fail] {cam}: solvePnP failed")
            continue

        rvec, tvec, ordered_corners, was_reversed = pose
        pos = camera_position_world(rvec, tvec)
        yaw, pitch, roll = pose_to_vehicle_euler(rvec)

        solved[cam] = (rvec, tvec)
        save_extrinsic(
            npz_path=paths.extrinsic_npz(cam),
            rvec=rvec,
            tvec=tvec,
            xml_path=paths.extrinsic_xml(cam),
        )

        summary[cam] = {
            "position_m": [float(pos[0]), float(pos[1]), float(pos[2])],
            "euler_zyx_deg": {"yaw": yaw, "pitch": pitch, "roll": roll},
            "corners_reversed": was_reversed,
            "refined_fisheye": refine,
            "rvec": rvec.ravel().tolist(),
            "tvec": tvec.ravel().tolist(),
        }

        print(
            f"  [OK] {cam} (reversed={was_reversed}): "
            f"Pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m | "
            f"Yaw={yaw:.1f}°, Pitch={pitch:.1f}°, Roll={roll:.1f}°"
        )

        if debug:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, pattern_size, ordered_corners, True)
            first_pt = ordered_corners[0, 0]
            cv2.circle(vis, (int(first_pt[0]), int(first_pt[1])), 15, (0, 0, 255), -1)
            cv2.imwrite(os.path.join(paths.extrinsic_debug_dir, f"debug_{cam}.png"), vis)

    if not solved:
        raise RuntimeError("No camera extrinsics could be solved.")

    save_extrinsics_all(paths.extrinsics_all_npz, solved)
    save_json(os.path.join(paths.extrinsic_params_dir, "extrinsics_summary.json"), summary)
    print(f"\nSaved {len(solved)} camera extrinsics -> {paths.extrinsic_params_dir}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate surround-view camera extrinsics.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument("--no-debug", action="store_true", help="Skip saving debug corner images")
    parser.add_argument(
        "--refine",
        action="store_true",
        help="Run robust non-linear least-squares refinement directly on the fisheye image plane",
    )
    args = parser.parse_args(argv)
    calibrate_extrinsic(data_dir=args.data_dir, debug=not args.no_debug, refine=args.refine)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
