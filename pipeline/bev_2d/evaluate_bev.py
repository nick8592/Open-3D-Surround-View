"""Evaluate photometric and structural alignment in BEV camera overlap regions.

Reports MAE, RMSE, P95, PSNR, SSIM (Wang et al., 2004), and Sobel gradient
correlation per corner pair, plus a warning if per-camera object visibility
differs (e.g. hidden calibration pads in synthetic renders).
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
from svm.geometry import make_bev_grid
from svm.io import ProjectPaths, load_extrinsic, load_intrinsics, save_json
from svm.metrics import compute_overlap_metrics
from svm.projection import project_world_to_camera

OVERLAP_PAIRS = (
    ("Cam_Front", "Cam_Left"),
    ("Cam_Front", "Cam_Right"),
    ("Cam_Back", "Cam_Left"),
    ("Cam_Back", "Cam_Right"),
)


def evaluate_bev(data_dir: str | None = None, prefer_eval_images: bool = True) -> dict:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.bev_debug_dir, exist_ok=True)

    K, D = load_intrinsics(paths.intrinsic_params_npz)
    images_dir = paths.resolve_stitch_images_dir(prefer_eval=prefer_eval_images)
    using_eval = images_dir == paths.extrinsic_eval_images_dir

    X, Y = make_bev_grid(config.BEV_WIDTH, config.BEV_HEIGHT, config.X_RANGE, config.Y_RANGE)
    Z = np.zeros_like(X)
    pts_3d = np.stack((X, Y, Z), axis=-1)

    camera_data = {}
    for cam in config.CAMERA_NAMES:
        ext_path = paths.extrinsic_npz(cam)
        img_path = os.path.join(images_dir, f"{cam}.png")
        if not os.path.exists(ext_path) or not os.path.exists(img_path):
            continue
        rvec, tvec = load_extrinsic(ext_path)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        map_x, map_y, valid_mask = project_world_to_camera(pts_3d, K, D, rvec, tvec, img_w, img_h)
        warped = cv2.remap(
            img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
        camera_data[cam] = {
            "gray": gray,
            "mask": valid_mask,
        }

    print("=" * 80)
    print(f"BEV Overlap Alignment Evaluation (source: {images_dir})")
    print("=" * 80)
    if not using_eval:
        print(
            "Note: Using standard extrinsic capture images. If per-camera pad "
            "visibility differs (see capture_extrinsic.py), overlap MAE will be "
            "inflated by missing-object mismatches rather than calibration error."
        )

    heat_map = np.zeros((config.BEV_HEIGHT, config.BEV_WIDTH), dtype=np.float32)
    total_overlap = np.zeros((config.BEV_HEIGHT, config.BEV_WIDTH), dtype=bool)
    pair_reports = {}
    all_maes = []
    all_ssims = []

    for cam_a, cam_b in OVERLAP_PAIRS:
        if cam_a not in camera_data or cam_b not in camera_data:
            continue
        a, b = camera_data[cam_a], camera_data[cam_b]
        overlap = a["mask"] & b["mask"]
        metrics = compute_overlap_metrics(a["gray"], b["gray"], overlap, erode_px=1)
        n_px = int(metrics["overlap_pixels"] or 0)
        if n_px == 0:
            print(f"  [{cam_a} | {cam_b}] No overlap detected")
            continue

        diff_map = np.zeros_like(heat_map)
        diff_map[overlap] = np.abs(a["gray"][overlap] - b["gray"][overlap])
        heat_map = np.maximum(heat_map, diff_map)
        total_overlap |= overlap

        mae = float(metrics["mae_255"])
        rmse = float(metrics["rmse_255"])
        p95 = float(metrics["p95_abs_diff"])
        psnr = metrics["psnr_db"]
        ssim_val = metrics["ssim"]
        grad_corr = metrics["gradient_corr"]

        all_maes.append(mae)
        if ssim_val is not None:
            all_ssims.append(float(ssim_val))
        pair_reports[f"{cam_a}__{cam_b}"] = metrics

        psnr_s = "  inf" if psnr is None else f"{psnr:5.2f}"
        ssim_s = "  n/a" if ssim_val is None else f"{ssim_val:.3f}"
        gc_s = "   n/a" if grad_corr is None else f"{grad_corr:+.3f}"
        print(
            f"  {cam_a: <9} | {cam_b: <9} ({n_px:>6} px) "
            f"MAE={mae:6.2f}  RMSE={rmse:6.2f}  P95={p95:6.2f}  "
            f"PSNR={psnr_s}dB  SSIM={ssim_s}  GradCorr={gc_s}"
        )

    overall_mae = float(np.mean(all_maes)) if all_maes else float("nan")
    overall_ssim = float(np.mean(all_ssims)) if all_ssims else float("nan")
    print("-" * 80)
    print(
        f"Overall mean MAE: {overall_mae:.2f}/255.0 | "
        f"mean SSIM: {overall_ssim:.4f}"
    )
    print("-" * 80)

    heat_color = cv2.applyColorMap(np.clip(heat_map, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_color[~total_overlap] = (0, 0, 0)
    heatmap_path = os.path.join(paths.bev_debug_dir, "evaluation_error_heatmap.png")
    cv2.imwrite(heatmap_path, heat_color)

    report = {
        "images_dir": images_dir,
        "using_eval_images": using_eval,
        "overall_mae_255": None if np.isnan(overall_mae) else overall_mae,
        "overall_ssim": None if np.isnan(overall_ssim) else overall_ssim,
        "pairs": pair_reports,
        "heatmap_path": heatmap_path,
    }
    report_path = os.path.join(paths.bev_debug_dir, "evaluation_metrics.json")
    save_json(report_path, report)
    print(f"Saved heatmap -> {heatmap_path}")
    print(f"Saved metrics -> {report_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate BEV photometric overlap alignment.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument(
        "--no-prefer-eval",
        action="store_true",
        help="Force using standard extrinsic/images even if images_eval/ exists",
    )
    args = parser.parse_args(argv)
    evaluate_bev(data_dir=args.data_dir, prefer_eval_images=not args.no_prefer_eval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
