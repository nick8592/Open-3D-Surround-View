"""Reproducible Blender-free research ablation suite for Open-3D-Surround-View.

Runs 4 controlled quantitative experiments with ground truth and exports JSON
metrics + publication-quality figures under ``docs/images/experiments/``:
  1. Extrinsic calibration noise ablation: SQPNP vs. SQPNP + fisheye TRF refinement.
  2. Photometric gain compensation ablation: None vs. Scalar vs. Per-channel BGR.
  3. Stitching blend strategy ablation: hard_seam vs. radial vs. seam_feather vs. multiband.
  4. 2D BEV (Z=0) vs. 3D Bowl parallax & vertical-object radial distortion analysis.
Also runs a full end-to-end synthetic calibration trial (intrinsic + extrinsic)
using the exact same pipeline code used for real/Blender captures.
"""

from __future__ import annotations

import os
import sys
import tempfile

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from pipeline.calibration.calibrate_extrinsic import calibrate_extrinsic
from pipeline.calibration.calibrate_intrinsic import calibrate_intrinsic
from pipeline.calibration.evaluate_extrinsic import evaluate_extrinsic
from pipeline.calibration.evaluate_intrinsic import evaluate_intrinsic
from svm.calibration import (
    camera_position_world,
    compute_reprojection_error,
    project_fisheye_equidistant_numpy,
    solve_camera_pose,
)
from svm.geometry import bowl_z, get_pad_3d_points, make_bev_grid, ray_surface_intersection
from svm.io import save_json
from svm.metrics import (
    blend_evaluation_region,
    compute_overlap_metrics,
    error_field_gradient,
    ghost_fraction,
    masked_mae,
    compute_seam_discontinuity,
    rotation_geodesic_error_deg,
    translation_error_m,
)
from svm.photometric import (
    apply_gain_compensation,
    blend_multiband,
    hard_seam_weights,
    solve_gain_compensation,
)
from svm.projection import build_camera_lut, normalize_lut_weights
from svm.synthetic import (
    default_parking_obstacles,
    default_surround_rig,
    generate_synthetic_dataset,
    render_fisheye_scene,
)

OUT_IMG_DIR = os.path.join(BASE_DIR, "docs", "images", "experiments")
OUT_JSON_PATH = os.path.join(BASE_DIR, "experiments", "results.json")

OVERLAP_PAIRS = (
    ("Cam_Front", "Cam_Left"),
    ("Cam_Front", "Cam_Right"),
    ("Cam_Back", "Cam_Left"),
    ("Cam_Back", "Cam_Right"),
)


def _mean_std_ci(values) -> dict:
    """Mean, sample std and normal-approximation 95% CI of the mean."""
    v = np.asarray(values, dtype=np.float64)
    n = int(v.size)
    if n == 0:
        return {"mean": None, "std": None, "ci95": None, "n": 0}
    std = float(v.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * std / np.sqrt(n) if n > 1 else 0.0
    return {"mean": float(v.mean()), "std": std, "ci95": [float(v.mean() - half), float(v.mean() + half)], "n": n}


def _paired_test(baseline, treatment) -> dict:
    """Paired difference (treatment - baseline) with 95% CI and Wilcoxon signed-rank p-value."""
    from scipy.stats import wilcoxon

    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(treatment, dtype=np.float64)
    diff = b - a
    out = {"mean_diff": _mean_std_ci(diff), "wilcoxon_p": None}
    # Skip the test when differences are numerical noise (e.g. sigma = 0)
    if diff.size >= 6 and float(np.max(np.abs(diff))) > 1e-3:  # < 1 um or 0.001 deg
        out["wilcoxon_p"] = float(wilcoxon(b, a).pvalue)
    return out


def _environment() -> dict:
    import platform

    import scipy

    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "seeds": {"exp1_dataset": 42, "exp1b_noise": 123},
    }


def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def experiment_1_end_to_end_synthetic_calibration() -> dict:
    """Validate intrinsic + extrinsic calibration end-to-end against exact GT."""
    print("[Exp 1/4] End-to-end Blender-free synthetic calibration...")
    with tempfile.TemporaryDirectory(prefix="svm_e2e_") as tmp:
        gt = generate_synthetic_dataset(
            data_dir=tmp,
            img_w=960,
            img_h=720,
            pad_centers=config.CALIB_PAD_CENTER,
            intr_pattern_w=config.INTRINSIC_CALIB_PATTERN_W,
            intr_pattern_h=config.INTRINSIC_CALIB_PATTERN_H,
            intr_square_size=config.INTRINSIC_CALIB_SQUARE_SIZE,
            extr_pattern_w=config.EXTRINSIC_CALIB_PATTERN_W,
            extr_pattern_h=config.EXTRINSIC_CALIB_PATTERN_H,
            extr_square_size=config.EXTRINSIC_CALIB_SQUARE_SIZE,
            noise_std=0.0,
            include_obstacles=False,
            seed=42,
        )
        intr = calibrate_intrinsic(data_dir=tmp, debug=False)
        intr_eval = evaluate_intrinsic(data_dir=tmp)
        extr = calibrate_extrinsic(data_dir=tmp, debug=False, refine=True)
        extr_eval = evaluate_extrinsic(data_dir=tmp)

        K_gt = np.asarray(gt["K"], dtype=np.float64)
        K_est = np.asarray(intr["K"], dtype=np.float64)
        fx_err_pct = float(abs(K_est[0, 0] - K_gt[0, 0]) / K_gt[0, 0] * 100.0)
        fy_err_pct = float(abs(K_est[1, 1] - K_gt[1, 1]) / K_gt[1, 1] * 100.0)

        cam_errors = {}
        for cam in config.CAMERA_NAMES:
            r_gt = np.asarray(gt["extrinsics"][cam]["rvec"], dtype=np.float64)
            t_gt = np.asarray(gt["extrinsics"][cam]["tvec"], dtype=np.float64)
            r_est = np.asarray(extr[cam]["rvec"], dtype=np.float64)
            t_est = np.asarray(extr[cam]["tvec"], dtype=np.float64)
            cam_errors[cam] = {
                "translation_err_mm": translation_error_m(r_est, t_est, r_gt, t_gt) * 1000.0,
                "rotation_err_deg": rotation_geodesic_error_deg(r_est, r_gt),
                "reproj_mean_px": extr_eval[cam].get("mean_px"),
            }
            print(
                f"  {cam}: trans_err={cam_errors[cam]['translation_err_mm']:.2f} mm, "
                f"rot_err={cam_errors[cam]['rotation_err_deg']:.4f} deg, "
                f"reproj={cam_errors[cam]['reproj_mean_px']:.4f} px"
            )

        return {
            "image_size": gt["image_size"],
            "intrinsic_views_used": intr["num_images_used"],
            "intrinsic_rms_px": intr["rms_px"],
            "intrinsic_stage_selected": intr.get("stage_selected"),
            "intrinsic_rms_stage1_px": intr.get("rms_stage1_px"),
            "note": (
                "Noise-free synthetic data rendered with the same equidistant model the solver "
                "fits: this checks pipeline self-consistency, not real-lens accuracy."
            ),
            "fx_err_pct": fx_err_pct,
            "fy_err_pct": fy_err_pct,
            "plumbline_mean_px": intr_eval.get("mean_px"),
            "plumbline_max_px": intr_eval.get("max_px"),
            "extrinsic_errors": cam_errors,
        }


def experiment_1b_noise_ablation() -> dict:
    """Monte Carlo comparison: SQPNP vs. SQPNP + fisheye image-plane TRF refinement."""
    print("[Exp 1b/4] Extrinsic corner-noise ablation (SQPNP vs. Refined)...")
    K, D, extrinsics = default_surround_rig(img_w=1280, img_h=960)
    # Increase radial distortion slightly so peripheral pinhole-vs-fisheye difference is clear
    D_strong = np.array([[0.06], [-0.04], [0.012], [-0.002]], dtype=np.float64)
    # Evaluate across all 4 cameras with 30 random trials per noise level
    noise_levels = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    n_trials = 30
    rng = np.random.default_rng(123)

    summary = {"noise_levels_px": noise_levels, "sqpnp": {}, "refined": {}}
    sq_trans, sq_rot, sq_rep = [], [], []
    rf_trans, rf_rot, rf_rep = [], [], []
    stats_per_level = []

    for sigma in noise_levels:
        t_sq, r_sq, e_sq = [], [], []
        t_rf, r_rf, e_rf = [], [], []
        for _ in range(n_trials):
            for cam, (r_gt, t_gt) in extrinsics.items():
                cx, cy = config.CALIB_PAD_CENTER[cam]
                obj_pts, _ = get_pad_3d_points(
                    cx,
                    cy,
                    cam,
                    config.EXTRINSIC_CALIB_PATTERN_W,
                    config.EXTRINSIC_CALIB_PATTERN_H,
                    config.EXTRINSIC_CALIB_SQUARE_SIZE,
                )
                proj = project_fisheye_equidistant_numpy(obj_pts, r_gt, t_gt, K, D_strong)
                noisy = proj + rng.normal(0.0, sigma, size=proj.shape)

                res_sq = solve_camera_pose(obj_pts, noisy, K, D_strong, refine=False)
                res_rf = solve_camera_pose(obj_pts, noisy, K, D_strong, refine=True, refine_loss="linear")
                if res_sq is None or res_rf is None:
                    continue

                t_sq.append(translation_error_m(res_sq[0], res_sq[1], r_gt, t_gt) * 1000.0)
                r_sq.append(rotation_geodesic_error_deg(res_sq[0], r_gt))
                e_sq.append(compute_reprojection_error(obj_pts, noisy, res_sq[0], res_sq[1], K, D_strong)["mean_px"])

                t_rf.append(translation_error_m(res_rf[0], res_rf[1], r_gt, t_gt) * 1000.0)
                r_rf.append(rotation_geodesic_error_deg(res_rf[0], r_gt))
                e_rf.append(compute_reprojection_error(obj_pts, noisy, res_rf[0], res_rf[1], K, D_strong)["mean_px"])

        sq_trans.append(float(np.mean(t_sq)))
        sq_rot.append(float(np.mean(r_sq)))
        sq_rep.append(float(np.mean(e_sq)))
        rf_trans.append(float(np.mean(t_rf)))
        rf_rot.append(float(np.mean(r_rf)))
        rf_rep.append(float(np.mean(e_rf)))
        stats_per_level.append(
            {
                "sigma_px": sigma,
                "n": len(t_sq),
                "trans_mm": {"sqpnp": _mean_std_ci(t_sq), "refined": _mean_std_ci(t_rf),
                             "paired": _paired_test(t_sq, t_rf)},
                "rot_deg": {"sqpnp": _mean_std_ci(r_sq), "refined": _mean_std_ci(r_rf),
                            "paired": _paired_test(r_sq, r_rf)},
            }
        )
        print(
            f"  sigma={sigma:.2f}px | SQPNP: {sq_trans[-1]:.2f}mm / {sq_rot[-1]:.3f}° / {sq_rep[-1]:.3f}px"
            f" | Refined: {rf_trans[-1]:.2f}mm / {rf_rot[-1]:.3f}° / {rf_rep[-1]:.3f}px"
            f" | trans p={stats_per_level[-1]['trans_mm']['paired']['wilcoxon_p']}"
        )

    summary["sqpnp"] = {"trans_mm": sq_trans, "rot_deg": sq_rot, "reproj_px": sq_rep}
    summary["refined"] = {"trans_mm": rf_trans, "rot_deg": rf_rot, "reproj_px": rf_rep}
    summary["stats_per_level"] = stats_per_level
    summary["note"] = (
        "Reprojection error is the quantity the TRF refinement minimises, so its decrease "
        "is expected by construction; translation/rotation errors vs. ground truth are the "
        "informative comparison. Each trial-camera pair is one paired sample."
    )
    summary["trials_per_camera_per_level"] = n_trials

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax, y_sq, y_rf, ylabel, title in (
        (axes[0], sq_trans, rf_trans, "Translation Error (mm)", "Camera Center Error"),
        (axes[1], sq_rot, rf_rot, "Geodesic Rotation Error (deg)", "Orientation Error on SO(3)"),
        (axes[2], sq_rep, rf_rep, "Mean Reprojection Error (px)", "Fisheye Image Residual"),
    ):
        ax.plot(noise_levels, y_sq, "o-", linewidth=2, label="SQPNP (undistorted)")
        ax.plot(noise_levels, y_rf, "s--", linewidth=2, label="SQPNP + Fisheye TRF")
        ax.set_xlabel("Corner Detection Noise σ (px)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=True)

    fig.suptitle(
        "Extrinsic Calibration Noise Sensitivity (30 Trials × 4 Cameras, Strong Equidistant Distortion)",
        y=1.02,
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(os.path.join(OUT_IMG_DIR, "noise_ablation.png"))
    plt.close(fig)
    return summary


def _render_synthetic_warps(
    img_w: int = 960,
    img_h: int = 720,
    bev_size: int = 600,
    exposure_scales: dict | None = None,
    color_gains: dict | None = None,
    include_obstacles: bool = False,
):
    K, D, extrinsics = default_surround_rig(img_w=img_w, img_h=img_h)
    cyls, boxes = default_parking_obstacles() if include_obstacles else ([], [])
    X, Y = make_bev_grid(bev_size, bev_size, config.X_RANGE, config.Y_RANGE)
    pts_flat = np.stack((X, Y, np.zeros_like(X)), axis=-1)

    raw_luts = {}
    warped = {}
    valid_masks = {}
    for cam in config.CAMERA_NAMES:
        rvec, tvec = extrinsics[cam]
        exp = exposure_scales.get(cam, 1.0) if exposure_scales else 1.0
        cg = color_gains.get(cam, (1.0, 1.0, 1.0)) if color_gains else (1.0, 1.0, 1.0)
        img = render_fisheye_scene(
            K,
            D,
            rvec,
            tvec,
            img_w,
            img_h,
            pads=(),
            cylinders=cyls,
            boxes=boxes,
            show_metric_grid=True,
            show_parking_lines=True,
            exposure_scale=exp,
            color_gains_bgr=cg,
        )
        lut = build_camera_lut(
            pts_flat,
            K,
            D,
            rvec,
            tvec,
            img_w,
            img_h,
            cam_name=cam,
            mask_radius_scale=config.MASK_RADIUS_SCALE,
            mask_mode="elliptical",
            blend_mode="radial",
        )
        w_img = cv2.remap(
            img, lut["map_x"], lut["map_y"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        raw_luts[cam] = lut
        warped[cam] = w_img
        valid_masks[cam] = lut["valid_mask"]
    return K, D, extrinsics, raw_luts, warped, valid_masks, X, Y


def _eval_overlap_summary(warped: dict, masks: dict) -> dict:
    maes, rmses, psnrs, ssims, gcorrs = [], [], [], [], []
    for a, b in OVERLAP_PAIRS:
        ov = masks[a] & masks[b]
        m = compute_overlap_metrics(warped[a], warped[b], ov, erode_px=2)
        if m["mae_255"] is not None:
            maes.append(m["mae_255"])
            rmses.append(m["rmse_255"])
            if m["psnr_db"] is not None:
                psnrs.append(m["psnr_db"])
            if m["ssim"] is not None:
                ssims.append(m["ssim"])
            if m["gradient_corr"] is not None:
                gcorrs.append(m["gradient_corr"])
    return {
        "mae_255": float(np.mean(maes)),
        "rmse_255": float(np.mean(rmses)),
        "psnr_db": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "gradient_corr": float(np.mean(gcorrs)),
    }


def _compose_weighted(warped: dict, norm_weights: dict) -> np.ndarray:
    h, w = next(iter(warped.values())).shape[:2]
    acc = np.zeros((h, w, 3), dtype=np.float32)
    for cam, wt in norm_weights.items():
        acc += warped[cam].astype(np.float32) * wt[..., np.newaxis]
    return np.clip(np.rint(acc), 0.0, 255.0).astype(np.uint8)


def experiment_2_gain_compensation() -> dict:
    """Compare None vs. Scalar Gain vs. Per-channel BGR Gain under drift."""
    print("[Exp 2/4] Photometric gain compensation ablation...")
    exposures = {"Cam_Front": 1.00, "Cam_Left": 1.32, "Cam_Back": 0.74, "Cam_Right": 1.15}
    color_gains = {
        "Cam_Front": (1.00, 1.00, 1.00),
        "Cam_Left": (0.88, 1.02, 1.12),
        "Cam_Back": (1.10, 0.98, 0.88),
        "Cam_Right": (0.94, 1.05, 1.04),
    }
    _, _, _, raw_luts, warped_raw, valid_masks, _, _ = _render_synthetic_warps(
        exposure_scales=exposures, color_gains=color_gains, include_obstacles=False
    )
    norm_luts = normalize_lut_weights(raw_luts)
    norm_w = {c: d["weight"] for c, d in norm_luts.items()}

    gains_scalar = solve_gain_compensation(warped_raw, valid_masks, per_channel=False)
    warped_scalar = {c: apply_gain_compensation(warped_raw[c], gains_scalar[c]) for c in config.CAMERA_NAMES}

    gains_ch = solve_gain_compensation(warped_raw, valid_masks, per_channel=True)
    warped_ch = {c: apply_gain_compensation(warped_raw[c], gains_ch[c]) for c in config.CAMERA_NAMES}

    # Hard-seam visualization makes exposure/WB mismatches dramatically visible
    hard_w = hard_seam_weights({c: d["weight"] for c, d in raw_luts.items()}, cameras=config.CAMERA_NAMES)

    results = {}
    stitched_views = {}
    for label, w_imgs in (
        ("No Compensation", warped_raw),
        ("Scalar Luminance Gain", warped_scalar),
        ("Per-Channel BGR Gain", warped_ch),
    ):
        ov = _eval_overlap_summary(w_imgs, valid_masks)
        stitched_hard = _compose_weighted(w_imgs, hard_w)
        stitched_rad = _compose_weighted(w_imgs, norm_w)
        seam_hard = compute_seam_discontinuity(stitched_hard, hard_w, cameras=config.CAMERA_NAMES)
        results[label] = {
            "overlap": ov,
            "hard_seam_ratio": seam_hard["seam_to_interior_ratio"],
        }
        stitched_views[label] = (stitched_hard, stitched_rad)
        print(
            f"  {label:24s}: MAE={ov['mae_255']:5.2f}  PSNR={ov['psnr_db']:5.2f}dB  "
            f"SSIM={ov['ssim']:.4f}  SeamRatio={seam_hard['seam_to_interior_ratio']:.2f}x"
        )

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    plt.subplots_adjust(wspace=0.18, hspace=0.22)
    for col, label in enumerate(("No Compensation", "Scalar Luminance Gain", "Per-Channel BGR Gain")):
        m = results[label]["overlap"]
        axes[0, col].imshow(cv2.cvtColor(stitched_views[label][0], cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(
            f"{label}\nHard Seam | MAE={m['mae_255']:.2f}, {m['psnr_db']:.1f} dB"
        )
        axes[0, col].axis("off")

        axes[1, col].imshow(cv2.cvtColor(stitched_views[label][1], cv2.COLOR_BGR2RGB))
        axes[1, col].set_title(f"{label}\nRadial Blend | SSIM={m['ssim']:.4f}")
        axes[1, col].axis("off")

    fig.suptitle(
        "Photometric Gain & White-Balance Compensation (Exposure: 0.74×–1.32× + BGR Drift)",
        y=0.99,
        fontsize=12,
        fontweight="bold",
    )
    plt.savefig(os.path.join(OUT_IMG_DIR, "gain_ablation.png"))
    plt.close(fig)
    return {
        "exposures": exposures,
        "color_gains_bgr": {k: list(v) for k, v in color_gains.items()},
        "methods": results,
    }


def experiment_3_blending_comparison() -> dict:
    """Blending trade-off on a FIXED evaluation region: seam visibility vs. ghosting.

    Two controlled scenes are rendered from the same rig:
      * photometric scene: ground only, per-camera exposure drift. The reference
        is the same ground rendered with unit exposure (all views agree there).
        Seam visibility = gradient of the photometric ERROR field (content
        cancels, so blur is not rewarded); fidelity = MAE vs. reference.
      * geometric scene: 1.5 m bollards + parked boxes, no exposure drift.
        Ghosting = fraction of view-disagreement pixels whose output colour
        matches none of the contributing views.
    All metrics use one region (pixels seen by >= 2 cameras, eroded 2 px) that is
    identical for every method.
    """
    print("[Exp 3/4] Blending trade-off (fixed region: seam visibility vs. ghosting)...")
    exposures = {"Cam_Front": 1.00, "Cam_Left": 1.22, "Cam_Back": 0.85, "Cam_Right": 1.12}
    K, D, extrinsics, raw_luts, warped_pho, valid_masks, X, Y = _render_synthetic_warps(
        exposure_scales=exposures, include_obstacles=False
    )
    _, _, _, _, warped_ref, _, _, _ = _render_synthetic_warps(include_obstacles=False)
    _, _, _, _, warped_geo, _, _, _ = _render_synthetic_warps(include_obstacles=True)

    raw_w = {c: d["weight"] for c, d in raw_luts.items()}
    pts_flat = np.stack((X, Y, np.zeros_like(X)), axis=-1)
    region = blend_evaluation_region(valid_masks, erode_px=2)

    rad_w = {c: d["weight"] for c, d in normalize_lut_weights(raw_luts).items()}
    reference = _compose_weighted(warped_ref, rad_w)
    hard_w = hard_seam_weights(raw_w, cameras=config.CAMERA_NAMES)

    def _seam_feather_weights(seam_angle_deg: float) -> dict:
        sf_raw = {}
        for cam in config.CAMERA_NAMES:
            rvec, tvec = extrinsics[cam]
            sf_raw[cam] = build_camera_lut(
                pts_flat, K, D, rvec, tvec, 960, 720, cam_name=cam,
                blend_mode="seam_feather", seam_feather_deg=12.0, seam_angle_deg=seam_angle_deg,
            )
        return {c: d["weight"] for c, d in normalize_lut_weights(sf_raw).items()}

    sf45_w = _seam_feather_weights(45.0)
    sfcar_w = _seam_feather_weights(config.SEAM_ANGLE_DEG)

    methods = {
        "hard_seam": lambda w: _compose_weighted(w, hard_w),
        "radial": lambda w: _compose_weighted(w, rad_w),
        "seam_feather_45deg": lambda w: _compose_weighted(w, sf45_w),
        "seam_feather_car_corner": lambda w: _compose_weighted(w, sfcar_w),
        "multiband": lambda w: blend_multiband(
            w, raw_w, cameras=config.CAMERA_NAMES, levels=5, valid_masks=valid_masks
        ),
    }

    metrics = {}
    outputs = {}
    for name, fn in methods.items():
        out_pho = fn(warped_pho)
        out_geo = fn(warped_geo)
        outputs[name] = (out_pho, out_geo)
        seam = error_field_gradient(out_pho, reference, region, sigma_px=3.0)
        ghost = ghost_fraction(out_geo, warped_geo, valid_masks, region, disagree_tau=30.0)
        metrics[name] = {
            "error_grad_mean": seam["mean"],
            "error_grad_p99": seam["p99"],
            "photometric_mae_vs_ref": masked_mae(out_pho, reference, region),
            "ghost_fraction": ghost["ghost_fraction"],
            "disagree_pixels": ghost["disagree_pixels"],
            "region_pixels": int(np.count_nonzero(region)),
        }
        print(
            f"  {name:24s}: errGrad mean={seam['mean']:.3f} p99={seam['p99']:.3f}  "
            f"MAE={metrics[name]['photometric_mae_vs_ref']:.2f}  "
            f"ghost={ghost['ghost_fraction']:.3f} ({ghost['ghost_pixels']}/{ghost['disagree_pixels']})"
        )

    titles = {
        "hard_seam": "Hard Seam",
        "radial": "Radial (1 − r²)",
        "seam_feather_45deg": "Seam Feather\n45° (v0.2)",
        "seam_feather_car_corner": f"Seam Feather\n{config.SEAM_ANGLE_DEG:.1f}° (car corners)",
        "multiband": "Multi-Band\n(5 levels)",
    }
    fig, axes = plt.subplots(2, len(methods), figsize=(3.2 * len(methods), 7.0))
    for col, name in enumerate(methods):
        m = metrics[name]
        axes[0, col].imshow(cv2.cvtColor(outputs[name][0], cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"{titles[name]}\nerr-grad p99={m['error_grad_p99']:.2f}", fontsize=9)
        axes[0, col].axis("off")
        axes[1, col].imshow(cv2.cvtColor(outputs[name][1][0:230, 0:230], cv2.COLOR_BGR2RGB))
        axes[1, col].set_title(f"Front-left bollard\nghost={m['ghost_fraction']:.2f}", fontsize=9)
        axes[1, col].axis("off")
    fig.suptitle(
        "Blending trade-off on a fixed region — top: exposure drift (seam visibility), "
        "bottom: 3D obstacles (ghosting)",
        y=0.99, fontsize=11, fontweight="bold",
    )
    plt.savefig(os.path.join(OUT_IMG_DIR, "blending_comparison.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name in methods:
        m = metrics[name]
        ax.scatter(m["error_grad_p99"], m["ghost_fraction"], s=60)
        ax.annotate(titles[name].replace("\n", " "), (m["error_grad_p99"], m["ghost_fraction"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("Seam visibility: p99 |∇(G∗E)| (intensity/255 per px) ↓")
    ax.set_ylabel("Ghost fraction among disagreeing pixels ↓")
    ax.set_title("No method wins both axes")
    plt.savefig(os.path.join(OUT_IMG_DIR, "blending_tradeoff.png"))
    plt.close(fig)

    return {
        "exposures": exposures,
        "region": "pixels valid in >= 2 cameras, eroded 2 px (identical for all methods)",
        "seam_metric": "error-field gradient, Gaussian sigma = 3 px, vs. unit-exposure reference",
        "ghost_metric": "disagree_tau = 30/255; ghost if output differs from every valid view by > 15",
        "methods": metrics,
    }


def experiment_4_bev_vs_bowl_parallax() -> dict:
    """Ray-traced parallax of vertical poles on the flat BEV plane vs. the CONFIGURED bowl.

    For a pole of height h standing at distance d from the vehicle centre on a
    camera's outward axis, the pole top P is rendered where the camera ray
    through P meets the projection surface. We report the horizontal
    signed radial displacement for z = 0 and for ``config``'s bowl_z,
    using exact ray-surface intersection. Poles whose rays land inside the flat
    floor get identical results on both surfaces by construction.
    """
    print("[Exp 4/4] 2D BEV vs. configured 3D bowl parallax (ray-traced)...")
    img_w, img_h, tex_size = 960, 720, 600
    K, D, extrinsics = default_surround_rig(img_w=img_w, img_h=img_h)
    cyls, boxes = default_parking_obstacles()
    raw_imgs = {
        cam: render_fisheye_scene(
            K, D, extrinsics[cam][0], extrinsics[cam][1], img_w, img_h,
            pads=(), cylinders=cyls, boxes=boxes, show_metric_grid=True, show_parking_lines=True,
        )
        for cam in config.CAMERA_NAMES
    }

    def _bowl(x, y):
        return bowl_z(x, y, config.BOWL_FLAT_RECT_X, config.BOWL_FLAT_RECT_Y,
                      config.BOWL_FLAT_MARGIN, config.BOWL_STEEPNESS)

    def _flat(x, y):
        return np.zeros_like(np.asarray(x, dtype=np.float64))

    def _stitch_surface(x_range, y_range, surface) -> tuple:
        X, Y = make_bev_grid(tex_size, tex_size, x_range, y_range)
        pts = np.stack((X, Y, surface(X, Y)), axis=-1)
        luts, warped = {}, {}
        for cam in config.CAMERA_NAMES:
            rvec, tvec = extrinsics[cam]
            lut = build_camera_lut(pts, K, D, rvec, tvec, img_w, img_h, cam_name=cam, blend_mode="radial")
            warped[cam] = cv2.remap(raw_imgs[cam], lut["map_x"], lut["map_y"], cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT)
            luts[cam] = lut
        norm = normalize_lut_weights(luts)
        return _compose_weighted(warped, {c: d["weight"] for c, d in norm.items()}), X, Y

    bev_img, _, _ = _stitch_surface(config.X_RANGE, config.Y_RANGE, _flat)
    bowl_tex, Xb, Yb = _stitch_surface(config.BOWL_X_RANGE, config.BOWL_Y_RANGE, _bowl)

    setups = {
        "Cam_Front": {"axis": np.array([1.0, 0.0]), "d": np.linspace(3.0, 9.0, 61)},
        "Cam_Left": {"axis": np.array([0.0, 1.0]), "d": np.linspace(1.5, 9.0, 76)},
    }
    heights = (0.0, 0.5, 1.0)
    curves = {}
    samples = {}
    for cam, s in setups.items():
        C = camera_position_world(*extrinsics[cam])
        curves[cam] = {"d": s["d"].tolist(), "camera_height_m": float(C[2])}
        for h in heights:
            flat_disp, bowl_disp = [], []
            for d in s["d"]:
                base = d * s["axis"]
                P = np.array([base[0], base[1], h])
                out = []
                # Flat plane is unbounded; the bowl is clipped to the rendered mesh.
                for surf, rmax in ((_flat, None), (_bowl, config.BOWL_MAX_RADIUS)):
                    hit = ray_surface_intersection(C, P - C, surf, t_max=500.0, max_radius=rmax)
                    # Signed radial displacement along the outward axis:
                    # > 0 pushed away from the car, < 0 pulled toward it.
                    out.append(None if hit is None else float(np.dot(hit[:2] - base, s["axis"])))
                flat_disp.append(out[0])
                bowl_disp.append(out[1])
            curves[cam][f"h{h}"] = {"flat_m": flat_disp, "bowl_m": bowl_disp}
            for d_q in (4.0, 6.0, 8.0):
                i = int(np.argmin(np.abs(s["d"] - d_q)))
                f_v, b_v = flat_disp[i], bowl_disp[i]
                samples[f"{cam}_h{h}_d{d_q:.0f}"] = {
                    "flat_m": f_v,
                    "bowl_m": b_v,
                    "abs_reduction_pct": (None if (f_v is None or b_v is None or abs(f_v) < 1e-6)
                                          else float((1.0 - abs(b_v) / abs(f_v)) * 100.0)),
                }
                print(f"  {cam} h={h} d={d_q}: flat={f_v} bowl={b_v}")

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.4))
    axes[0].imshow(cv2.cvtColor(bev_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title("2D BEV (Z = 0), ±5 m")
    axes[0].axis("off")
    bowl_vis = bowl_tex.copy()
    bowl_vis[np.hypot(Xb, Yb) > config.BOWL_CLIP_RADIUS] = (20, 20, 26)
    axes[1].imshow(cv2.cvtColor(bowl_vis, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"3D bowl texture (top-down), ±{config.BOWL_X_RANGE[1]:.0f} m")
    axes[1].axis("off")
    for ax, cam in zip(axes[2:], setups):
        dd = np.asarray(curves[cam]["d"])
        for h, color in zip(heights, ("tab:green", "tab:blue", "tab:orange")):
            fl = np.array([np.nan if v is None else v for v in curves[cam][f"h{h}"]["flat_m"]])
            bw = np.array([np.nan if v is None else v for v in curves[cam][f"h{h}"]["bowl_m"]])
            ax.plot(dd, fl, color=color, linewidth=2, label=f"flat, h={h} m")
            ax.plot(dd, bw, color=color, linewidth=2, linestyle="--", label=f"bowl, h={h} m")
        flat_edge = (config.BOWL_FLAT_RECT_X if cam == "Cam_Front" else config.BOWL_FLAT_RECT_Y) + config.BOWL_FLAT_MARGIN
        ax.axvline(flat_edge, color="gray", linestyle=":", label="bowl wall starts")
        ax.set_xlabel("Pole distance from vehicle centre d (m)")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_ylabel("Signed radial displacement (m)")
        ax.set_ylim(-4, 10)
        ax.set_title(f"{cam} (camera h = {curves[cam]['camera_height_m']:.2f} m)")
        ax.legend(fontsize=7, frameon=True)
    fig.suptitle(
        "Ray-traced parallax vs. the configured bowl — h=0 is a ground point; missing = ray never meets the surface",
        y=1.02, fontsize=12, fontweight="bold",
    )
    plt.savefig(os.path.join(OUT_IMG_DIR, "bev_vs_bowl_parallax.png"))
    plt.close(fig)

    return {
        "method": (
            "exact ray-surface intersection with config bowl_z; signed radial displacement "
            "= (hit_xy - pole_base_xy) . outward_axis; None = ray never meets the surface "
            "(e.g. object top above the camera on the flat plane, or beyond the bowl rim)"
        ),
        "bowl": {
            "flat_rect_x": config.BOWL_FLAT_RECT_X,
            "flat_rect_y": config.BOWL_FLAT_RECT_Y,
            "flat_margin": config.BOWL_FLAT_MARGIN,
            "steepness": config.BOWL_STEEPNESS,
            "max_radius": config.BOWL_MAX_RADIUS,
        },
        "samples": samples,
        "curves": curves,
    }


def main() -> int:
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    _setup_matplotlib()

    results = {
        "environment": _environment(),
        "exp1_end_to_end_synthetic": experiment_1_end_to_end_synthetic_calibration(),
        "exp1b_noise_ablation": experiment_1b_noise_ablation(),
        "exp2_gain_compensation": experiment_2_gain_compensation(),
        "exp3_blending_comparison": experiment_3_blending_comparison(),
        "exp4_bev_vs_bowl_parallax": experiment_4_bev_vs_bowl_parallax(),
    }
    save_json(OUT_JSON_PATH, results)
    print(f"\nAll experiments complete!\n  JSON:    {OUT_JSON_PATH}\n  Figures: {OUT_IMG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
