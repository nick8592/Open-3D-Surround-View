"""Quantitative evaluation metrics for camera calibration, stitching, and parity.

Provides shared, dependency-light metrics (no scikit-image required):
- SE(3) pose errors: geodesic rotation angle on SO(3) and camera-center L2 error.
- Photometric overlap metrics: MAE, RMSE, P95, PSNR, Wang et al. (2004) SSIM,
  and Sobel gradient Pearson correlation.
- Seam discontinuity ratio along camera transition boundaries.
- Image-pair parity comparison (e.g., CPU LUT output vs. OpenGL unlit render).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import cv2
import numpy as np


def _to_rotation_matrix(rot: np.ndarray) -> np.ndarray:
    arr = np.asarray(rot, dtype=np.float64)
    if arr.shape == (3, 3):
        return arr
    rvec = arr.reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    return R


def rotation_geodesic_error_deg(rot_est: np.ndarray, rot_gt: np.ndarray) -> float:
    """Compute geodesic rotation error on SO(3) in degrees.

    d_R(R_est, R_gt) = arccos(clip((tr(R_gt^T R_est) - 1) / 2, -1, 1)).
    Accepts either 3x3 rotation matrices or 3-element Rodrigues vectors.
    """
    R_est = _to_rotation_matrix(rot_est)
    R_gt = _to_rotation_matrix(rot_gt)
    cos_angle = (np.trace(R_gt.T @ R_est) - 1.0) * 0.5
    angle_rad = float(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return float(np.rad2deg(angle_rad))


def translation_error_m(
    rvec_est: np.ndarray,
    tvec_est: np.ndarray,
    rvec_gt: np.ndarray,
    tvec_gt: np.ndarray,
) -> float:
    """Euclidean distance (meters) between estimated and GT camera optical centers."""
    R_est = _to_rotation_matrix(rvec_est)
    R_gt = _to_rotation_matrix(rvec_gt)
    c_est = (-R_est.T @ np.asarray(tvec_est, dtype=np.float64).reshape(3, 1)).ravel()
    c_gt = (-R_gt.T @ np.asarray(tvec_gt, dtype=np.float64).reshape(3, 1)).ravel()
    return float(np.linalg.norm(c_est - c_gt))


def sobel_gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute 3x3 Sobel gradient magnitude on a float32/uint8 grayscale image."""
    g = gray.astype(np.float32, copy=False)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def _to_gray_f32(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float32)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY).astype(np.float32)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def compute_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mask: Optional[np.ndarray] = None,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 255.0,
) -> float:
    """Compute mean SSIM (Wang et al., 2004) over two images and an optional mask."""
    a = _to_gray_f32(img_a)
    b = _to_gray_f32(img_b)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ksize = (window_size, window_size)
    mu_a = cv2.GaussianBlur(a, ksize, sigma, borderType=cv2.BORDER_REFLECT)
    mu_b = cv2.GaussianBlur(b, ksize, sigma, borderType=cv2.BORDER_REFLECT)

    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = cv2.GaussianBlur(a * a, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu_ab

    # Clamp tiny negative variance artifacts from float rounding
    sigma_a2 = np.maximum(sigma_a2, 0.0)
    sigma_b2 = np.maximum(sigma_b2, 0.0)

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / np.maximum(den, 1e-12)

    if mask is None:
        return float(np.mean(ssim_map))
    m = np.asarray(mask, dtype=bool)
    if not np.any(m):
        return float("nan")
    return float(np.mean(ssim_map[m]))


def compute_overlap_metrics(
    img_a: np.ndarray,
    img_b: np.ndarray,
    overlap_mask: np.ndarray,
    erode_px: int = 1,
) -> Dict[str, Optional[float]]:
    """Compute photometric and structural alignment metrics on a shared overlap mask."""
    overlap = np.asarray(overlap_mask, dtype=bool)
    n_px = int(np.count_nonzero(overlap))
    if n_px == 0:
        return {
            "overlap_pixels": 0,
            "mae_255": None,
            "rmse_255": None,
            "p95_abs_diff": None,
            "psnr_db": None,
            "ssim": None,
            "gradient_corr": None,
        }

    interior = overlap
    if erode_px > 0:
        k = 2 * erode_px + 1
        kernel = np.ones((k, k), dtype=np.uint8)
        eroded = cv2.erode(overlap.astype(np.uint8), kernel).astype(bool)
        if np.any(eroded):
            interior = eroded

    gray_a = _to_gray_f32(img_a)
    gray_b = _to_gray_f32(img_b)

    diff = np.abs(gray_a[interior] - gray_b[interior])
    mae = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    p95 = float(np.percentile(diff, 95))
    psnr = None if rmse < 1e-6 else float(20.0 * np.log10(255.0 / rmse))

    # Erode more conservatively for SSIM so the Gaussian window stays inside overlap
    ssim_mask = cv2.erode(
        overlap.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)
    ).astype(bool)
    if not np.any(ssim_mask):
        ssim_mask = interior
    ssim_val = compute_ssim(gray_a, gray_b, mask=ssim_mask)
    ssim_out = None if np.isnan(ssim_val) else float(ssim_val)

    grad_a = sobel_gradient_magnitude(gray_a)[interior]
    grad_b = sobel_gradient_magnitude(gray_b)[interior]
    if np.std(grad_a) > 1e-6 and np.std(grad_b) > 1e-6:
        grad_corr: Optional[float] = float(np.corrcoef(grad_a, grad_b)[0, 1])
    else:
        grad_corr = None

    return {
        "overlap_pixels": n_px,
        "mae_255": mae,
        "rmse_255": rmse,
        "p95_abs_diff": p95,
        "psnr_db": psnr,
        "ssim": ssim_out,
        "gradient_corr": grad_corr,
    }


def compute_seam_discontinuity(
    stitched: np.ndarray,
    weights_by_cam: Mapping[str, np.ndarray],
    cameras: Optional[Sequence[str]] = None,
    band_px: int = 3,
) -> Dict[str, Optional[float]]:
    """Measure gradient energy near camera blend transitions vs. non-seam interior.

    Computes the Sobel gradient magnitude on:
    - ``seam_band``: pixels where the dominant camera changes within a ``band_px``
      radius (i.e. across visibility borders or diagonal seams).
    - ``interior``: valid pixels outside the seam band.
    """
    cam_list = list(cameras) if cameras is not None else list(weights_by_cam.keys())
    if len(cam_list) < 2:
        return {
            "seam_pixels": 0,
            "seam_grad_mean": None,
            "interior_grad_mean": None,
            "seam_to_interior_ratio": None,
        }

    w_stack = np.stack([np.asarray(weights_by_cam[c], dtype=np.float32) for c in cam_list], axis=0)
    if w_stack.ndim == 4:
        w_stack = w_stack[..., 0]
    total_w = np.sum(w_stack, axis=0)
    valid = total_w > 1e-3

    # Dominant camera index (-1 where invalid)
    dom = np.argmax(w_stack, axis=0).astype(np.int32)
    dom[~valid] = -1

    # Detect pixels adjacent to a change in dominant camera
    seam_core = np.zeros_like(valid, dtype=bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = dom[:-dy or None, :-dx or None]
        b = dom[dy:, dx:]
        diff = (a != b) & (a >= 0) & (b >= 0)
        seam_core[:-dy or None, :-dx or None] |= diff
        seam_core[dy:, dx:] |= diff

    k = max(1, 2 * band_px + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    seam_band = cv2.dilate(seam_core.astype(np.uint8), kernel).astype(bool) & valid
    interior = valid & (~seam_band)

    grad = sobel_gradient_magnitude(_to_gray_f32(stitched))
    n_seam = int(np.count_nonzero(seam_band))
    if n_seam == 0 or not np.any(interior):
        return {
            "seam_pixels": n_seam,
            "seam_grad_mean": None,
            "interior_grad_mean": None,
            "seam_to_interior_ratio": None,
        }

    seam_mean = float(np.mean(grad[seam_band]))
    int_mean = float(np.mean(grad[interior]))
    ratio = None if int_mean < 1e-6 else seam_mean / int_mean
    return {
        "seam_pixels": n_seam,
        "seam_grad_mean": seam_mean,
        "interior_grad_mean": int_mean,
        "seam_to_interior_ratio": ratio,
    }


def compare_images(
    img_ref: np.ndarray,
    img_test: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Compare two aligned RGB/BGR/gray images (e.g. CPU vs. GPU parity)."""
    a = img_ref.astype(np.float32)
    b = img_test.astype(np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} != {b.shape}")

    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not np.any(m):
            return {
                "pixels": 0,
                "mae_255": None,
                "rmse_255": None,
                "p99_abs_diff": None,
                "max_abs_diff": None,
                "psnr_db": None,
                "ssim": None,
            }
        diff = np.abs(a[m] - b[m]).ravel()
        n_px = int(np.count_nonzero(m))
    else:
        diff = np.abs(a - b).ravel()
        n_px = int(a.shape[0] * a.shape[1])

    mae = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    p99 = float(np.percentile(diff, 99))
    max_diff = float(np.max(diff))
    psnr = None if rmse < 1e-6 else float(20.0 * np.log10(255.0 / rmse))
    ssim_val = compute_ssim(img_ref, img_test, mask=mask)
    return {
        "pixels": n_px,
        "mae_255": mae,
        "rmse_255": rmse,
        "p99_abs_diff": p99,
        "max_abs_diff": max_diff,
        "psnr_db": psnr,
        "ssim": None if np.isnan(ssim_val) else float(ssim_val),
    }


# ---------------------------------------------------------------------------
# Blending evaluation on a FIXED region (v0.3)
#
# v0.2 measured "seam / interior gradient" on each method's own seam mask. The
# regions differed between methods and the ratio rewards blur, so the ranking
# was not meaningful. The helpers below evaluate every method on the same
# region, against a reference where one exists, and measure seam visibility and
# ghosting as two separate axes of a trade-off.
# ---------------------------------------------------------------------------


def blend_evaluation_region(
    valid_masks: Dict[str, np.ndarray], erode_px: int = 2, min_views: int = 2
) -> np.ndarray:
    """Pixels observed by at least ``min_views`` cameras (eroded), shared by all methods."""
    count = None
    for m in valid_masks.values():
        m_u8 = np.asarray(m, dtype=np.uint8)
        count = m_u8.astype(np.int32) if count is None else count + m_u8
    region = (count >= min_views).astype(np.uint8)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        region = cv2.erode(region, k)
    return region.astype(bool)


def error_field_gradient(
    blended: np.ndarray, reference: np.ndarray, region: np.ndarray, sigma_px: float = 3.0
) -> Dict[str, Optional[float]]:
    """Seam visibility measured on the photometric ERROR field ``E = blended - reference``.

    Image content cancels out in ``E``, so blurring the content is not rewarded.
    A hard exposure step at a seam gives a large ``|grad(G_sigma * E)|``; a smooth
    transition gives a small one. Reports the mean and the 99th percentile
    (in intensity units /255 per pixel) inside ``region``.
    """
    e = _to_gray_f32(blended) - _to_gray_f32(reference)
    e = cv2.GaussianBlur(e, (0, 0), sigma_px)
    gx = cv2.Sobel(e, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(e, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    g = np.sqrt(gx * gx + gy * gy)
    vals = g[region]
    if vals.size == 0:
        return {"mean": None, "p99": None, "pixels": 0}
    return {"mean": float(vals.mean()), "p99": float(np.percentile(vals, 99)), "pixels": int(vals.size)}


def masked_mae(
    a: np.ndarray, b: np.ndarray, region: np.ndarray
) -> Optional[float]:
    """Mean absolute difference over all channels inside ``region`` (intensity /255)."""
    if not np.any(region):
        return None
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return float(diff[region].mean())


def ghost_fraction(
    blended: np.ndarray,
    warps: Dict[str, np.ndarray],
    valid_masks: Dict[str, np.ndarray],
    region: np.ndarray,
    disagree_tau: float = 30.0,
) -> Dict[str, Optional[float]]:
    """Fraction of view-disagreement pixels where the output matches NO input view.

    At pixels where the contributing cameras disagree (max pairwise mean-abs
    colour difference > ``disagree_tau``, e.g. parallax around a 3D object), a
    blend that mixes views produces a colour that none of the cameras saw: a
    ghost / double image. Hard seams score 0 here by construction, but show a
    visible step instead, so read this together with ``error_field_gradient``.
    """
    cams = [c for c in warps if c in valid_masks]
    h, w = region.shape
    f = {c: warps[c].astype(np.float32) for c in cams}
    v = {c: np.asarray(valid_masks[c], dtype=bool) for c in cams}
    out = blended.astype(np.float32)

    max_disagree = np.zeros((h, w), dtype=np.float32)
    for i, a in enumerate(cams):
        for b in cams[i + 1 :]:
            both = v[a] & v[b]
            d = np.abs(f[a] - f[b]).mean(axis=2)
            max_disagree = np.where(both, np.maximum(max_disagree, d), max_disagree)
    disagree = region & (max_disagree > disagree_tau)

    min_dist = np.full((h, w), np.inf, dtype=np.float32)
    for c in cams:
        d = np.abs(out - f[c]).mean(axis=2)
        min_dist = np.where(v[c], np.minimum(min_dist, d), min_dist)
    ghost = disagree & (min_dist > 0.5 * disagree_tau)

    n = int(np.count_nonzero(disagree))
    return {
        "disagree_pixels": n,
        "ghost_pixels": int(np.count_nonzero(ghost)),
        "ghost_fraction": (float(np.count_nonzero(ghost)) / n) if n else None,
    }
