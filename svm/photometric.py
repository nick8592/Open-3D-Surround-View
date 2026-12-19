"""Photometric gain compensation and multi-band blending across surround cameras.

Includes:
1. Regularized linear least-squares gain compensation (Brown & Lowe, 2007):
       min_g  sum_{i<j} sum_{p in overlap(i,j)} (g_i * I_i(p) - g_j * I_j(p))^2
              + lambda * sum_i (g_i - 1)^2
2. Winner-take-all hard-seam weighting (ablation baseline).
3. Masked multi-band Laplacian pyramid blending (Burt & Adelson, 1983), blending
   low frequencies broadly to hide exposure differences while keeping high
   frequencies sharp to reduce ghosting.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


def solve_gain_compensation(
    warped_images: Mapping[str, np.ndarray],
    valid_masks: Mapping[str, np.ndarray],
    cameras: Optional[Sequence[str]] = None,
    reg_lambda: float = 1e-2,
    min_overlap_pixels: int = 100,
    gain_bounds: Tuple[float, float] = (0.5, 2.0),
    per_channel: bool = False,
) -> Dict[str, np.ndarray]:
    """Estimate per-camera exposure gains minimizing overlap intensity mismatch.

    Args:
        warped_images: {cam: (H, W, 3) uint8/float image on common BEV/bowl grid}.
        valid_masks:   {cam: (H, W) bool mask of valid pixels}.
        cameras:       Optional explicit ordering of camera names.
        reg_lambda:    Regularization weight anchoring gains toward 1.0
                       (in normalized [0, 1] intensity units).
        min_overlap_pixels: Minimum shared pixels required to add a pair term.
        gain_bounds:   (min_gain, max_gain) clamp range.
        per_channel:   If True, solve independent BGR gains (color/white balance).

    Returns:
        Dictionary mapping camera name to float32 gain array of shape (3,).
    """
    cam_list: List[str] = list(cameras) if cameras is not None else list(warped_images.keys())
    n = len(cam_list)
    if n == 0:
        return {}

    def _solve_scalar(channel_arrays: List[np.ndarray]) -> np.ndarray:
        A = np.eye(n, dtype=np.float64) * reg_lambda
        b = np.full(n, reg_lambda, dtype=np.float64)

        for i in range(n):
            mask_i = valid_masks[cam_list[i]]
            img_i = channel_arrays[i]
            for j in range(i + 1, n):
                overlap = mask_i & valid_masks[cam_list[j]]
                count = int(np.count_nonzero(overlap))
                if count < min_overlap_pixels:
                    continue
                vi = img_i[overlap] / 255.0
                vj = channel_arrays[j][overlap] / 255.0
                # Normalize by overlap count so every pair contributes comparably
                inv_n = 1.0 / float(count)
                A[i, i] += float(np.dot(vi, vi)) * inv_n
                A[j, j] += float(np.dot(vj, vj)) * inv_n
                cross = float(np.dot(vi, vj)) * inv_n
                A[i, j] -= cross
                A[j, i] -= cross

        gains = np.linalg.solve(A, b)
        mean_g = float(np.mean(gains))
        if mean_g > 1e-9:
            gains = gains / mean_g
        return np.clip(gains, gain_bounds[0], gain_bounds[1])

    if not per_channel:
        lumas = [
            np.mean(warped_images[c].astype(np.float64), axis=2) for c in cam_list
        ]
        scalar_gains = _solve_scalar(lumas)
        return {
            c: np.full(3, float(scalar_gains[i]), dtype=np.float32)
            for i, c in enumerate(cam_list)
        }

    ch_gains = np.ones((n, 3), dtype=np.float32)
    for ch in range(3):
        ch_arrays = [warped_images[c][..., ch].astype(np.float64) for c in cam_list]
        ch_gains[:, ch] = _solve_scalar(ch_arrays).astype(np.float32)
    return {c: ch_gains[i] for i, c in enumerate(cam_list)}


def apply_gain_compensation(
    image: np.ndarray, gain: np.ndarray | float
) -> np.ndarray:
    """Apply per-channel or scalar multiplicative gain to an image."""
    g = np.asarray(gain, dtype=np.float32)
    if g.ndim == 0:
        g = g.reshape(1, 1, 1)
    elif g.ndim == 1:
        g = g.reshape(1, 1, -1)
    compensated = image.astype(np.float32) * g
    return np.clip(np.rint(compensated), 0.0, 255.0).astype(np.uint8)


def hard_seam_weights(
    weights: Mapping[str, np.ndarray],
    cameras: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Convert continuous blending weights into winner-take-all binary masks."""
    cam_list = list(cameras) if cameras is not None else list(weights.keys())
    if not cam_list:
        return {}
    stack = np.stack([np.asarray(weights[c], dtype=np.float32) for c in cam_list], axis=0)
    total = np.sum(stack, axis=0)
    best = np.argmax(stack, axis=0)
    valid = total > 1e-6
    return {
        c: ((best == i) & valid).astype(np.float32)
        for i, c in enumerate(cam_list)
    }


def _build_gaussian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
    pyr = [img.astype(np.float32)]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _build_laplacian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
    gauss = _build_gaussian_pyramid(img, levels)
    lap = []
    for i in range(levels - 1):
        h, w = gauss[i].shape[:2]
        expanded = cv2.pyrUp(gauss[i + 1], dstsize=(w, h))
        lap.append(gauss[i] - expanded)
    lap.append(gauss[-1])
    return lap


def blend_multiband(
    warped_images: Mapping[str, np.ndarray],
    weights: Mapping[str, np.ndarray],
    cameras: Optional[Sequence[str]] = None,
    levels: int = 5,
    valid_masks: Optional[Mapping[str, np.ndarray]] = None,
) -> np.ndarray:
    """Blend warped surround-view frames using a Laplacian pyramid (Burt & Adelson, 1983).

    Uses winner-take-all Voronoi masks smoothed across pyramid scales so that:
    - low-frequency luminance transitions occur smoothly across a wide zone,
    - high-frequency edges transition sharply, minimizing double-vision ghosting.
    Pixels invalid across all cameras remain cleanly zeroed (no dark halo).
    """
    cam_list = list(cameras) if cameras is not None else list(warped_images.keys())
    if not cam_list:
        raise ValueError("No cameras provided to blend_multiband")
    if levels < 1:
        raise ValueError("levels must be >= 1")

    h, w = warped_images[cam_list[0]].shape[:2]
    max_levels = max(1, int(np.floor(np.log2(max(2, min(h, w))))) - 1)
    n_levels = min(levels, max_levels)

    # Use winner-take-all partition as the base mask; Gaussian smoothing defines band width
    base_masks = hard_seam_weights(weights, cameras=cam_list)
    total_valid = np.zeros((h, w), dtype=bool)
    for c in cam_list:
        if valid_masks is not None and c in valid_masks:
            total_valid |= np.asarray(valid_masks[c], dtype=bool)
        else:
            total_valid |= np.asarray(weights[c], dtype=np.float32) > 1e-6

    # Fill out-of-footprint regions per camera via nearest neighbor distance transform
    # approximation using masked Gaussian push, avoiding black edges bleeding inward.
    def _fill_invalid(img_f32: np.ndarray, valid_f32: np.ndarray) -> np.ndarray:
        if np.all(valid_f32 > 0.5):
            return img_f32
        filled = img_f32.copy()
        num = cv2.GaussianBlur(img_f32 * valid_f32[..., np.newaxis], (0, 0), sigmaX=16.0)
        den = cv2.GaussianBlur(valid_f32, (0, 0), sigmaX=16.0)
        safe_den = np.where(den > 1e-6, den, 1.0)[..., np.newaxis]
        fallback = num / safe_den
        inv = valid_f32 <= 0.5
        filled[inv] = fallback[inv]
        return filled

    blended_pyr: Optional[List[np.ndarray]] = None
    weight_sum_pyr: Optional[List[np.ndarray]] = None

    for cam in cam_list:
        img_f32 = warped_images[cam].astype(np.float32)
        if valid_masks is not None and cam in valid_masks:
            vm = np.asarray(valid_masks[cam], dtype=np.float32)
        else:
            vm = (np.asarray(weights[cam], dtype=np.float32) > 1e-6).astype(np.float32)
        img_filled = _fill_invalid(img_f32, vm)

        lap_pyr = _build_laplacian_pyramid(img_filled, n_levels)
        w_pyr = _build_gaussian_pyramid(base_masks[cam], n_levels)

        if blended_pyr is None or weight_sum_pyr is None:
            blended_pyr = [lap * wt[..., np.newaxis] for lap, wt in zip(lap_pyr, w_pyr)]
            weight_sum_pyr = [wt.copy() for wt in w_pyr]
        else:
            for lvl in range(n_levels):
                blended_pyr[lvl] += lap_pyr[lvl] * w_pyr[lvl][..., np.newaxis]
                weight_sum_pyr[lvl] += w_pyr[lvl]

    assert blended_pyr is not None and weight_sum_pyr is not None
    # Normalize each band so weights sum to 1 even near outer boundaries
    for lvl in range(n_levels):
        ws = weight_sum_pyr[lvl]
        safe_ws = np.where(ws > 1e-6, ws, 1.0)[..., np.newaxis]
        blended_pyr[lvl] = blended_pyr[lvl] / safe_ws

    # Reconstruct from coarsest level up to full resolution
    recon = blended_pyr[-1]
    for lvl in range(n_levels - 2, -1, -1):
        th, tw = blended_pyr[lvl].shape[:2]
        recon = cv2.pyrUp(recon, dstsize=(tw, th)) + blended_pyr[lvl]

    recon[~total_valid] = 0.0
    return np.clip(np.rint(recon), 0.0, 255.0).astype(np.uint8)
