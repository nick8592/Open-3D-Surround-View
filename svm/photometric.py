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


class OnlineGainCompensator:
    """Fast per-frame exposure and white-balance tracker using sparse overlap LUT samples.

    Precomputes evenly spaced overlap coordinates directly from camera LUTs so
    each incoming video frame only samples a few thousand pixels via ``cv2.remap``
    instead of warping full high-resolution images. Applies robust outlier
    rejection (handling localized shadows/glare without blocking global exposure
    shifts) and exponential moving average (EMA) temporal smoothing.
    """

    def __init__(
        self,
        luts: Mapping[str, Mapping[str, np.ndarray]],
        cameras: Optional[Sequence[str]] = None,
        max_samples_per_pair: int = 2048,
        reg_lambda: float = 1e-3,
        min_overlap_pixels: int = 64,
        gain_bounds: Tuple[float, float] = (0.4, 2.5),
        per_channel: bool = False,
        ema_alpha: float = 0.40,
        outlier_thresh: float = 0.10,
    ) -> None:
        self.cameras: List[str] = list(cameras) if cameras is not None else list(luts.keys())
        self.n = len(self.cameras)
        self.reg_lambda = float(reg_lambda)
        self.min_overlap_pixels = int(min_overlap_pixels)
        self.gain_bounds = gain_bounds
        self.per_channel = bool(per_channel)
        self.ema_alpha = float(np.clip(ema_alpha, 0.01, 1.0))
        self.outlier_thresh = float(outlier_thresh)

        self._gains = np.ones((self.n, 3), dtype=np.float64)
        self._initialized = False
        self._pairs: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for i in range(self.n):
            li = luts[self.cameras[i]]
            wi = np.asarray(li["weight"], dtype=np.float32)
            if wi.ndim == 3:
                wi = wi[..., 0]
            vi = (wi > 1e-4) & (li["map_x"] >= 0.0) & (li["map_y"] >= 0.0)
            if "valid_mask" in li:
                vi &= np.asarray(li["valid_mask"], dtype=bool)

            for j in range(i + 1, self.n):
                lj = luts[self.cameras[j]]
                wj = np.asarray(lj["weight"], dtype=np.float32)
                if wj.ndim == 3:
                    wj = wj[..., 0]
                vj = (wj > 1e-4) & (lj["map_x"] >= 0.0) & (lj["map_y"] >= 0.0)
                if "valid_mask" in lj:
                    vj &= np.asarray(lj["valid_mask"], dtype=bool)

                overlap = vi & vj
                ys, xs = np.nonzero(overlap)
                if len(ys) < self.min_overlap_pixels:
                    continue
                if len(ys) > max_samples_per_pair:
                    idx = np.linspace(0, len(ys) - 1, max_samples_per_pair, dtype=np.int64)
                    ys = ys[idx]
                    xs = xs[idx]

                mx_i = li["map_x"][ys, xs].reshape(-1, 1).astype(np.float32)
                my_i = li["map_y"][ys, xs].reshape(-1, 1).astype(np.float32)
                mx_j = lj["map_x"][ys, xs].reshape(-1, 1).astype(np.float32)
                my_j = lj["map_y"][ys, xs].reshape(-1, 1).astype(np.float32)
                self._pairs.append((i, j, mx_i, my_i, mx_j, my_j))

    @property
    def gains(self) -> Dict[str, np.ndarray]:
        return {
            cam: self._gains[i].astype(np.float32)
            for i, cam in enumerate(self.cameras)
        }

    def reset(self) -> None:
        self._gains.fill(1.0)
        self._initialized = False

    def _solve_system(self, pair_samples: List[Tuple[int, int, np.ndarray, np.ndarray]]) -> np.ndarray:
        A = np.eye(self.n, dtype=np.float64) * self.reg_lambda
        b = np.full(self.n, self.reg_lambda, dtype=np.float64)

        for i, j, vi, vj in pair_samples:
            # Estimate coarse pair scale from paired pixel-wise median ratio so
            # global exposure shifts stay intact while localized 3D parallax,
            # saturation, and transient shadows are rejected as outliers.
            pos = (vi > 0.05) & (vj > 0.05) & (vi < 0.96) & (vj < 0.96)
            if int(np.count_nonzero(pos)) >= 16:
                ratio = float(np.clip(np.median(vj[pos] / vi[pos]), 0.25, 4.0))
            else:
                med_i = max(float(np.median(vi)), 1e-4)
                med_j = max(float(np.median(vj)), 1e-4)
                ratio = float(np.clip(med_j / med_i, 0.25, 4.0))
            resid = np.abs(ratio * vi - vj)
            inlier = resid <= self.outlier_thresh
            if int(np.count_nonzero(inlier)) >= max(16, self.min_overlap_pixels // 4):
                vi_use = vi[inlier]
                vj_use = vj[inlier]
            else:
                vi_use = vi
                vj_use = vj

            inv_n = 1.0 / float(len(vi_use))
            A[i, i] += float(np.dot(vi_use, vi_use)) * inv_n
            A[j, j] += float(np.dot(vj_use, vj_use)) * inv_n
            cross = float(np.dot(vi_use, vj_use)) * inv_n
            A[i, j] -= cross
            A[j, i] -= cross

        gains = np.linalg.solve(A, b)
        mean_g = float(np.mean(gains))
        if mean_g > 1e-9:
            gains = gains / mean_g
        return np.clip(gains, self.gain_bounds[0], self.gain_bounds[1])

    def update(self, frames: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Estimate and temporally smooth gains from the current raw camera frames."""
        if not self._pairs:
            return self.gains

        # Sample sparse overlap pixels directly from raw camera frames
        sampled_pairs_bgr = []
        for i, j, mx_i, my_i, mx_j, my_j in self._pairs:
            si = cv2.remap(
                frames[self.cameras[i]],
                mx_i,
                my_i,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            ).reshape(-1, 3).astype(np.float64) / 255.0
            sj = cv2.remap(
                frames[self.cameras[j]],
                mx_j,
                my_j,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            ).reshape(-1, 3).astype(np.float64) / 255.0
            sampled_pairs_bgr.append((i, j, si, sj))

        if not self.per_channel:
            luma_pairs = [
                (i, j, np.mean(si, axis=1), np.mean(sj, axis=1))
                for i, j, si, sj in sampled_pairs_bgr
            ]
            g_scalar = self._solve_system(luma_pairs)
            inst = np.repeat(g_scalar[:, np.newaxis], 3, axis=1)
        else:
            inst = np.ones((self.n, 3), dtype=np.float64)
            for ch in range(3):
                ch_pairs = [(i, j, si[:, ch], sj[:, ch]) for i, j, si, sj in sampled_pairs_bgr]
                inst[:, ch] = self._solve_system(ch_pairs)

        if not self._initialized:
            self._gains = inst
            self._initialized = True
        else:
            self._gains = self.ema_alpha * inst + (1.0 - self.ema_alpha) * self._gains
            # Keep mean gain anchored around 1.0 across channels
            for ch in range(3):
                m = float(np.mean(self._gains[:, ch]))
                if m > 1e-9:
                    self._gains[:, ch] /= m
            self._gains = np.clip(self._gains, self.gain_bounds[0], self.gain_bounds[1])

        return self.gains


def normalized_sensor_radius(
    img_w: int, img_h: int, cx: Optional[float] = None, cy: Optional[float] = None
) -> np.ndarray:
    """Compute normalized radial distance r in [0, 1] from optical center to corner."""
    px = (img_w - 1) * 0.5 if cx is None else float(cx)
    py = (img_h - 1) * 0.5 if cy is None else float(cy)
    r_max = max(float(np.hypot(max(px, img_w - 1 - px), max(py, img_h - 1 - py))), 1.0)
    uu, vv = np.meshgrid(np.arange(img_w, dtype=np.float32), np.arange(img_h, dtype=np.float32))
    return np.hypot(uu - px, vv - py) / np.float32(r_max)


def estimate_radial_vignetting(
    warped_images: Mapping[str, np.ndarray],
    luts: Mapping[str, Mapping[str, np.ndarray]],
    cameras: Optional[Sequence[str]] = None,
    reg_lambda: float = 1e-2,
    max_samples_per_pair: int = 3000,
) -> Tuple[float, float]:
    """Estimate shared radial vignetting polynomial V(r) = 1 + v1*r^2 + v2*r^4 from overlaps.

    Uses pairs of cameras viewing the same ground point at different sensor radii
    (r_i != r_j): log(I_i / I_j) approx (v1 * (r_i^2 - r_j^2) + v2 * (r_i^4 - r_j^4)).
    Solves a regularized 2x2 least-squares system in log-intensity space.
    """
    cam_list = list(cameras) if cameras is not None else list(warped_images.keys())
    if len(cam_list) < 2:
        return 0.0, 0.0

    # Compute normalized sensor radius map per camera from map_x/map_y
    r2_by_cam = {}
    for cam in cam_list:
        lut = luts[cam]
        img_h, img_w = warped_images[cam].shape[:2]
        if "image_size" in lut:
            sw, sh = int(lut["image_size"][0]), int(lut["image_size"][1])
        else:
            sw, sh = img_w, img_h
        cx, cy = (sw - 1) * 0.5, (sh - 1) * 0.5
        r_max = max(float(np.hypot(cx, cy)), 1.0)
        mx = np.maximum(lut["map_x"], 0.0)
        my = np.maximum(lut["map_y"], 0.0)
        r2 = ((mx - cx) ** 2 + (my - cy) ** 2) / (r_max * r_max)
        r2_by_cam[cam] = np.clip(r2, 0.0, 1.5)

    A = np.eye(2, dtype=np.float64) * reg_lambda
    b = np.zeros(2, dtype=np.float64)

    for i in range(len(cam_list)):
        ci = cam_list[i]
        li = luts[ci]
        gi = np.mean(warped_images[ci].astype(np.float64), axis=2)
        vi_mask = li["weight"] > 1e-4 if li["weight"].ndim == 2 else li["weight"][..., 0] > 1e-4
        for j in range(i + 1, len(cam_list)):
            cj = cam_list[j]
            lj = luts[cj]
            gj = np.mean(warped_images[cj].astype(np.float64), axis=2)
            vj_mask = lj["weight"] > 1e-4 if lj["weight"].ndim == 2 else lj["weight"][..., 0] > 1e-4
            ov = vi_mask & vj_mask & (gi > 15.0) & (gj > 15.0)
            ys, xs = np.nonzero(ov)
            if len(ys) < 64:
                continue
            if len(ys) > max_samples_per_pair:
                idx = np.linspace(0, len(ys) - 1, max_samples_per_pair, dtype=np.int64)
                ys, xs = ys[idx], xs[idx]

            r2_i = r2_by_cam[ci][ys, xs].astype(np.float64)
            r2_j = r2_by_cam[cj][ys, xs].astype(np.float64)
            d1 = r2_i - r2_j
            d2 = r2_i * r2_i - r2_j * r2_j
            # log(I_i / I_j) = log(V(r_i)) - log(V(r_j)) ~ v1*(r_i^2 - r_j^2) + v2*(r_i^4 - r_j^4)
            y_obs = np.log(gi[ys, xs] / gj[ys, xs])
            X_mat = np.stack((d1, d2), axis=1)
            inv_n = 1.0 / float(len(ys))
            A += (X_mat.T @ X_mat) * inv_n
            b += (X_mat.T @ y_obs) * inv_n

    coeffs = np.linalg.solve(A, b)
    v1 = float(np.clip(coeffs[0], -0.75, 0.25))
    v2 = float(np.clip(coeffs[1], -0.45, 0.45))
    return v1, v2


def apply_radial_vignetting_correction(
    image: np.ndarray,
    v1: float,
    v2: float,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    min_gain_floor: float = 0.25,
) -> np.ndarray:
    """Invert radial vignetting falloff V(r) = 1 + v1*r^2 + v2*r^4 on a raw image."""
    h, w = image.shape[:2]
    r = normalized_sensor_radius(w, h, cx=cx, cy=cy)
    r2 = r * r
    falloff = np.maximum(1.0 + float(v1) * r2 + float(v2) * (r2 * r2), min_gain_floor)
    corrected = image.astype(np.float32) / falloff[..., np.newaxis]
    return np.clip(np.rint(corrected), 0.0, 255.0).astype(np.uint8)
