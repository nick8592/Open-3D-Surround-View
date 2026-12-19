"""Fixed-point surround-view LUT: specification and bit-exact NumPy reference.

Embedded ECUs (DSPs, Cortex-A/R cores without a fast FPU path, or simply tight
DDR budgets) do not run float32 ``cv2.remap`` LUTs. This module defines an
integer-only LUT format and composition rule that the Python runtime and the
C++ runtime in ``cpp/`` both implement. The NumPy functions here are the
reference: the C++ code must match them bit for bit.

Specification (version 1)
-------------------------
Per output pixel and camera ``i``:

* ``xi, yi`` (int16): integer source coordinates, ``floor(round(x * 32) / 32)``.
  Invalid pixels store ``xi = yi = INVALID (-32768)``.
* ``fx, fy`` (uint8, 0..31): 5-bit sub-pixel fractions (1/32 px, the same
  resolution as OpenCV's ``INTER_BITS``).
* ``w`` (uint8): blend weight. For every covered pixel the weights of all
  cameras sum to exactly ``WEIGHT_ONE = 255`` (largest-remainder rounding), so
  quantisation never changes brightness.
* ``gain`` (uint16, per camera and BGR channel): Q8.8, ``256 == 1.0``.

Sampling (bilinear, integer)::

    x1 = min(xi + 1, W - 1);  y1 = min(yi + 1, H - 1)
    p  = ((32-fx)(32-fy) P[yi,xi] + fx(32-fy) P[yi,x1]
          + (32-fx) fy P[y1,xi] + fx fy P[y1,x1] + 512) >> 10
    pg = min(255, (p * gain + 128) >> 8)

Blending over the set ``E`` of *enabled* (healthy) cameras::

    S   = sum_{i in E} w_i
    out = (sum_{i in E} w_i * pg_i + S // 2) // S     if S > 0
    out = fill, blind = 1                              if S == 0

Dividing by ``S`` instead of 255 means that disabling a faulty camera
renormalises the remaining weights exactly, with no re-quantisation and no
per-subset tables.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

FRAC_BITS = 5
FRAC_ONE = 1 << FRAC_BITS  # 32
INVALID = -32768
WEIGHT_ONE = 255
GAIN_Q = 8
GAIN_ONE = 1 << GAIN_Q  # 256


def quantize_coords(
    map_x: np.ndarray, map_y: np.ndarray, valid: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantise float source coordinates to (xi, yi, fx, fy)."""
    v = np.asarray(valid, dtype=bool)
    xq = np.rint(np.where(v, map_x, 0.0).astype(np.float64) * FRAC_ONE).astype(np.int64)
    yq = np.rint(np.where(v, map_y, 0.0).astype(np.float64) * FRAC_ONE).astype(np.int64)
    xi = np.where(v, xq >> FRAC_BITS, INVALID)
    yi = np.where(v, yq >> FRAC_BITS, INVALID)
    if np.any(v) and (xi[v].max() > 32767 or yi[v].max() > 32767):
        raise ValueError("source image too large for int16 coordinates")
    fx = np.where(v, xq & (FRAC_ONE - 1), 0)
    fy = np.where(v, yq & (FRAC_ONE - 1), 0)
    return xi.astype(np.int16), yi.astype(np.int16), fx.astype(np.uint8), fy.astype(np.uint8)


def quantize_weights(weights: Sequence[np.ndarray]) -> np.ndarray:
    """Quantise normalised float weights (one HxW array per camera) to uint8.

    Uses largest-remainder rounding so that every pixel with any positive
    weight gets integer weights summing to exactly ``WEIGHT_ONE``.
    Returns an array of shape (n_cams, H, W).
    """
    w = np.stack([np.clip(np.asarray(a, dtype=np.float64), 0.0, None) for a in weights])
    total = w.sum(axis=0)
    covered = total > 0.0
    norm = np.where(covered[None], w / np.where(covered, total, 1.0)[None], 0.0)
    scaled = norm * WEIGHT_ONE
    base = np.floor(scaled).astype(np.int64)
    remainder = scaled - base
    deficit = np.where(covered, WEIGHT_ONE - base.sum(axis=0), 0)  # 0..n_cams-1

    # Hand the missing units to the cameras with the largest remainders.
    order = np.argsort(-remainder, axis=0, kind="stable")
    rank = np.empty_like(order)
    n = w.shape[0]
    np.put_along_axis(rank, order, np.arange(n).reshape(n, 1, 1) * np.ones_like(order), axis=0)
    base = base + (rank < deficit[None]).astype(np.int64)
    return base.astype(np.uint8)


def quantize_gain(gain_bgr: Optional[Sequence[float]]) -> np.ndarray:
    """Float BGR gain -> Q8.8 uint16 (clamped to [0, 255.996])."""
    g = np.ones(3) if gain_bgr is None else np.asarray(gain_bgr, dtype=np.float64).reshape(3)
    return np.clip(np.rint(g * GAIN_ONE), 0, 65535).astype(np.uint16)


def build_fixed_luts(
    luts: Mapping[str, Mapping[str, np.ndarray]], cameras: Sequence[str]
) -> Dict[str, object]:
    """Convert float LUTs (``svm.io.load_lut`` dicts) into the fixed-point representation."""
    cams = list(cameras)
    h, w = luts[cams[0]]["map_x"].shape
    weights = []
    entries = []
    for cam in cams:
        lut = luts[cam]
        valid = np.asarray(lut.get("valid_mask", lut["weight"] > 0), dtype=bool)
        valid &= np.asarray(lut["weight"]) > 0
        xi, yi, fx, fy = quantize_coords(lut["map_x"], lut["map_y"], valid)
        size = lut.get("image_size")
        if size is None:
            raise ValueError(f"LUT for {cam} lacks image_size")
        entries.append(
            {
                "name": cam,
                "image_size": (int(size[0]), int(size[1])),
                "gain_q88": quantize_gain(lut.get("gain")),
                "xi": xi,
                "yi": yi,
                "fx": fx,
                "fy": fy,
            }
        )
        weights.append(np.where(valid, lut["weight"], 0.0))
    wq = quantize_weights(weights)
    for k, e in enumerate(entries):
        e["w"] = wq[k]
    return {"height": h, "width": w, "cameras": entries}


def sample_bilinear_fixed(
    image: np.ndarray, xi: np.ndarray, yi: np.ndarray, fx: np.ndarray, fy: np.ndarray
) -> np.ndarray:
    """Integer bilinear sampling per the spec. Returns uint8 (H, W, 3); invalid -> 0."""
    ih, iw = image.shape[:2]
    valid = xi != INVALID
    x0 = np.where(valid, xi, 0).astype(np.int64)
    y0 = np.where(valid, yi, 0).astype(np.int64)
    x1 = np.minimum(x0 + 1, iw - 1)
    y1 = np.minimum(y0 + 1, ih - 1)
    a = fx.astype(np.int64)[..., None]
    b = fy.astype(np.int64)[..., None]
    img = image.astype(np.int64)
    p = (
        (FRAC_ONE - a) * (FRAC_ONE - b) * img[y0, x0]
        + a * (FRAC_ONE - b) * img[y0, x1]
        + (FRAC_ONE - a) * b * img[y1, x0]
        + a * b * img[y1, x1]
        + (1 << (2 * FRAC_BITS - 1))
    ) >> (2 * FRAC_BITS)
    p = np.where(valid[..., None], p, 0)
    return p.astype(np.uint8)


def apply_gain_fixed(p: np.ndarray, gain_q88: np.ndarray) -> np.ndarray:
    g = np.asarray(gain_q88, dtype=np.int64).reshape(1, 1, 3)
    return np.minimum(255, (p.astype(np.int64) * g + (GAIN_ONE // 2)) >> GAIN_Q).astype(np.uint8)


def compose_fixed_reference(
    package: Mapping[str, object],
    frames: Mapping[str, np.ndarray],
    enabled: Optional[Sequence[str]] = None,
    gains_q88: Optional[Mapping[str, np.ndarray]] = None,
    fill_bgr: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact reference composition. Returns (bgr uint8 HxWx3, blind bool HxW)."""
    h, w = int(package["height"]), int(package["width"])
    cams = package["cameras"]
    use = set(enabled) if enabled is not None else {c["name"] for c in cams}
    acc = np.zeros((h, w, 3), dtype=np.int64)
    s = np.zeros((h, w), dtype=np.int64)
    for c in cams:
        name = c["name"]
        if name not in use or name not in frames or frames[name] is None:
            continue
        g = gains_q88[name] if gains_q88 and name in gains_q88 else c["gain_q88"]
        p = apply_gain_fixed(sample_bilinear_fixed(frames[name], c["xi"], c["yi"], c["fx"], c["fy"]), g)
        wc = c["w"].astype(np.int64)
        acc += wc[..., None] * p.astype(np.int64)
        s += wc
    blind = s == 0
    safe = np.where(blind, 1, s)
    out = (acc + (safe // 2)[..., None]) // safe[..., None]
    out = np.where(blind[..., None], np.asarray(fill_bgr, dtype=np.int64).reshape(1, 1, 3), out)
    return out.astype(np.uint8), blind


def memory_bytes_per_camera(height: int, width: int) -> Dict[str, int]:
    """Storage per camera LUT: fixed-point vs. the float32 NPZ layout used offline."""
    px = height * width
    return {
        "fixed_point": px * (2 + 2 + 1 + 1 + 1),  # xi, yi, fx, fy, w
        "float32": px * (4 + 4 + 4 + 1),  # map_x, map_y, weight, valid_mask
        "float16_gpu": px * (2 + 2 + 2),  # RG16F uv + one R16F weight channel
    }
