"""Export 3D bowl LUTs and blend weights as binary float32 textures for OpenGL.

Improvements over the original exporter:
- Reads camera dimensions dynamically from LUT metadata or source images (no
  hardcoded 1920x1536).
- Uses texel-center UV normalization: u = (map_x + 0.5) / W, v = (map_y + 0.5) / H.
- Marks invalid / zero-weight texels cleanly as UV = (-1.0, -1.0) so shaders
  never sample arbitrary out-of-bounds or behind-the-camera coordinates.
- Writes structured ``meta.json`` (plus legacy ``meta.txt``).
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
from svm.io import ProjectPaths, load_json, load_lut, save_json

GPU_CAMERA_ORDER = (
    ("Front", "Cam_Front"),
    ("Back", "Cam_Back"),
    ("Left", "Cam_Left"),
    ("Right", "Cam_Right"),
)


def _infer_camera_size(
    lut: dict, images_dir: str, cam_full: str
) -> tuple[int, int]:
    if "image_size" in lut:
        w, h = int(lut["image_size"][0]), int(lut["image_size"][1])
        return w, h
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = os.path.join(images_dir, f"{cam_full}{ext}")
        if os.path.exists(candidate):
            img = cv2.imread(candidate)
            if img is not None:
                return int(img.shape[1]), int(img.shape[0])
    raise FileNotFoundError(
        f"Cannot determine resolution for {cam_full}: LUT lacks image_size and no image found in {images_dir}"
    )


def export_gpu_assets(
    data_dir: str | None = None,
    prefer_eval_images: bool = True,
    lut_precision: str = "float32",
) -> dict:
    if lut_precision not in ("float32", "float16"):
        raise ValueError(f"Unsupported lut_precision: {lut_precision!r}")
    out_dtype = np.float16 if lut_precision == "float16" else np.float32

    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.gpu_assets_dir, exist_ok=True)
    images_dir = paths.resolve_stitch_images_dir(prefer_eval=prefer_eval_images)

    bowl_meta_path = os.path.join(paths.bowl_dir, "meta.json")
    uv_mode = "planar_xy"
    if os.path.exists(bowl_meta_path):
        uv_mode = str(load_json(bowl_meta_path).get("uv_mode", "planar_xy"))

    weights = []
    camera_sizes = {}
    camera_gains_rgb = {}
    lut_shape = None

    print(f"Exporting GPU binary assets ({lut_precision}) -> {paths.gpu_assets_dir}")
    for short_name, full_name in GPU_CAMERA_ORDER:
        npz_path = os.path.join(paths.bowl_luts_dir, f"lut_bowl_{full_name}.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(
                f"Missing LUT {npz_path}. Run stitching_bowl.py first."
            )

        lut = load_lut(npz_path)
        map_x = lut["map_x"]
        map_y = lut["map_y"]
        weight = lut["weight"].astype(np.float32)
        valid_mask = lut.get("valid_mask", weight > 0.0) & (weight > 0.0)
        img_w, img_h = _infer_camera_size(lut, images_dir, full_name)
        camera_sizes[short_name] = [img_w, img_h]
        gain_bgr = np.asarray(lut.get("gain", np.ones(3)), dtype=np.float64).reshape(3)
        camera_gains_rgb[short_name] = [float(v) for v in gain_bgr[::-1]]

        if lut_shape is None:
            lut_shape = map_x.shape
        elif map_x.shape != lut_shape:
            raise ValueError(f"Mismatched LUT shape for {full_name}: {map_x.shape} != {lut_shape}")

        # Texel-center UV normalization matching OpenGL GL_LINEAR sampling
        uv_u = np.where(valid_mask, (map_x + 0.5) / float(img_w), -1.0).astype(np.float32)
        uv_v = np.where(valid_mask, (map_y + 0.5) / float(img_h), -1.0).astype(np.float32)
        uv_u = np.where(valid_mask, np.clip(uv_u, 0.0, 1.0), -1.0).astype(np.float32)
        uv_v = np.where(valid_mask, np.clip(uv_v, 0.0, 1.0), -1.0).astype(np.float32)

        lut_bin = np.dstack((uv_u, uv_v)).astype(out_dtype)
        out_lut = os.path.join(paths.gpu_assets_dir, f"lut_{short_name}.bin")
        lut_bin.tofile(out_lut)

        clean_weight = np.where(valid_mask, weight, 0.0).astype(out_dtype)
        weights.append(clean_weight)
        print(f"  {short_name:5s}: {img_w}x{img_h} ({lut_precision}) -> {out_lut}")

    blend_mask = np.dstack(weights).astype(out_dtype)  # R=Front, G=Back, B=Left, A=Right
    out_blend = os.path.join(paths.gpu_assets_dir, "blend_mask.bin")
    blend_mask.tofile(out_blend)

    meta = {
        "lut_width": int(blend_mask.shape[1]),
        "lut_height": int(blend_mask.shape[0]),
        "lut_dtype": lut_precision,
        "uv_mode": uv_mode,
        "camera_order": [short for short, _ in GPU_CAMERA_ORDER],
        "camera_names": [full for _, full in GPU_CAMERA_ORDER],
        "camera_sizes": camera_sizes,
        "images_dir": images_dir,
        "camera_gains_rgb": camera_gains_rgb,
        "bowl_x_range": list(config.BOWL_X_RANGE),
        "bowl_y_range": list(config.BOWL_Y_RANGE),
        "bowl_max_radius": float(config.BOWL_MAX_RADIUS),
        "texel_center_offset": 0.5,
        "invalid_uv_sentinel": -1.0,
    }
    save_json(paths.gpu_meta_json, meta)

    # Legacy plain-text meta file kept for C++/external consumers
    with open(paths.gpu_meta_txt, "w", encoding="utf-8") as f:
        f.write(f"LUT_WIDTH={meta['lut_width']}\n")
        f.write(f"LUT_HEIGHT={meta['lut_height']}\n")

    print(f"Saved blend mask -> {out_blend}")
    print(f"Saved metadata   -> {paths.gpu_meta_json}")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export binary LUT assets for OpenGL rendering.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument(
        "--lut-precision",
        choices=("float32", "float16"),
        default="float32",
        help="Binary LUT float precision (float16 halves VRAM footprint)",
    )
    args = parser.parse_args(argv)
    export_gpu_assets(data_dir=args.data_dir, lut_precision=args.lut_precision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
