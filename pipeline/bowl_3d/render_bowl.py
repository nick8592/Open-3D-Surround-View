"""Simulate real-time CPU LUT composition for the 3D bowl texture."""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.geometry import make_bev_grid
from svm.io import ProjectPaths, load_camera_images, load_lut
from svm.photometric import OnlineGainCompensator
from svm.projection import compose_from_luts, compose_multiband_from_luts, draw_car_overlay


def render_bowl(
    data_dir: str | None = None,
    num_frames: int = 50,
    prefer_eval_images: bool = True,
    blend_mode: str = "lut",
    online_gain: bool = False,
    online_gain_per_channel: bool = False,
) -> tuple[str, float]:
    paths = ProjectPaths.default(data_dir)
    images_dir = paths.resolve_stitch_images_dir(prefer_eval=prefer_eval_images)

    luts = {}
    for cam in config.CAMERA_NAMES:
        lut_path = os.path.join(paths.bowl_luts_dir, f"lut_bowl_{cam}.npz")
        if not os.path.exists(lut_path):
            raise FileNotFoundError(
                f"Missing LUT for {cam}: {lut_path}. Run stitching_bowl.py first."
            )
        raw = load_lut(lut_path)
        if online_gain or blend_mode == "multiband":
            luts[cam] = raw
        else:
            # Fold the stitching-time BGR gain into a 3-channel weight so gain
            # compensation is applied on every real-time frame at zero extra cost.
            w3 = (raw["weight"][..., np.newaxis] * raw["gain"].reshape(1, 1, 3)).astype(np.float32)
            luts[cam] = {"map_x": raw["map_x"], "map_y": raw["map_y"], "weight": w3}

    frames = load_camera_images(images_dir, config.CAMERA_NAMES)
    if len(frames) != len(config.CAMERA_NAMES):
        missing = [c for c in config.CAMERA_NAMES if c not in frames]
        raise FileNotFoundError(f"Missing camera images in {images_dir}: {missing}")

    X, Y = make_bev_grid(
        config.BOWL_TEX_WIDTH, config.BOWL_TEX_HEIGHT, config.BOWL_X_RANGE, config.BOWL_Y_RANGE
    )
    r_abs = np.sqrt(X * X + Y * Y)
    clip_mask = r_abs > config.BOWL_CLIP_RADIUS

    gain_tracker = (
        OnlineGainCompensator(
            luts, cameras=config.CAMERA_NAMES, per_channel=online_gain_per_channel
        )
        if online_gain
        else None
    )

    start = time.perf_counter()
    final_bgra = None
    for _ in range(num_frames):
        gains_now = gain_tracker.update(frames) if gain_tracker is not None else None
        if blend_mode == "multiband":
            composed = compose_multiband_from_luts(
                frames,
                luts,
                cameras=config.CAMERA_NAMES,
                levels=4,
                gains_override=gains_now,
                return_alpha=False,
            )
        else:
            composed = compose_from_luts(
                frames,
                luts,
                cameras=config.CAMERA_NAMES,
                return_alpha=False,
                gains_override=gains_now,
            )
        if config.DRAW_CAR_MASK:
            composed = draw_car_overlay(
                composed, config.CAR_LENGTH, config.CAR_WIDTH, config.BOWL_PIXELS_PER_METER
            )
        final_bgra = cv2.cvtColor(composed, cv2.COLOR_BGR2BGRA)
        final_bgra[clip_mask] = (0, 0, 0, 0)
    elapsed = time.perf_counter() - start
    fps = num_frames / max(elapsed, 1e-9)

    output_path = os.path.join(paths.bowl_dir, "realtime_demo_bowl.png")
    cv2.imwrite(output_path, final_bgra)
    mode_tag = f"{blend_mode}" + ("+online_gain" if online_gain else "")
    print(
        f"CPU 3D bowl texture ({config.BOWL_TEX_WIDTH}x{config.BOWL_TEX_HEIGHT}, {mode_tag}): "
        f"{num_frames} frames in {elapsed:.3f}s ({fps:.2f} FPS)"
    )
    print(f"Saved -> {output_path}")
    return output_path, fps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark CPU LUT 3D bowl texture composition.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument("--frames", type=int, default=50, help="Number of frames to benchmark")
    parser.add_argument("--blend-mode", choices=("lut", "multiband"), default="lut")
    parser.add_argument("--online-gain", action="store_true", help="Adapt gains online per frame")
    parser.add_argument(
        "--online-gain-per-channel",
        action="store_true",
        help="Adapt per-channel BGR gains online per frame (implies --online-gain)",
    )
    args = parser.parse_args(argv)
    render_bowl(
        data_dir=args.data_dir,
        num_frames=args.frames,
        blend_mode=args.blend_mode,
        online_gain=args.online_gain or args.online_gain_per_channel,
        online_gain_per_channel=args.online_gain_per_channel,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
