"""Generate README End-to-End Pipeline comparison visual and animated GIF.

By default (``--source parking``), renders the realistic parking-lot synthetic
scene (frame from ``render_parking_maneuver_sequence``) through the actual
``stitching_bev`` and ``stitching_bowl`` pipeline so the README visual matches
the split-screen parking demo. Pass ``--source sample`` to render from
``data/sample/`` and ``demo/demo_*.png`` instead.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from pipeline.bev_2d.stitching_bev import stitch_bev
from pipeline.bowl_3d.build_bowl import build_and_save
from pipeline.bowl_3d.stitching_bowl import stitch_bowl
from svm.geometry import make_bev_grid
from svm.io import ProjectPaths, save_extrinsic, save_intrinsics
from svm.projection import draw_car_overlay
from svm.synthetic import render_parking_maneuver_sequence

BG_COLOR = (18, 22, 28)
BORDER_COLOR = (52, 60, 74)
TEXT_COLOR = (236, 242, 248)


def _draw_pill(
    img: np.ndarray,
    text: str,
    pos: tuple[int, int],
    scale: float = 0.56,
    thickness: int = 1,
    alpha: float = 0.78,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    overlay = img.copy()
    cv2.rectangle(
        overlay, (x - 8, y - th - 6), (x + tw + 8, y + baseline + 6), (12, 16, 22), -1
    )
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)
    cv2.putText(img, text, (x, y), font, scale, TEXT_COLOR, thickness, cv2.LINE_AA)


def _draw_topdown_car_badge(canvas: np.ndarray, cx: int, cy: int) -> None:
    """Draw a minimal vehicle silhouette in the center of the 4-camera cross."""
    cv2.rectangle(canvas, (cx - 28, cy - 62), (cx + 28, cy + 62), (56, 65, 78), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (cx - 28, cy - 62), (cx + 28, cy + 62), (160, 174, 192), 2, cv2.LINE_AA)
    # Windshield / cabin
    cv2.rectangle(canvas, (cx - 22, cy - 26), (cx + 22, cy + 28), (22, 28, 36), -1, cv2.LINE_AA)
    # Headlights (top = +X forward) & taillights
    cv2.rectangle(canvas, (cx - 22, cy - 62), (cx - 10, cy - 56), (245, 245, 255), -1)
    cv2.rectangle(canvas, (cx + 10, cy - 62), (cx + 22, cy - 56), (245, 245, 255), -1)
    cv2.rectangle(canvas, (cx - 22, cy + 56), (cx - 10, cy + 62), (40, 40, 235), -1)
    cv2.rectangle(canvas, (cx + 10, cy + 56), (cx + 22, cy + 62), (40, 40, 235), -1)
    # Camera dots pointing outward
    for px, py in ((cx, cy - 64), (cx, cy + 64), (cx - 30, cy - 12), (cx + 30, cy - 12)):
        cv2.circle(canvas, (px, py), 5, (70, 210, 245), -1, cv2.LINE_AA)
    # Small arrows toward each camera cell
    for p0, p1 in (
        ((cx, cy - 72), (cx, cy - 98)),
        ((cx, cy + 72), (cx, cy + 98)),
        ((cx - 38, cy), (cx - 66, cy)),
        ((cx + 38, cy), (cx + 66, cy)),
    ):
        cv2.arrowedLine(canvas, p0, p1, (110, 128, 148), 2, cv2.LINE_AA, tipLength=0.35)


def _compose_bowl_on_bg(bowl_bgr: np.ndarray) -> np.ndarray:
    """Composite the 3D bowl texture cleanly onto the dark slate canvas background."""
    out = np.empty_like(bowl_bgr)
    out[...] = BG_COLOR
    X, Y = make_bev_grid(
        bowl_bgr.shape[1], bowl_bgr.shape[0], config.BOWL_X_RANGE, config.BOWL_Y_RANGE
    )
    valid = (np.hypot(X, Y) <= config.BOWL_CLIP_RADIUS) & np.any(bowl_bgr > 0, axis=2)
    out[valid] = bowl_bgr[valid]
    return out


def _np_to_pil(cv_img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def _load_parking_assets(frame_idx: int = 12) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Synthesize realistic parking-lot frame and stitch 2D BEV + 3D Bowl textures."""
    num_frames = 24
    frame_idx = max(0, min(frame_idx, num_frames - 1))
    K, D, extrinsics, seq = render_parking_maneuver_sequence(
        num_frames=num_frames, img_w=800, img_h=600
    )
    raw_frames = seq[frame_idx]["frames_bgr"]

    with tempfile.TemporaryDirectory(prefix="svm_vis_") as tmp:
        paths = ProjectPaths.default(tmp)
        save_intrinsics(paths.intrinsic_params_npz, K, D)
        os.makedirs(paths.extrinsic_eval_images_dir, exist_ok=True)
        for cam, (rvec, tvec) in extrinsics.items():
            save_extrinsic(paths.extrinsic_npz(cam), rvec, tvec)
            cv2.imwrite(
                os.path.join(paths.extrinsic_eval_images_dir, f"{cam}.png"),
                raw_frames[cam],
            )

        bev_path = stitch_bev(data_dir=tmp, blend_mode="seam_feather", gain_comp=True)
        build_and_save(data_dir=tmp)
        bowl_path = stitch_bowl(data_dir=tmp, blend_mode="seam_feather", gain_comp=True)

        bev = cv2.imread(bev_path)
        bowl = cv2.imread(bowl_path)
        assert bev is not None and bowl is not None

        bev = draw_car_overlay(
            bev, config.CAR_LENGTH, config.CAR_WIDTH, config.PIXELS_PER_METER
        )
        bowl = _compose_bowl_on_bg(bowl)
        bowl = draw_car_overlay(
            bowl, config.CAR_LENGTH, config.CAR_WIDTH, config.BOWL_PIXELS_PER_METER
        )
    return raw_frames, bev, bowl


def _load_sample_assets(demo_dir: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    paths = ProjectPaths.default()
    raw_frames = {
        "Cam_Front": cv2.imread(os.path.join(paths.sample_dir, "front.jpg")),
        "Cam_Back": cv2.imread(os.path.join(paths.sample_dir, "back.jpg")),
        "Cam_Left": cv2.imread(os.path.join(paths.sample_dir, "left.jpg")),
        "Cam_Right": cv2.imread(os.path.join(paths.sample_dir, "right.jpg")),
    }
    bev = cv2.imread(os.path.join(demo_dir, "demo_bev.png"))
    bowl = cv2.imread(os.path.join(demo_dir, "demo_bowl.png"))
    if any(img is None for img in (*raw_frames.values(), bev, bowl)):
        raise FileNotFoundError("Missing sample or demo images; run demo/demo.py first.")
    return raw_frames, bev, bowl


def generate_visuals(
    source: str = "parking",
    demo_dir: str | None = None,
    out_dir: str | None = None,
    frame_idx: int = 12,
    write_gif: bool = False,
) -> None:
    demo_dir = os.path.abspath(demo_dir or os.path.join(BASE_DIR, "demo"))
    out_dir = os.path.abspath(out_dir or os.path.join(BASE_DIR, "docs", "images"))
    os.makedirs(out_dir, exist_ok=True)

    if source == "parking":
        raw_frames, bev, bowl = _load_parking_assets(frame_idx=frame_idx)
    elif source == "sample":
        raw_frames, bev, bowl = _load_sample_assets(demo_dir=demo_dir)
    else:
        raise ValueError(f"Unknown source: {source!r}")

    # Build clean dark-slate canvas: left 3x3 camera cross | arrow | right BEV + Bowl stack
    pad = 16
    cw, ch = 300, 225
    grid_w = 3 * cw + 2 * 8
    grid_h = 3 * ch + 2 * 8
    out_sq = (grid_h - 14) // 2
    arrow_w = 56
    canvas_w = pad + grid_w + arrow_w + out_sq + pad
    canvas_h = pad + grid_h + pad

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[...] = BG_COLOR

    # Place 4 fisheye camera feeds in cross layout
    placements = {
        "Cam_Front": (1, 0, "Cam_Front (0 deg)"),
        "Cam_Left": (0, 1, "Cam_Left (+90 deg)"),
        "Cam_Right": (2, 1, "Cam_Right (-90 deg)"),
        "Cam_Back": (1, 2, "Cam_Back (180 deg)"),
    }
    for cam, (gx, gy, label) in placements.items():
        x0 = pad + gx * (cw + 8)
        y0 = pad + gy * (ch + 8)
        tile = cv2.resize(raw_frames[cam], (cw, ch), interpolation=cv2.INTER_AREA)
        canvas[y0 : y0 + ch, x0 : x0 + cw] = tile
        cv2.rectangle(canvas, (x0, y0), (x0 + cw - 1, y0 + ch - 1), BORDER_COLOR, 1)
        _draw_pill(canvas, label, (x0 + 10, y0 + 22), scale=0.44, thickness=1, alpha=0.72)

    # Central vehicle icon & directional arrows
    center_x = pad + cw + 8 + cw // 2
    center_y = pad + ch + 8 + ch // 2
    _draw_topdown_car_badge(canvas, center_x, center_y)
    _draw_pill(canvas, "4x Fisheye Inputs (800x600)", (pad + 10, pad + 26), scale=0.52)

    # Right column: 2D BEV (top) and 3D Bowl Texture (bottom)
    rx = pad + grid_w + arrow_w
    ry_top = pad
    ry_bot = pad + out_sq + 14

    bev_tile = cv2.resize(bev, (out_sq, out_sq), interpolation=cv2.INTER_AREA)
    bowl_tile = cv2.resize(bowl, (out_sq, out_sq), interpolation=cv2.INTER_AREA)

    canvas[ry_top : ry_top + out_sq, rx : rx + out_sq] = bev_tile
    cv2.rectangle(canvas, (rx, ry_top), (rx + out_sq - 1, ry_top + out_sq - 1), BORDER_COLOR, 2)
    _draw_pill(canvas, "2D BEV (+/-5 m)", (rx + 12, ry_top + 26), scale=0.54)

    canvas[ry_bot : ry_bot + out_sq, rx : rx + out_sq] = bowl_tile
    cv2.rectangle(canvas, (rx, ry_bot), (rx + out_sq - 1, ry_bot + out_sq - 1), BORDER_COLOR, 2)
    _draw_pill(canvas, "3D Bowl Texture (+/-10 m)", (rx + 12, ry_bot + 26), scale=0.54)

    # Connecting arrows from camera cross to outputs
    ax0 = pad + grid_w + 10
    ax1 = rx - 10
    cv2.arrowedLine(
        canvas, (ax0, canvas_h // 2 - 40), (ax1, ry_top + out_sq // 2), (105, 195, 235), 2, cv2.LINE_AA, tipLength=0.22
    )
    cv2.arrowedLine(
        canvas, (ax0, canvas_h // 2 + 40), (ax1, ry_bot + out_sq // 2), (105, 195, 235), 2, cv2.LINE_AA, tipLength=0.22
    )

    comp_path = os.path.join(out_dir, "comparison.png")
    cv2.imwrite(comp_path, canvas)
    print(f"Saved -> {comp_path} ({canvas.shape[1]}x{canvas.shape[0]})")

    if write_gif:
        gif_size = 640
        cam_bg = np.empty((gif_size, gif_size, 3), dtype=np.uint8)
        cam_bg[...] = BG_COLOR
        gcw, gch = 240, 180
        cam_bg[30 : 30 + gch, gif_size // 2 - gcw // 2 : gif_size // 2 + gcw // 2] = cv2.resize(
            raw_frames["Cam_Front"], (gcw, gch)
        )
        cam_bg[
            gif_size - 30 - gch : gif_size - 30, gif_size // 2 - gcw // 2 : gif_size // 2 + gcw // 2
        ] = cv2.resize(raw_frames["Cam_Back"], (gcw, gch))
        cam_bg[gif_size // 2 - gch // 2 : gif_size // 2 + gch // 2, 30 : 30 + gcw] = cv2.resize(
            raw_frames["Cam_Left"], (gcw, gch)
        )
        cam_bg[
            gif_size // 2 - gch // 2 : gif_size // 2 + gch // 2, gif_size - 30 - gcw : gif_size - 30
        ] = cv2.resize(raw_frames["Cam_Right"], (gcw, gch))
        _draw_pill(cam_bg, "Fisheye", (24, 34), scale=0.7)
        _draw_topdown_car_badge(cam_bg, gif_size // 2, gif_size // 2)

        bev_bg = cv2.resize(bev, (gif_size, gif_size))
        _draw_pill(bev_bg, "2D BEV (+/-5 m)", (24, 34), scale=0.7)
        bowl_bg = cv2.resize(bowl, (gif_size, gif_size))
        _draw_pill(bowl_bg, "3D Bowl Texture (+/-10 m)", (24, 34), scale=0.7)

        frames = []
        imgs = [cam_bg, bev_bg, bowl_bg]
        for i, curr in enumerate(imgs):
            nxt = imgs[(i + 1) % len(imgs)]
            for _ in range(12):
                frames.append(_np_to_pil(curr))
            for alpha_int in range(1, 6):
                alpha = alpha_int / 6.0
                frames.append(_np_to_pil(cv2.addWeighted(curr, 1 - alpha, nxt, alpha, 0)))

        gif_path = os.path.join(out_dir, "animation.gif")
        frames[0].save(
            gif_path, format="GIF", append_images=frames[1:], save_all=True, duration=150, loop=0
        )
        print(f"Saved -> {gif_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate docs comparison image and animation GIF.")
    parser.add_argument("--source", choices=("parking", "sample"), default="parking")
    parser.add_argument("--frame-idx", type=int, default=12, help="Frame index for --source parking")
    parser.add_argument("--demo-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--write-gif", action="store_true", help="Also regenerate animation.gif")
    args = parser.parse_args(argv)
    generate_visuals(
        source=args.source,
        demo_dir=args.demo_dir,
        out_dir=args.out_dir,
        frame_idx=args.frame_idx,
        write_gif=args.write_gif,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
