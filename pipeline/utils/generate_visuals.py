"""Generate README comparison visual and animated GIF from demo outputs."""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from svm.io import ProjectPaths


def _draw_text_bg(img: np.ndarray, text: str, pos: tuple[int, int], scale: float, thickness: int) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    cv2.rectangle(img, (x - 5, y - th - 5), (x + tw + 5, y + baseline + 5), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness)


def _np_to_pil(cv_img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def generate_visuals(demo_dir: str | None = None, out_dir: str | None = None) -> None:
    paths = ProjectPaths.default()
    demo_dir = os.path.abspath(demo_dir or os.path.join(BASE_DIR, "demo"))
    out_dir = os.path.abspath(out_dir or os.path.join(BASE_DIR, "docs", "images"))
    os.makedirs(out_dir, exist_ok=True)

    front = cv2.imread(os.path.join(paths.sample_dir, "front.jpg"))
    back = cv2.imread(os.path.join(paths.sample_dir, "back.jpg"))
    left = cv2.imread(os.path.join(paths.sample_dir, "left.jpg"))
    right = cv2.imread(os.path.join(paths.sample_dir, "right.jpg"))
    bev = cv2.imread(os.path.join(demo_dir, "demo_bev.png"))
    bowl = cv2.imread(os.path.join(demo_dir, "demo_bowl.png"))

    if any(img is None for img in (front, back, left, right, bev, bowl)):
        raise FileNotFoundError("Missing sample or demo images; run demo/demo.py first.")

    w, h = 320, 240
    empty = np.zeros((h, w, 3), dtype=np.uint8)
    cams_grid = np.vstack(
        [
            np.hstack([empty, cv2.resize(front, (w, h)), empty]),
            np.hstack([cv2.resize(left, (w, h)), empty, cv2.resize(right, (w, h))]),
            np.hstack([empty, cv2.resize(back, (w, h)), empty]),
        ]
    )
    _draw_text_bg(cams_grid, "Fisheye Inputs", (50, 50), 0.9, 2)

    bev_res = cv2.resize(bev, (360, 360))
    bowl_res = cv2.resize(bowl, (360, 360))
    cv2.rectangle(bev_res, (0, 0), (359, 359), (100, 100, 100), 2)
    cv2.rectangle(bowl_res, (0, 0), (359, 359), (100, 100, 100), 2)
    _draw_text_bg(bev_res, "2D BEV", (20, 40), 0.8, 2)
    _draw_text_bg(bowl_res, "3D Bowl Tex", (20, 40), 0.8, 2)

    comparison = np.hstack([cams_grid, np.vstack([bev_res, bowl_res])])
    comp_path = os.path.join(out_dir, "comparison.png")
    cv2.imwrite(comp_path, comparison)

    gif_size = 640
    cam_bg = np.zeros((gif_size, gif_size, 3), dtype=np.uint8)
    cw, ch = 240, 180
    cam_bg[30 : 30 + ch, gif_size // 2 - cw // 2 : gif_size // 2 + cw // 2] = cv2.resize(
        front, (cw, ch)
    )
    cam_bg[gif_size - 30 - ch : gif_size - 30, gif_size // 2 - cw // 2 : gif_size // 2 + cw // 2] = (
        cv2.resize(back, (cw, ch))
    )
    cam_bg[gif_size // 2 - ch // 2 : gif_size // 2 + ch // 2, 30 : 30 + cw] = cv2.resize(
        left, (cw, ch)
    )
    cam_bg[
        gif_size // 2 - ch // 2 : gif_size // 2 + ch // 2, gif_size - 30 - cw : gif_size - 30
    ] = cv2.resize(right, (cw, ch))
    _draw_text_bg(cam_bg, "Fisheye", (30, 40), 0.9, 2)
    cv2.rectangle(
        cam_bg, (gif_size // 2 - 20, gif_size // 2 - 40), (gif_size // 2 + 20, gif_size // 2 + 40), (200, 200, 200), -1
    )

    bev_bg = cv2.resize(bev, (gif_size, gif_size))
    _draw_text_bg(bev_bg, "2D BEV", (30, 40), 0.9, 2)
    bowl_bg = cv2.resize(bowl, (gif_size, gif_size))
    _draw_text_bg(bowl_bg, "3D Bowl Tex", (30, 40), 0.9, 2)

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
    print(f"Saved -> {comp_path}")
    print(f"Saved -> {gif_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate docs comparison image and animation GIF.")
    parser.add_argument("--demo-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    generate_visuals(demo_dir=args.demo_dir, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
