"""Render a production-style dynamic parking maneuver in split-screen OpenGL.

Combines:
- Kinematically exact Ackermann reverse-parking trajectory into a covered bay
- Real-time exposure shadow drift (Cam_Back dropping to 0.63x in stall shadow)
- Live sparse OnlineGainCompensator driving shader uGain[4] per frame
- Double-buffered PBO upload + 3D vehicle chassis + Ackermann trajectories
- Split-screen infotainment layout (left: orthographic 360, right: 3D chase)

Exports ``docs/images/parking_maneuver_split.gif`` (or custom path) without Blender.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline.bowl_3d.build_bowl import build_and_save
from pipeline.bowl_3d.stitching_bowl import stitch_bowl
from pipeline.gpu_render.export_gpu_assets import export_gpu_assets
from pipeline.gpu_render.render_bowl_opengl import GPUBowlSession
from svm.io import ProjectPaths, save_extrinsic, save_intrinsics
from svm.synthetic import render_parking_maneuver_sequence


def _draw_hud_pill(
    img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.56
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
    x, y = org
    overlay = img.copy()
    cv2.rectangle(
        overlay, (x - 8, y - th - 6), (x + tw + 8, y + baseline + 6), (14, 18, 24), -1
    )
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, img)
    cv2.putText(img, text, (x, y), font, scale, (235, 242, 248), 1, cv2.LINE_AA)


def run_parking_demo(
    num_frames: int = 24,
    out_gif: str | None = None,
    width: int = 1280,
    height: int = 640,
) -> dict:
    out_path = os.path.abspath(
        out_gif or os.path.join(BASE_DIR, "docs", "images", "parking_maneuver_split.gif")
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print(f"Synthesizing {num_frames}-frame Ackermann reverse-parking sequence...")
    K, D, extrinsics, seq = render_parking_maneuver_sequence(
        num_frames=num_frames, img_w=800, img_h=600
    )

    with tempfile.TemporaryDirectory(prefix="svm_parking_") as tmp:
        paths = ProjectPaths.default(tmp)
        save_intrinsics(paths.intrinsic_params_npz, K, D)
        os.makedirs(paths.extrinsic_eval_images_dir, exist_ok=True)
        for cam, (rvec, tvec) in extrinsics.items():
            save_extrinsic(paths.extrinsic_npz(cam), rvec, tvec)
            cv2.imwrite(
                os.path.join(paths.extrinsic_eval_images_dir, f"{cam}.png"),
                seq[0]["frames_bgr"][cam],
            )

        build_and_save(data_dir=tmp)
        stitch_bowl(data_dir=tmp, blend_mode="seam_feather", gain_comp=False)
        export_gpu_assets(data_dir=tmp, lut_precision="float16")

        pil_frames = []
        t0 = time.perf_counter()
        with GPUBowlSession(
            data_dir=tmp,
            width=width,
            height=height,
            use_pbo=True,
            online_gain=True,
            show_car=True,
            topdown_half_extent_m=6.0,
        ) as sess:
            for item in seq:
                sess.draw_frame(
                    frame_idx=int(item["frame_idx"]),
                    bgr_frames=item["frames_bgr"],
                    do_upload=True,
                    view_mode="split",
                    steer_deg=float(item["steering_deg"]),
                    reverse=True,
                )
                bgr = sess.read_bgr()
                half_w = width // 2
                cv2.line(bgr, (half_w, 0), (half_w, height), (48, 56, 68), 2)

                rear_g = float(sess.gain_tracker.gains["Cam_Back"][0]) if sess.gain_tracker else 1.0
                _draw_hud_pill(bgr, "360 TOP-DOWN (AVM)", (20, 30), scale=0.54)
                _draw_hud_pill(bgr, "3D BOWL CHASE + ACKERMANN", (half_w + 20, 30), scale=0.54)
                _draw_hud_pill(
                    bgr,
                    f"GEAR: R  |  Steer: {item['steering_deg']:+5.1f} deg  |  "
                    f"Cam_Back Exp: {item['exposures']['Cam_Back']:.2f}x -> Online Gain: {rear_g:.2f}x",
                    (20, height - 18),
                    scale=0.52,
                )
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pil_frames.append(Image.fromarray(cv2.resize(rgb, (960, 480))))
        elapsed = time.perf_counter() - t0

        pil_frames[0].save(
            out_path,
            format="GIF",
            append_images=pil_frames[1:] + pil_frames[-4:],
            save_all=True,
            duration=110,
            loop=0,
        )
        print(f"Rendered {num_frames} split-screen GPU frames in {elapsed:.2f}s -> {out_path}")
        return {"gif_path": out_path, "frames": num_frames, "render_elapsed_s": elapsed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render production parking maneuver split-screen GIF.")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    run_parking_demo(num_frames=args.frames, out_gif=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
