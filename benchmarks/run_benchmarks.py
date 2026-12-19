"""Reproducible CPU vs. GPU parity verification and throughput benchmark.

Measures:
1. Exact photometric parity between CPU 3D bowl texture (``bowl_texture.png``)
   and OpenGL 3.3 Core orthographic unlit top-down render at matching resolution
   (using ``GL_NEAREST`` LUT sampling, texel-center UVs, and ``uEnableLighting=0``).
   Scope: an orthographic top-down view projects Z away, so this checks the
   shader's LUT sampling, gain and blending logic against the CPU path. It does
   NOT validate the 3D surface geometry or the perspective view.
2. Real throughput benchmarks:
   - CPU 2D BEV (LUT remap + blend)
   - CPU 3D Bowl texture (LUT remap + blend)
   - GPU OpenGL static draw-only (warm-up + glFinish)
   - GPU OpenGL per-frame texture upload + draw (glTexSubImage2D + glFinish)
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time

import cv2
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from demo.demo import run_demo
from pipeline.bev_2d.render_bev import render_bev
from pipeline.bowl_3d.render_bowl import render_bowl
from pipeline.gpu_render.export_gpu_assets import export_gpu_assets
from svm.geometry import make_bev_grid
from svm.io import ProjectPaths, save_json
from svm.metrics import compare_images


def _try_gpu_benchmark(workspace: str, num_frames: int) -> dict:
    try:
        from pipeline.gpu_render.render_bowl_opengl import render_gpu_bowl
    except Exception as exc:
        return {"available": False, "error": str(exc)}

    try:
        static_res = render_gpu_bowl(
            data_dir=workspace,
            num_frames=num_frames,
            unlit=False,
            top_down=False,
            upload_per_frame=False,
            width=1280,
            height=720,
        )
        upload_res = render_gpu_bowl(
            data_dir=workspace,
            num_frames=num_frames,
            unlit=False,
            top_down=False,
            upload_per_frame=True,
            width=1280,
            height=720,
        )
        pbo_res = render_gpu_bowl(
            data_dir=workspace,
            num_frames=num_frames,
            unlit=False,
            top_down=False,
            upload_per_frame=True,
            use_pbo=True,
            width=1280,
            height=720,
        )
        online_res = render_gpu_bowl(
            data_dir=workspace,
            num_frames=num_frames,
            unlit=False,
            top_down=False,
            upload_per_frame=True,
            use_pbo=True,
            online_gain=True,
            width=1280,
            height=720,
        )
        topdown_res = render_gpu_bowl(
            data_dir=workspace,
            num_frames=5,
            unlit=True,
            top_down=True,
            upload_per_frame=False,
            width=config.BOWL_TEX_WIDTH,
            height=config.BOWL_TEX_HEIGHT,
        )
        return {
            "available": True,
            "renderer": static_res["renderer"],
            "static_draw_fps": static_res["fps"],
            "upload_and_draw_fps": upload_res["fps"],
            "pbo_upload_and_draw_fps": pbo_res["fps"],
            "pbo_online_gain_fps": online_res["fps"],
            "topdown_unlit_path": topdown_res["output_path"],
            "preview_path": upload_res["output_path"],
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def run_benchmarks(
    workspace: str | None = None,
    cpu_frames: int = 30,
    gpu_frames: int = 60,
    out_json: str | None = None,
    reuse_workspace: bool = False,
) -> dict:
    ws = os.path.abspath(workspace or os.path.join(BASE_DIR, "demo", "workspace"))
    paths = ProjectPaths.default(ws)
    # Rebuild by default: stale assets from an older config silently produce
    # parity numbers for the wrong geometry.
    if not reuse_workspace or not os.path.exists(paths.gpu_meta_json):
        run_demo(workspace_dir=ws, output_dir=os.path.join(BASE_DIR, "demo"))

    print("=== Running CPU Benchmarks ===")
    _, cpu_bev_fps = render_bev(data_dir=ws, num_frames=cpu_frames)
    _, cpu_bowl_fps = render_bowl(data_dir=ws, num_frames=cpu_frames)
    _, cpu_bowl_online_fps = render_bowl(data_dir=ws, num_frames=cpu_frames, online_gain=True)
    _, cpu_bowl_mb_fps = render_bowl(
        data_dir=ws, num_frames=max(8, cpu_frames // 3), blend_mode="multiband"
    )

    print("\n=== Running GPU Benchmarks & CPU-GPU Parity ===")
    gpu_info = _try_gpu_benchmark(ws, num_frames=gpu_frames)

    parity = None
    parity_f16 = None
    if gpu_info.get("available"):
        cpu_tex = cv2.imread(paths.bowl_texture_path)
        gpu_tex = cv2.imread(gpu_info["topdown_unlit_path"])
        if cpu_tex is not None and gpu_tex is not None and cpu_tex.shape == gpu_tex.shape:
            # Compare inside the valid polar bowl radius (avoid outer mesh clip edge).
            # Also exclude unobserved center car footprint (total weight == 0), where
            # OpenGL shows its clear color (20, 20, 26) while CPU outputs (0, 0, 0).
            X, Y = make_bev_grid(
                config.BOWL_TEX_WIDTH, config.BOWL_TEX_HEIGHT, config.BOWL_X_RANGE, config.BOWL_Y_RANGE
            )
            blend_mask = np.fromfile(
                os.path.join(paths.gpu_assets_dir, "blend_mask.bin"), dtype=np.float32
            ).reshape(config.BOWL_TEX_HEIGHT, config.BOWL_TEX_WIDTH, 4)
            observed_mask = (np.hypot(X, Y) <= (config.BOWL_MAX_RADIUS - 0.3)) & (
                blend_mask.sum(axis=2) > 1e-3
            )
            parity = compare_images(cpu_tex, gpu_tex, mask=observed_mask)
            print(
                f"\nCPU vs GPU Parity (float32, {parity['pixels']} px):\n"
                f"  MAE={parity['mae_255']:.3f}/255  RMSE={parity['rmse_255']:.3f}/255  "
                f"P99={parity['p99_abs_diff']:.1f}  Max={parity['max_abs_diff']:.1f}  "
                f"PSNR={parity['psnr_db']:.2f} dB  SSIM={parity['ssim']:.5f}"
            )
            diff_vis = cv2.applyColorMap(
                np.clip(np.abs(cpu_tex.astype(np.float32) - gpu_tex.astype(np.float32)).mean(axis=2) * 10.0, 0, 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO,
            )
            diff_vis[~observed_mask] = (0, 0, 0)
            diff_path = os.path.join(paths.gpu_debug_dir, "cpu_gpu_parity_diff_10x.png")
            cv2.imwrite(diff_path, diff_vis)
            parity["diff_heatmap_10x_path"] = diff_path

            # Also verify float16 GPU LUT quantization parity, then restore float32 assets
            from pipeline.gpu_render.render_bowl_opengl import render_gpu_bowl

            export_gpu_assets(data_dir=ws, lut_precision="float16")
            td_f16 = render_gpu_bowl(
                data_dir=ws,
                num_frames=3,
                unlit=True,
                top_down=True,
                upload_per_frame=False,
                width=config.BOWL_TEX_WIDTH,
                height=config.BOWL_TEX_HEIGHT,
            )
            gpu_f16 = cv2.imread(td_f16["output_path"])
            if gpu_f16 is not None and gpu_f16.shape == cpu_tex.shape:
                parity_f16 = compare_images(cpu_tex, gpu_f16, mask=observed_mask)
                print(
                    f"CPU vs GPU Parity (float16, {parity_f16['pixels']} px):\n"
                    f"  MAE={parity_f16['mae_255']:.3f}/255  RMSE={parity_f16['rmse_255']:.3f}/255  "
                    f"PSNR={parity_f16['psnr_db']:.2f} dB  SSIM={parity_f16['ssim']:.5f}"
                )
            export_gpu_assets(data_dir=ws, lut_precision="float32")

    results = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "config": {
            "bev_resolution": [config.BEV_WIDTH, config.BEV_HEIGHT],
            "bowl_texture_resolution": [config.BOWL_TEX_WIDTH, config.BOWL_TEX_HEIGHT],
            "pixels_per_meter": config.PIXELS_PER_METER,
            "bowl_max_radius": config.BOWL_MAX_RADIUS,
            "bowl_rings": config.BOWL_NUM_RINGS,
            "bowl_slices": config.BOWL_NUM_SLICES,
            "gpu_preview_resolution": [1280, 720],
        },
        "cpu": {
            "frames": cpu_frames,
            "bev_2d_fps": round(cpu_bev_fps, 2),
            "bowl_3d_tex_fps": round(cpu_bowl_fps, 2),
            "bowl_3d_online_gain_fps": round(cpu_bowl_online_fps, 2),
            "bowl_3d_multiband_fps": round(cpu_bowl_mb_fps, 2),
        },
        "gpu": gpu_info,
        "cpu_gpu_parity": parity,
        "cpu_gpu_parity_float16": parity_f16,
    }

    # Store repo-relative paths so the committed report carries no machine-specific paths
    def _rel(path):
        return os.path.relpath(path, BASE_DIR) if isinstance(path, str) and os.path.isabs(path) else path

    for key in ("topdown_unlit_path", "preview_path"):
        if key in gpu_info:
            gpu_info[key] = _rel(gpu_info[key])
    if parity and "diff_heatmap_10x_path" in parity:
        parity["diff_heatmap_10x_path"] = _rel(parity["diff_heatmap_10x_path"])

    out_path = os.path.abspath(out_json or os.path.join(BASE_DIR, "benchmarks", "results.json"))
    save_json(out_path, results)
    print(f"\nSaved benchmark report -> {out_path}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run CPU/GPU surround-view benchmarks and parity check.")
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--cpu-frames", type=int, default=30)
    parser.add_argument("--gpu-frames", type=int, default=60)
    parser.add_argument("--out", default=None, help="Output JSON path (default: benchmarks/results.json)")
    parser.add_argument(
        "--reuse-workspace",
        action="store_true",
        help="Skip regenerating demo/workspace assets (only if config is unchanged)",
    )
    args = parser.parse_args(argv)
    run_benchmarks(
        workspace=args.workspace,
        cpu_frames=args.cpu_frames,
        gpu_frames=args.gpu_frames,
        out_json=args.out,
        reuse_workspace=args.reuse_workspace,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
