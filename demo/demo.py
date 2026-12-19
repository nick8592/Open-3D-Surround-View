"""Zero-friction quick-start demo using an isolated workspace.

Runs the 2D BEV, 3D bowl, and GPU asset export stages on ``data/sample/``
inside ``demo/workspace/`` (configurable via ``--workspace``) so user data in
``data/calibration/`` is never overwritten.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import cv2

DEMO_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(DEMO_DIR, ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.io import ProjectPaths, load_sample_yaml, save_extrinsic, save_intrinsics


def _run_step(script_rel: str, extra_args: list[str]) -> None:
    cmd = [sys.executable, os.path.join(BASE_DIR, script_rel), *extra_args]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout.rstrip())
    if result.returncode != 0:
        raise RuntimeError(f"Failed to run {script_rel}:\n{result.stderr}")


def run_demo(workspace_dir: str | None = None, output_dir: str | None = None, gain_comp: bool = False) -> dict:
    workspace = os.path.abspath(workspace_dir or os.path.join(DEMO_DIR, "workspace"))
    out_dir = os.path.abspath(output_dir or DEMO_DIR)
    os.makedirs(out_dir, exist_ok=True)

    paths = ProjectPaths.default(workspace)
    yaml_path = os.path.join(paths.sample_dir, "calibration.yaml")
    K, D, sample_ext = load_sample_yaml(yaml_path)

    print(f"Preparing isolated demo workspace: {workspace}")
    save_intrinsics(paths.intrinsic_params_npz, K, D, xml_path=paths.intrinsic_params_xml)
    os.makedirs(paths.extrinsic_images_dir, exist_ok=True)

    for simple_name, full_name in config.SAMPLE_CAMERA_MAP.items():
        rvec, tvec = sample_ext[simple_name]
        save_extrinsic(
            paths.extrinsic_npz(full_name),
            rvec,
            tvec,
            xml_path=paths.extrinsic_xml(full_name),
        )
        src_img = os.path.join(paths.sample_dir, f"{simple_name}.jpg")
        dst_img = os.path.join(paths.extrinsic_images_dir, f"{full_name}.png")
        img = cv2.imread(src_img)
        if img is None:
            raise FileNotFoundError(f"Missing sample image: {src_img}")
        cv2.imwrite(dst_img, img)

    data_args = ["--data-dir", workspace]
    stitch_args = [*data_args] + (["--gain-comp"] if gain_comp else [])

    _run_step("pipeline/bev_2d/stitching_bev.py", stitch_args)
    _run_step("pipeline/bev_2d/render_bev.py", [*data_args, "--frames", "10"])
    bev_out = os.path.join(out_dir, "demo_bev.png")
    shutil.copy(os.path.join(paths.bev_dir, "realtime_demo_bev.png"), bev_out)

    _run_step("pipeline/bowl_3d/build_bowl.py", data_args)
    _run_step("pipeline/bowl_3d/stitching_bowl.py", stitch_args)
    _run_step("pipeline/bowl_3d/render_bowl.py", [*data_args, "--frames", "10"])
    bowl_out = os.path.join(out_dir, "demo_bowl.png")
    shutil.copy(os.path.join(paths.bowl_dir, "realtime_demo_bowl.png"), bowl_out)

    _run_step("pipeline/gpu_render/export_gpu_assets.py", data_args)

    print(f"\nDemo complete!\n  BEV:       {bev_out}\n  Bowl tex:  {bowl_out}\n  Workspace: {workspace}")
    return {"workspace": workspace, "demo_bev": bev_out, "demo_bowl": bowl_out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated Open-3D-Surround-View quick-start demo.")
    parser.add_argument("--workspace", default=None, help="Isolated data directory (default: demo/workspace)")
    parser.add_argument("--output-dir", default=None, help="Directory for demo PNG outputs (default: demo/)")
    parser.add_argument("--gain-comp", action="store_true", help="Enable photometric gain compensation")
    args = parser.parse_args(argv)
    run_demo(workspace_dir=args.workspace, output_dir=args.output_dir, gain_comp=args.gain_comp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
