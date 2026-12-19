"""Export current calibrated parameters and images into data/sample/."""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import yaml

DEMO_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(DEMO_DIR, ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.io import ProjectPaths, load_extrinsic, load_intrinsics


def export_sample(data_dir: str | None = None, out_dir: str | None = None, jpeg_quality: int = 90) -> str:
    paths = ProjectPaths.default(data_dir)
    out_dir = os.path.abspath(out_dir or paths.sample_dir)
    os.makedirs(out_dir, exist_ok=True)

    K, D = load_intrinsics(paths.intrinsic_params_npz)
    yaml_data = {"intrinsic": {"K": K.tolist(), "D": D.tolist()}, "extrinsic": {}}

    images_dir = paths.resolve_stitch_images_dir(prefer_eval=True)
    for simple_name, full_name in config.SAMPLE_CAMERA_MAP.items():
        rvec, tvec = load_extrinsic(paths.extrinsic_npz(full_name))
        yaml_data["extrinsic"][simple_name] = {
            "rvec": rvec.tolist(),
            "tvec": tvec.tolist(),
        }
        img_path = os.path.join(images_dir, f"{full_name}.png")
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Missing camera image: {img_path}")
        # Keep native capture resolution (e.g. 1920x1536 in the bundled sample)
        out_img = os.path.join(out_dir, f"{simple_name}.jpg")
        cv2.imwrite(out_img, img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

    yaml_path = os.path.join(out_dir, "calibration.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, default_flow_style=None)

    print(f"Exported sample dataset -> {out_dir}")
    return yaml_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export calibrated data to data/sample/.")
    parser.add_argument("--data-dir", default=None, help="Source data directory (default: ./data)")
    parser.add_argument("--out-dir", default=None, help="Output sample directory (default: data/sample)")
    args = parser.parse_args(argv)
    export_sample(data_dir=args.data_dir, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
