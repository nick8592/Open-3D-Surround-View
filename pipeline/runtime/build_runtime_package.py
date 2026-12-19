"""Build a deployable runtime package from the offline float LUTs.

Converts the BEV or bowl LUTs into the fixed-point format (``svm.lut_fixed``),
writes ``lut.svmlut`` with a CRC32 trailer, and writes ``manifest.json`` that
binds the package to the exact calibration (SHA-256 fingerprint), vehicle id,
surface, and geometry it was built for. The Python runtime and the C++ runtime
both load this package.

Example::

    python pipeline/runtime/build_runtime_package.py --data-dir demo/workspace --surface bowl
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm import __version__
from svm.artifacts import calibration_fingerprint, write_runtime_package
from svm.io import ProjectPaths, load_extrinsic, load_intrinsics, load_lut
from svm.lut_fixed import build_fixed_luts, compose_fixed_reference, memory_bytes_per_camera


def _geometry(surface: str) -> dict:
    if surface == "bev":
        return {
            "x_range_m": list(config.X_RANGE),
            "y_range_m": list(config.Y_RANGE),
            "pixels_per_meter": config.PIXELS_PER_METER,
        }
    return {
        "x_range_m": list(config.BOWL_X_RANGE),
        "y_range_m": list(config.BOWL_Y_RANGE),
        "pixels_per_meter": config.BOWL_PIXELS_PER_METER,
        "flat_rect_m": [config.BOWL_FLAT_RECT_X, config.BOWL_FLAT_RECT_Y],
        "flat_margin_m": config.BOWL_FLAT_MARGIN,
        "steepness": config.BOWL_STEEPNESS,
        "uv_mode": config.BOWL_UV_MODE,
    }


def build_runtime_package(
    data_dir: str | None = None,
    surface: str = "bowl",
    vehicle_id: str = config.VEHICLE_ID,
    out_dir: str | None = None,
) -> dict:
    if surface not in ("bev", "bowl"):
        raise ValueError("surface must be 'bev' or 'bowl'")
    paths = ProjectPaths.default(data_dir)
    cams = list(config.CAMERA_NAMES)
    if surface == "bev":
        luts = {c: load_lut(os.path.join(paths.bev_luts_dir, f"lut_{c}.npz")) for c in cams}
    else:
        luts = {c: load_lut(os.path.join(paths.bowl_luts_dir, f"lut_bowl_{c}.npz")) for c in cams}

    K, D = load_intrinsics(paths.intrinsic_params_npz)
    extrinsics = {c: load_extrinsic(paths.extrinsic_npz(c)) for c in cams}
    sizes = {c: [int(v) for v in luts[c]["image_size"]] for c in cams}
    fingerprint = calibration_fingerprint(K, D, extrinsics, sizes)

    package = build_fixed_luts(luts, cams)
    out = out_dir or os.path.join(paths.data_dir, "runtime", surface)
    manifest = write_runtime_package(
        out,
        package,
        vehicle_id=vehicle_id,
        surface=surface,
        calibration_sha256=fingerprint,
        geometry=_geometry(surface),
        tool_version=__version__,
    )

    mem = memory_bytes_per_camera(package["height"], package["width"])
    _, blind = compose_fixed_reference(package, {c: np.zeros((s[1], s[0], 3), np.uint8) for c, s in sizes.items()})
    print(f"[runtime] package -> {out}")
    print(f"[runtime] vehicle={vehicle_id} surface={surface} output={package['width']}x{package['height']}")
    print(f"[runtime] calibration sha256 {fingerprint[:16]}...")
    print(
        f"[runtime] LUT {manifest['files']['lut.svmlut']['bytes'] / 1e6:.1f} MB "
        f"({mem['fixed_point'] / 1e6:.1f} MB/camera fixed vs {mem['float32'] / 1e6:.1f} MB/camera float32); "
        f"nominal blind area {blind.mean() * 100:.1f}%"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--surface", choices=("bev", "bowl"), default="bowl")
    ap.add_argument("--vehicle-id", default=config.VEHICLE_ID)
    ap.add_argument("--out", default=None, help="output directory (default: <data-dir>/runtime/<surface>)")
    args = ap.parse_args()
    build_runtime_package(args.data_dir, args.surface, args.vehicle_id, args.out)


if __name__ == "__main__":
    main()
