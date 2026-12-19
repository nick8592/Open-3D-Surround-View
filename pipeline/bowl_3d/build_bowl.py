"""Build the 3D bowl Wavefront OBJ/MTL mesh.

Uses the exact same rounded-rectangle surface function ``svm.geometry.bowl_z``
and analytical normals ``svm.geometry.bowl_normals`` as ``stitching_bowl.py``,
with consistent CCW (+Z outward) triangle winding.
"""

from __future__ import annotations

import argparse
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm.geometry import build_bowl_mesh
from svm.io import ProjectPaths, write_obj


def build_and_save(data_dir: str | None = None, uv_mode: str | None = None) -> str:
    paths = ProjectPaths.default(data_dir)
    os.makedirs(paths.bowl_dir, exist_ok=True)
    active_uv = uv_mode or config.BOWL_UV_MODE

    vertices, uvs, normals, faces = build_bowl_mesh(
        max_radius=config.BOWL_MAX_RADIUS,
        num_rings=config.BOWL_NUM_RINGS,
        num_slices=config.BOWL_NUM_SLICES,
        flat_rect_x=config.BOWL_FLAT_RECT_X,
        flat_rect_y=config.BOWL_FLAT_RECT_Y,
        flat_margin=config.BOWL_FLAT_MARGIN,
        steepness=config.BOWL_STEEPNESS,
        x_range=config.BOWL_X_RANGE,
        y_range=config.BOWL_Y_RANGE,
        uv_mode=active_uv,
    )

    write_obj(
        obj_path=paths.bowl_obj_path,
        mtl_path=paths.bowl_mtl_path,
        texture_filename=os.path.basename(paths.bowl_texture_path),
        vertices=vertices,
        uvs=uvs,
        normals=normals,
        faces=faces,
    )

    print(
        f"Generated 3D bowl mesh: {len(vertices)} vertices, {len(faces)} triangles "
        f"(z range [{vertices[:, 2].min():.3f}, {vertices[:, 2].max():.3f}] m)"
    )
    print(f"Saved OBJ -> {paths.bowl_obj_path}")
    return paths.bowl_obj_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build rounded-rectangle 3D bowl OBJ mesh.")
    parser.add_argument("--data-dir", default=None, help="Root data directory (default: ./data)")
    parser.add_argument(
        "--uv-mode",
        choices=("planar_xy", "arc_length"),
        default=None,
        help="Bowl UV parameterization (default: config.BOWL_UV_MODE)",
    )
    args = parser.parse_args(argv)
    build_and_save(data_dir=args.data_dir, uv_mode=args.uv_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
