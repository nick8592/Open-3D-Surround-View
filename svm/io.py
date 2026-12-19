"""Path management and asset I/O utilities."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass(frozen=True)
class ProjectPaths:
    """Centralized path layout rooted at a configurable data directory."""

    data_dir: str

    @classmethod
    def default(cls, data_dir: Optional[str] = None) -> "ProjectPaths":
        if data_dir is None:
            data_dir = os.path.join(PROJECT_ROOT, "data")
        return cls(data_dir=os.path.abspath(data_dir))

    @property
    def sample_dir(self) -> str:
        return os.path.join(PROJECT_ROOT, "data", "sample")

    @property
    def intrinsic_images_dir(self) -> str:
        return os.path.join(self.data_dir, "calibration", "intrinsic", "images")

    @property
    def intrinsic_debug_dir(self) -> str:
        return os.path.join(self.data_dir, "calibration", "intrinsic", "debug")

    @property
    def intrinsic_params_dir(self) -> str:
        return os.path.join(self.data_dir, "calibration", "intrinsic", "params")

    @property
    def intrinsic_params_npz(self) -> str:
        return os.path.join(self.intrinsic_params_dir, "intrinsic_params.npz")

    @property
    def intrinsic_params_xml(self) -> str:
        return os.path.join(self.intrinsic_params_dir, "intrinsic_params.xml")

    @property
    def extrinsic_images_dir(self) -> str:
        return os.path.join(self.data_dir, "calibration", "extrinsic", "images")

    @property
    def extrinsic_eval_images_dir(self) -> str:
        return os.path.join(self.data_dir, "calibration", "extrinsic", "images_eval")

    @property
    def extrinsic_debug_dir(self) -> str:
        return os.path.join(self.data_dir, "calibration", "extrinsic", "debug")

    @property
    def extrinsic_params_dir(self) -> str:
        return os.path.join(self.data_dir, "calibration", "extrinsic", "params")

    def extrinsic_npz(self, cam_name: str) -> str:
        return os.path.join(self.extrinsic_params_dir, f"extrinsic_{cam_name}.npz")

    def extrinsic_xml(self, cam_name: str) -> str:
        return os.path.join(self.extrinsic_params_dir, f"extrinsic_{cam_name}.xml")

    @property
    def extrinsics_all_npz(self) -> str:
        return os.path.join(self.extrinsic_params_dir, "extrinsics_all.npz")

    @property
    def bev_dir(self) -> str:
        return os.path.join(self.data_dir, "bev_2d")

    @property
    def bev_debug_dir(self) -> str:
        return os.path.join(self.bev_dir, "debug")

    @property
    def bev_luts_dir(self) -> str:
        return os.path.join(self.bev_dir, "luts")

    @property
    def bowl_dir(self) -> str:
        return os.path.join(self.data_dir, "bowl_3d")

    @property
    def bowl_debug_dir(self) -> str:
        return os.path.join(self.bowl_dir, "debug")

    @property
    def bowl_luts_dir(self) -> str:
        return os.path.join(self.bowl_dir, "luts")

    @property
    def bowl_obj_path(self) -> str:
        return os.path.join(self.bowl_dir, "svm_pure_bowl.obj")

    @property
    def bowl_mtl_path(self) -> str:
        return os.path.join(self.bowl_dir, "svm_pure_bowl.mtl")

    @property
    def bowl_texture_path(self) -> str:
        return os.path.join(self.bowl_dir, "bowl_texture.png")

    @property
    def gpu_assets_dir(self) -> str:
        return os.path.join(self.data_dir, "gpu_assets")

    @property
    def gpu_debug_dir(self) -> str:
        return os.path.join(self.gpu_assets_dir, "debug")

    @property
    def gpu_meta_json(self) -> str:
        return os.path.join(self.gpu_assets_dir, "meta.json")

    @property
    def gpu_meta_txt(self) -> str:
        return os.path.join(self.gpu_assets_dir, "meta.txt")

    def resolve_stitch_images_dir(self, prefer_eval: bool = False) -> str:
        """Return eval images directory if requested and populated, else standard images."""
        if prefer_eval and os.path.isdir(self.extrinsic_eval_images_dir):
            has_imgs = any(
                f.lower().endswith((".png", ".jpg", ".jpeg"))
                for f in os.listdir(self.extrinsic_eval_images_dir)
            )
            if has_imgs:
                return self.extrinsic_eval_images_dir
        return self.extrinsic_images_dir


def save_intrinsics(
    npz_path: str,
    K: np.ndarray,
    D: np.ndarray,
    rms: Optional[float] = None,
    image_size: Optional[Tuple[int, int]] = None,
    xml_path: Optional[str] = None,
) -> None:
    """Save intrinsic calibration parameters to NPZ (and optionally OpenCV XML)."""
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "K": np.asarray(K, dtype=np.float64),
        "D": np.asarray(D, dtype=np.float64).reshape(4, 1),
    }
    if rms is not None:
        payload["rms"] = np.array(rms, dtype=np.float64)
    if image_size is not None:
        payload["image_size"] = np.array(image_size, dtype=np.int32)
    np.savez(npz_path, **payload)

    if xml_path is not None:
        os.makedirs(os.path.dirname(xml_path), exist_ok=True)
        fs = cv2.FileStorage(xml_path, cv2.FILE_STORAGE_WRITE)
        fs.write("K", payload["K"])
        fs.write("D", payload["D"])
        if rms is not None:
            fs.write("RMS", float(rms))
        if image_size is not None:
            fs.write("image_width", int(image_size[0]))
            fs.write("image_height", int(image_size[1]))
        fs.release()


def load_intrinsics(npz_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load camera matrix K (3x3) and equidistant distortion D (4x1)."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Intrinsic parameters not found: {npz_path}")
    with np.load(npz_path) as data:
        K = np.asarray(data["K"], dtype=np.float64)
        D = np.asarray(data["D"], dtype=np.float64).reshape(4, 1)
    return K, D


def save_extrinsic(
    npz_path: str,
    rvec: np.ndarray,
    tvec: np.ndarray,
    xml_path: Optional[str] = None,
) -> None:
    """Save single-camera extrinsic parameters (world -> camera)."""
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    rvec_arr = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tvec_arr = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    np.savez(npz_path, rvec=rvec_arr, tvec=tvec_arr)

    if xml_path is not None:
        os.makedirs(os.path.dirname(xml_path), exist_ok=True)
        fs = cv2.FileStorage(xml_path, cv2.FILE_STORAGE_WRITE)
        fs.write("rvec", rvec_arr)
        fs.write("tvec", tvec_arr)
        fs.release()


def save_extrinsics_all(
    npz_path: str, extrinsics: Mapping[str, Tuple[np.ndarray, np.ndarray]]
) -> None:
    """Save all camera extrinsics with flat keys (readable with allow_pickle=False)."""
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    flat: Dict[str, np.ndarray] = {}
    for cam, (rvec, tvec) in extrinsics.items():
        flat[f"{cam}_rvec"] = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        flat[f"{cam}_tvec"] = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    np.savez(npz_path, **flat)


def load_extrinsics_all(npz_path: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load flat-key extrinsics archive without requiring pickle."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Extrinsics archive not found: {npz_path}")
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with np.load(npz_path, allow_pickle=False) as data:
        cams = sorted({k[:-5] for k in data.files if k.endswith("_rvec")})
        for cam in cams:
            t_key = f"{cam}_tvec"
            if t_key in data.files:
                out[cam] = (
                    np.asarray(data[f"{cam}_rvec"], dtype=np.float64).reshape(3, 1),
                    np.asarray(data[t_key], dtype=np.float64).reshape(3, 1),
                )
    return out


def load_extrinsic(npz_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load single-camera extrinsic parameters (rvec, tvec)."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Extrinsic parameters not found: {npz_path}")
    with np.load(npz_path) as data:
        rvec = np.asarray(data["rvec"], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(data["tvec"], dtype=np.float64).reshape(3, 1)
    return rvec, tvec


def load_sample_yaml(yaml_path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Load K, D, and {simple_cam_name: (rvec, tvec)} from sample calibration YAML."""
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"Sample calibration YAML not found: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        calib = yaml.safe_load(f)
    K = np.asarray(calib["intrinsic"]["K"], dtype=np.float64)
    D = np.asarray(calib["intrinsic"]["D"], dtype=np.float64).reshape(4, 1)
    extrinsics: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for cam, entry in calib["extrinsic"].items():
        rvec = np.asarray(entry["rvec"], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(entry["tvec"], dtype=np.float64).reshape(3, 1)
        extrinsics[cam] = (rvec, tvec)
    return K, D, extrinsics


def save_lut(
    lut_path: str,
    map_x: np.ndarray,
    map_y: np.ndarray,
    weight: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    image_size: Optional[Tuple[int, int]] = None,
    gain: Optional[np.ndarray] = None,
) -> None:
    """Save a camera stitching LUT in compressed NPZ format.

    ``gain`` is the per-channel BGR photometric gain solved at stitching time.
    Real-time renderers (CPU and GPU) multiply each sampled camera colour by it,
    so gain compensation applies to every frame, not just the static preview.
    """
    os.makedirs(os.path.dirname(lut_path), exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "map_x": np.asarray(map_x, dtype=np.float32),
        "map_y": np.asarray(map_y, dtype=np.float32),
        "weight": np.asarray(weight, dtype=np.float32),
    }
    if valid_mask is not None:
        payload["valid_mask"] = np.asarray(valid_mask, dtype=np.uint8)
    if image_size is not None:
        payload["image_size"] = np.array(image_size, dtype=np.int32)
    payload["gain"] = (
        np.ones(3, dtype=np.float32)
        if gain is None
        else np.broadcast_to(np.asarray(gain, dtype=np.float32).ravel(), (3,)).copy()
    )
    np.savez_compressed(lut_path, **payload)


def load_lut(lut_path: str) -> Dict[str, np.ndarray]:
    """Load a camera stitching LUT dictionary."""
    if not os.path.exists(lut_path):
        raise FileNotFoundError(f"LUT not found: {lut_path}")
    with np.load(lut_path) as data:
        lut: Dict[str, np.ndarray] = {
            "map_x": np.asarray(data["map_x"], dtype=np.float32),
            "map_y": np.asarray(data["map_y"], dtype=np.float32),
            "weight": np.asarray(data["weight"], dtype=np.float32),
        }
        if "valid_mask" in data.files:
            lut["valid_mask"] = np.asarray(data["valid_mask"], dtype=bool)
        if "image_size" in data.files:
            lut["image_size"] = np.asarray(data["image_size"], dtype=np.int32)
        lut["gain"] = (
            np.asarray(data["gain"], dtype=np.float32).reshape(3)
            if "gain" in data.files
            else np.ones(3, dtype=np.float32)
        )
    return lut


def load_camera_images(
    images_dir: str, cameras: Iterable[str]
) -> Dict[str, np.ndarray]:
    """Load available camera images (.png or .jpg) from a directory."""
    images: Dict[str, np.ndarray] = {}
    for cam in cameras:
        for ext in (".png", ".jpg", ".jpeg"):
            path = os.path.join(images_dir, f"{cam}{ext}")
            if os.path.exists(path):
                img = cv2.imread(path)
                if img is not None:
                    images[cam] = img
                    break
    return images


def save_json(path: str, data: Mapping[str, object]) -> None:
    """Write formatted JSON metadata."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> Dict[str, object]:
    """Load JSON metadata."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_obj(
    obj_path: str,
    mtl_path: str,
    texture_filename: str,
    vertices: np.ndarray,
    uvs: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    object_name: str = "SVM_Pure_Bowl",
    material_name: str = "BowlTexture",
) -> None:
    """Export a triangulated mesh with vertices, UVs, and normals to Wavefront OBJ/MTL."""
    os.makedirs(os.path.dirname(obj_path), exist_ok=True)
    mtl_basename = os.path.basename(mtl_path)

    with open(mtl_path, "w", encoding="utf-8") as f:
        f.write(f"newmtl {material_name}\n")
        f.write("Ka 1.000000 1.000000 1.000000\n")
        f.write("Kd 1.000000 1.000000 1.000000\n")
        f.write(f"map_Kd {texture_filename}\n")

    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(f"mtllib {mtl_basename}\n")
        f.write(f"o {object_name}\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for uv in uvs:
            f.write(f"vt {uv[0]:.6f} {uv[1]:.6f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        f.write(f"usemtl {material_name}\n")
        f.write("s 1\n")
        for tri in faces:
            a, b, c = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
            f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")


def load_obj(filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load Wavefront OBJ into interleaved (x,y,z,u,v,nx,ny,nz) float32 vertices and uint32 indices.

    Properly handles arbitrary v/vt/vn index triplets and n-gon fan triangulation.
    """
    raw_v = []
    raw_vt = []
    raw_vn = []

    unique_map: Dict[Tuple[int, int, int], int] = {}
    interleaved = []
    indices = []

    def _resolve_index(token: str, count: int) -> int:
        if not token:
            return -1
        idx = int(token)
        return idx - 1 if idx > 0 else count + idx

    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                raw_v.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                raw_vt.append((float(parts[1]), float(parts[2])))
            elif line.startswith("vn "):
                parts = line.split()
                raw_vn.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                tokens = line.split()[1:]
                face_ids = []
                for tok in tokens:
                    segs = tok.split("/")
                    vi = _resolve_index(segs[0], len(raw_v))
                    ti = _resolve_index(segs[1], len(raw_vt)) if len(segs) > 1 else -1
                    ni = _resolve_index(segs[2], len(raw_vn)) if len(segs) > 2 else -1
                    key = (vi, ti, ni)
                    if key not in unique_map:
                        unique_map[key] = len(interleaved) // 8
                        pos = raw_v[vi]
                        uv = raw_vt[ti] if 0 <= ti < len(raw_vt) else (0.0, 0.0)
                        nrm = raw_vn[ni] if 0 <= ni < len(raw_vn) else (0.0, 0.0, 1.0)
                        interleaved.extend([*pos, *uv, *nrm])
                    face_ids.append(unique_map[key])
                # Fan triangulation for quads / polygons
                for k in range(1, len(face_ids) - 1):
                    indices.extend([face_ids[0], face_ids[k], face_ids[k + 1]])

    return (
        np.asarray(interleaved, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
    )
