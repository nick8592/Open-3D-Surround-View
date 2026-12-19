"""Versioned, integrity-checked runtime packages bound to a calibration.

A production surround-view ECU must never render with a LUT that was built for
a different calibration, vehicle variant or software version: the picture would
look plausible but be geometrically wrong. A *runtime package* is therefore a
directory with

* ``lut.svmlut`` - the fixed-point LUT (``svm.lut_fixed``) in a little-endian
  binary layout with a CRC32 trailer, readable by the C++ runtime;
* ``manifest.json`` - schema version, vehicle id, the SHA-256 fingerprint of
  the calibration the LUT was built from, geometry parameters, and the SHA-256
  of every payload file.

``load_runtime_package`` verifies all of this and raises ``ArtifactError`` with
a specific reason instead of returning a package that does not match.

Binary layout of ``lut.svmlut`` (version 1, little endian)::

    char[8]  magic = "SVMLUT01"
    u32      version (= 1)
    u32      height, width, n_cams, frac_bits
    n_cams x { char[16] name (NUL padded); u32 img_w, img_h; u16 gain_b, gain_g, gain_r, pad }
    n_cams x { i16 xi[H*W]; i16 yi[H*W]; u8 fx[H*W]; u8 fy[H*W]; u8 w[H*W] }
    u32      crc32 of every preceding byte (zlib polynomial)
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
import zlib
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from svm.lut_fixed import FRAC_BITS

MAGIC = b"SVMLUT01"
FORMAT_VERSION = 1
SCHEMA = "svm-runtime-package/1"
LUT_FILENAME = "lut.svmlut"
MANIFEST_FILENAME = "manifest.json"
_HEADER = struct.Struct("<8sIIIII")
_CAM = struct.Struct("<16sIIHHHH")


class ArtifactError(RuntimeError):
    """Raised when a runtime package is missing, corrupt, or bound to other inputs."""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibration_fingerprint(
    K: np.ndarray,
    D: np.ndarray,
    extrinsics: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    image_sizes: Optional[Mapping[str, Sequence[int]]] = None,
) -> str:
    """SHA-256 over an exact, order-independent encoding of the calibration.

    Floats are encoded with ``float.hex`` so the fingerprint changes for any
    change in value, however small, and never for a change in formatting.
    """

    def enc(a) -> list:
        return [float(v).hex() for v in np.asarray(a, dtype=np.float64).ravel()]

    payload = {
        "K": enc(K),
        "D": enc(D),
        "extrinsics": {
            cam: {"rvec": enc(r), "tvec": enc(t)} for cam, (r, t) in sorted(extrinsics.items())
        },
        "image_sizes": {c: [int(v) for v in s] for c, s in sorted((image_sizes or {}).items())},
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def write_svmlut(path: str, package: Mapping[str, object]) -> int:
    """Serialise a fixed-point package (``svm.lut_fixed.build_fixed_luts``). Returns bytes written."""
    h, w = int(package["height"]), int(package["width"])
    cams = package["cameras"]
    parts = [_HEADER.pack(MAGIC, FORMAT_VERSION, h, w, len(cams), FRAC_BITS)]
    for c in cams:
        name = c["name"].encode()
        if len(name) > 15:
            raise ValueError(f"camera name too long for the format: {c['name']}")
        g = np.asarray(c["gain_q88"], dtype=np.uint16).reshape(3)
        iw, ih = c["image_size"]
        parts.append(_CAM.pack(name.ljust(16, b"\0"), iw, ih, int(g[0]), int(g[1]), int(g[2]), 0))
    for c in cams:
        for key, dt in (("xi", "<i2"), ("yi", "<i2"), ("fx", "u1"), ("fy", "u1"), ("w", "u1")):
            arr = np.ascontiguousarray(np.asarray(c[key]).astype(dt))
            if arr.shape != (h, w):
                raise ValueError(f"{c['name']}.{key} has shape {arr.shape}, expected {(h, w)}")
            parts.append(arr.tobytes())
    body = b"".join(parts)
    data = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def read_svmlut(path: str) -> Dict[str, object]:
    """Parse and verify a ``.svmlut`` file (magic, version, sizes, CRC32)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < _HEADER.size + 4:
        raise ArtifactError(f"{path}: file too short")
    body, (crc,) = data[:-4], struct.unpack("<I", data[-4:])
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise ArtifactError(f"{path}: CRC32 mismatch (file corrupted)")
    magic, version, h, w, n, frac = _HEADER.unpack_from(body, 0)
    if magic != MAGIC:
        raise ArtifactError(f"{path}: bad magic {magic!r}")
    if version != FORMAT_VERSION:
        raise ArtifactError(f"{path}: unsupported format version {version}")
    if frac != FRAC_BITS:
        raise ArtifactError(f"{path}: frac_bits {frac} != {FRAC_BITS}")
    off = _HEADER.size
    cams = []
    for _ in range(n):
        name, iw, ih, gb, gg, gr, _pad = _CAM.unpack_from(body, off)
        off += _CAM.size
        cams.append(
            {
                "name": name.rstrip(b"\0").decode(),
                "image_size": (iw, ih),
                "gain_q88": np.array([gb, gg, gr], dtype=np.uint16),
            }
        )
    px = h * w
    expected = off + n * px * 7
    if len(body) != expected:
        raise ArtifactError(f"{path}: payload is {len(body)} bytes, expected {expected}")
    for c in cams:
        for key, dt, nbytes in (("xi", "<i2", 2), ("yi", "<i2", 2), ("fx", "u1", 1), ("fy", "u1", 1), ("w", "u1", 1)):
            c[key] = np.frombuffer(body, dtype=dt, count=px, offset=off).reshape(h, w).copy()
            off += px * nbytes
    return {"height": h, "width": w, "cameras": cams}


def write_runtime_package(
    out_dir: str,
    package: Mapping[str, object],
    *,
    vehicle_id: str,
    surface: str,
    calibration_sha256: str,
    geometry: Mapping[str, object],
    tool_version: str,
) -> Dict[str, object]:
    """Write ``lut.svmlut`` + ``manifest.json``. Returns the manifest."""
    os.makedirs(out_dir, exist_ok=True)
    lut_path = os.path.join(out_dir, LUT_FILENAME)
    nbytes = write_svmlut(lut_path, package)
    manifest = {
        "schema": SCHEMA,
        "tool_version": tool_version,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vehicle_id": vehicle_id,
        "surface": surface,
        "calibration_sha256": calibration_sha256,
        "geometry": dict(geometry),
        "output_size": [int(package["width"]), int(package["height"])],
        "cameras": [
            {"name": c["name"], "image_size": list(c["image_size"]), "gain_q88": [int(v) for v in c["gain_q88"]]}
            for c in package["cameras"]
        ],
        "fixed_point": {"frac_bits": FRAC_BITS, "weight_one": 255, "gain_q": 8, "format_version": FORMAT_VERSION},
        "files": {LUT_FILENAME: {"sha256": _sha256_file(lut_path), "bytes": nbytes}},
    }
    with open(os.path.join(out_dir, MANIFEST_FILENAME), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_runtime_package(
    pkg_dir: str,
    *,
    expected_calibration_sha256: Optional[str] = None,
    expected_vehicle_id: Optional[str] = None,
    expected_surface: Optional[str] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Load and verify a runtime package. Returns (manifest, fixed-point package)."""
    mpath = os.path.join(pkg_dir, MANIFEST_FILENAME)
    if not os.path.exists(mpath):
        raise ArtifactError(f"{pkg_dir}: no {MANIFEST_FILENAME}")
    with open(mpath, "r", encoding="utf-8") as f:
        try:
            manifest = json.load(f)
        except json.JSONDecodeError as exc:
            raise ArtifactError(f"{mpath}: invalid JSON ({exc})") from exc
    if manifest.get("schema") != SCHEMA:
        raise ArtifactError(f"{mpath}: schema {manifest.get('schema')!r}, expected {SCHEMA!r}")
    if LUT_FILENAME not in manifest.get("files", {}):
        raise ArtifactError(f"{mpath}: {LUT_FILENAME} is not listed with a checksum")
    for name, info in manifest.get("files", {}).items():
        p = os.path.join(pkg_dir, name)
        if not os.path.exists(p):
            raise ArtifactError(f"{pkg_dir}: missing payload file {name}")
        if _sha256_file(p) != info.get("sha256"):
            raise ArtifactError(f"{pkg_dir}: SHA-256 mismatch for {name}")
    checks = (
        ("calibration_sha256", expected_calibration_sha256, "calibration"),
        ("vehicle_id", expected_vehicle_id, "vehicle"),
        ("surface", expected_surface, "surface"),
    )
    for key, expected, label in checks:
        if expected is not None and manifest.get(key) != expected:
            raise ArtifactError(
                f"{pkg_dir}: built for {label} {manifest.get(key)!r}, but the running system has {expected!r}"
            )
    package = read_svmlut(os.path.join(pkg_dir, LUT_FILENAME))
    names = [c["name"] for c in package["cameras"]]
    if names != [c["name"] for c in manifest.get("cameras", [])]:
        raise ArtifactError(f"{pkg_dir}: camera list in manifest does not match the LUT file")
    return manifest, package
