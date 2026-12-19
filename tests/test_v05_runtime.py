"""Tests for v0.5 production runtime: fixed-point LUTs, packages, health, runtime, C++ parity."""

import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

import config
import svm
from svm.artifacts import (
    ArtifactError,
    calibration_fingerprint,
    load_runtime_package,
    read_svmlut,
    write_runtime_package,
    write_svmlut,
)
from svm.geometry import make_bev_grid
from svm.health import CameraHealthMonitor, Frame, HealthConfig, Level
from svm.lut_fixed import (
    INVALID,
    WEIGHT_ONE,
    apply_gain_fixed,
    build_fixed_luts,
    compose_fixed_reference,
    quantize_coords,
    quantize_gain,
    quantize_weights,
    sample_bilinear_fixed,
)
from svm.metrics import compare_images
from svm.projection import build_camera_lut, compose_from_luts, normalize_lut_weights
from svm.runtime import (
    RuntimeConfig,
    SurroundViewRuntime,
    SystemState,
    gain_table,
    render_hmi,
    rounded_divide,
)
from svm.synthetic import default_surround_rig, render_fisheye_scene

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CAMS = list(config.CAMERA_NAMES)
IMG_W, IMG_H = 480, 360


@pytest.fixture(scope="module")
def rig():
    K, D, ext = default_surround_rig(img_w=IMG_W, img_h=IMG_H)
    X, Y = make_bev_grid(160, 160, (-5.0, 5.0), (-5.0, 5.0))
    pts = np.stack((X, Y, np.zeros_like(X)), axis=-1)
    luts = normalize_lut_weights(
        {c: build_camera_lut(pts, K, D, ext[c][0], ext[c][1], IMG_W, IMG_H, cam_name=c) for c in CAMS}
    )
    frames = {c: render_fisheye_scene(K, D, ext[c][0], ext[c][1], IMG_W, IMG_H) for c in CAMS}
    return {"K": K, "D": D, "ext": ext, "luts": luts, "frames": frames, "package": build_fixed_luts(luts, CAMS)}


def noisy(img, rng, sigma=2.0):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- fixed point
def test_version_constant_matches_pyproject():
    text = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
    assert re.search(r'^version = "([^"]+)"', text, re.M).group(1) == svm.__version__


def test_quantize_weights_sum_exactly_255():
    rng = np.random.default_rng(0)
    w = [rng.random((40, 50)) * (rng.random((40, 50)) > 0.3) for _ in range(4)]
    q = quantize_weights(w).astype(int)
    total = q.sum(axis=0)
    covered = np.sum(w, axis=0) > 0
    assert np.all(total[covered] == WEIGHT_ONE)
    assert np.all(total[~covered] == 0)
    # Each quantised weight is within one unit of the exact value
    exact = np.stack(w) / np.where(covered, np.sum(w, axis=0), 1.0) * WEIGHT_ONE
    assert np.max(np.abs(q - exact)) < 1.0


def test_quantize_coords_and_gain():
    mx = np.array([[10.0, 10.49, 10.53125, -1.0]])
    my = np.array([[3.0, 3.03125, 7.99, -1.0]])
    valid = np.array([[True, True, True, False]])
    xi, yi, fx, fy = quantize_coords(mx, my, valid)
    assert xi.tolist() == [[10, 10, 10, INVALID]]
    assert fx.tolist() == [[0, 16, 17, 0]]  # 0.49*32 = 15.68 -> 16; 0.53125*32 = 17
    assert yi.tolist() == [[3, 3, 8, INVALID]]  # 7.99*32 = 255.68 -> 256 -> (8, 0): carries into the integer part
    assert fy.tolist() == [[0, 1, 0, 0]]
    assert quantize_gain([1.0, 0.5, 1.25]).tolist() == [256, 128, 320]


def test_bilinear_fixed_matches_float_within_one_lsb():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
    mx = rng.uniform(0, 38.9, (20, 20))
    my = rng.uniform(0, 28.9, (20, 20))
    xi, yi, fx, fy = quantize_coords(mx, my, np.ones_like(mx, bool))
    got = sample_bilinear_fixed(img, xi, yi, fx, fy).astype(float)
    qx = xi + fx / 32.0
    qy = yi + fy / 32.0
    x0, y0 = np.floor(qx).astype(int), np.floor(qy).astype(int)
    a, b = (qx - x0)[..., None], (qy - y0)[..., None]
    f = img.astype(float)
    ref = (1 - a) * (1 - b) * f[y0, x0] + a * (1 - b) * f[y0, x0 + 1] + (1 - a) * b * f[y0 + 1, x0] + a * b * f[y0 + 1, x0 + 1]
    assert np.max(np.abs(got - ref)) <= 0.5 + 1e-9


def test_fixed_composition_matches_float_pipeline(rig):
    flt = compose_from_luts(rig["frames"], rig["luts"], cameras=CAMS)
    fixed, blind = compose_fixed_reference(rig["package"], rig["frames"])
    m = compare_images(flt, fixed, mask=~blind)
    assert m["psnr_db"] > 50.0
    assert m["max_abs_diff"] <= 2


def test_degraded_renormalisation_is_exact(rig):
    pkg, frames = rig["package"], rig["frames"]
    enabled = [c for c in CAMS if c != "Cam_Left"]
    out, blind = compose_fixed_reference(pkg, frames, enabled=enabled)
    # Brute-force the same rule for one covered pixel
    ys, xs = np.nonzero(~blind)
    y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
    acc, s = np.zeros(3, np.int64), 0
    for c in pkg["cameras"]:
        if c["name"] not in enabled:
            continue
        p = sample_bilinear_fixed(frames[c["name"]], c["xi"][y:y + 1, x:x + 1], c["yi"][y:y + 1, x:x + 1],
                                  c["fx"][y:y + 1, x:x + 1], c["fy"][y:y + 1, x:x + 1])[0, 0].astype(np.int64)
        acc += int(c["w"][y, x]) * p
        s += int(c["w"][y, x])
    assert out[y, x].tolist() == ((acc + s // 2) // s).tolist()
    # Losing a camera only ever adds blind area
    _, blind_all = compose_fixed_reference(pkg, frames)
    assert np.all(blind[blind_all]) and blind.sum() > blind_all.sum()


# -------------------------------------------------------------- packaging
def test_svmlut_roundtrip_and_corruption(rig, tmp_path):
    path = str(tmp_path / "lut.svmlut")
    write_svmlut(path, rig["package"])
    back = read_svmlut(path)
    assert back["height"] == rig["package"]["height"] and back["width"] == rig["package"]["width"]
    for a, b in zip(rig["package"]["cameras"], back["cameras"]):
        assert a["name"] == b["name"] and tuple(a["image_size"]) == tuple(b["image_size"])
        for k in ("xi", "yi", "fx", "fy", "w", "gain_q88"):
            np.testing.assert_array_equal(np.asarray(a[k]), b[k])

    data = bytearray(open(path, "rb").read())
    data[100] ^= 0x01
    open(path, "wb").write(bytes(data))
    with pytest.raises(ArtifactError, match="CRC32"):
        read_svmlut(path)


def test_runtime_package_bindings(rig, tmp_path):
    fp = calibration_fingerprint(rig["K"], rig["D"], rig["ext"], {c: (IMG_W, IMG_H) for c in CAMS})
    out = str(tmp_path / "pkg")
    write_runtime_package(out, rig["package"], vehicle_id="veh-A", surface="bev", calibration_sha256=fp,
                          geometry={"x_range_m": [-5, 5]}, tool_version=svm.__version__)
    manifest, pkg = load_runtime_package(out, expected_calibration_sha256=fp, expected_vehicle_id="veh-A",
                                         expected_surface="bev")
    assert manifest["calibration_sha256"] == fp and len(pkg["cameras"]) == 4

    with pytest.raises(ArtifactError, match="calibration"):
        load_runtime_package(out, expected_calibration_sha256="0" * 64)
    with pytest.raises(ArtifactError, match="vehicle"):
        load_runtime_package(out, expected_vehicle_id="veh-B")
    with pytest.raises(ArtifactError, match="surface"):
        load_runtime_package(out, expected_surface="bowl")

    # A file swapped after packaging fails the manifest checksum before parsing
    lut = os.path.join(out, "lut.svmlut")
    other = str(tmp_path / "other.svmlut")
    pkg2 = dict(rig["package"], cameras=[dict(c) for c in rig["package"]["cameras"]])
    pkg2["cameras"][0]["gain_q88"] = np.array([300, 256, 256], np.uint16)
    write_svmlut(other, pkg2)
    shutil.copy(other, lut)
    with pytest.raises(ArtifactError, match="SHA-256"):
        load_runtime_package(out)

    mpath = os.path.join(out, "manifest.json")
    m = json.load(open(mpath))
    m["schema"] = "svm-runtime-package/0"
    json.dump(m, open(mpath, "w"))
    with pytest.raises(ArtifactError, match="schema"):
        load_runtime_package(out)


def test_calibration_fingerprint_is_sensitive_and_stable(rig):
    K, D, ext = rig["K"], rig["D"], rig["ext"]
    base = calibration_fingerprint(K, D, ext)
    assert base == calibration_fingerprint(K.copy(), D.copy(), dict(reversed(list(ext.items()))))
    ext2 = dict(ext)
    r, t = ext["Cam_Back"]
    ext2["Cam_Back"] = (r, np.asarray(t, float) + 1e-9)
    assert calibration_fingerprint(K, D, ext2) != base
    assert calibration_fingerprint(K, D, ext, {"Cam_Front": (640, 480)}) != base


# ------------------------------------------------------------------ health
def _scene_frames(rig, rng, t_ms, seq=None, sigma=2.0, exposure=None):
    out = {}
    for c in CAMS:
        img = rig["frames"][c]
        if exposure is not None:
            img = np.clip(img.astype(np.float32) * exposure, 0, 255).astype(np.uint8)
        out[c] = Frame(noisy(img, rng, sigma), t_ms, seq)
    return out


def _monitor():
    return CameraHealthMonitor(CAMS, {c: (IMG_W, IMG_H) for c in CAMS}, HealthConfig())


@pytest.mark.parametrize(
    "fault, corrupt",
    [
        ("BLACK", lambda f: Frame(np.zeros_like(f.image), f.timestamp_ms, f.seq)),
        ("SATURATED", lambda f: Frame(np.full_like(f.image, 255), f.timestamp_ms, f.seq)),
        ("MISSING", lambda f: None),
        ("MISSING", lambda f: Frame(f.image, f.timestamp_ms - 500.0, f.seq)),
        ("SIZE", lambda f: Frame(f.image[: IMG_H // 2], f.timestamp_ms, f.seq)),
    ],
)
def test_health_detects_faults_with_debounce_and_hysteresis(rig, fault, corrupt):
    rng = np.random.default_rng(2)
    mon = _monitor()
    cfg = mon.cfg
    t = 0.0
    for _ in range(3):
        assert all(s.level == Level.OK for s in mon.update(_scene_frames(rig, rng, t)).values())
        t += 33.3
    levels = []
    for _ in range(cfg.fault_debounce + 2):
        frames = _scene_frames(rig, rng, t)
        frames["Cam_Left"] = corrupt(frames["Cam_Left"])
        st = mon.update(frames)
        levels.append(st["Cam_Left"].level)
        assert all(st[c].level == Level.OK for c in CAMS if c != "Cam_Left")
        t += 33.3
    assert levels[: cfg.fault_debounce - 1] == [Level.WARNING] * (cfg.fault_debounce - 1)
    assert levels[cfg.fault_debounce - 1] == Level.FAULT
    assert st["Cam_Left"].reasons == (fault,)  # root cause only (a black frame is not also "frozen")

    # Hysteresis: stays FAULT until recover_debounce good frames in a row
    rec = []
    for _ in range(cfg.recover_debounce + 1):
        rec.append(mon.update(_scene_frames(rig, rng, t))["Cam_Left"].level)
        t += 33.3
    assert rec[: cfg.recover_debounce - 1] == [Level.FAULT] * (cfg.recover_debounce - 1)
    assert rec[cfg.recover_debounce - 1] == Level.OK


def test_health_frozen_by_sequence_and_by_pixels(rig):
    rng = np.random.default_rng(3)
    for use_seq in (True, False):
        mon = _monitor()
        stuck = None
        st = None
        for k in range(8):
            frames = _scene_frames(rig, rng, 33.3 * k, seq=k if use_seq else None)
            if k >= 2:
                if stuck is None:
                    stuck = frames["Cam_Back"]
                frames["Cam_Back"] = Frame(stuck.image, 33.3 * k, stuck.seq)
            st = mon.update(frames)
        assert st["Cam_Back"].level == Level.FAULT and "FROZEN" in st["Cam_Back"].reasons
        assert all(st[c].level == Level.OK for c in CAMS if c != "Cam_Back")


def test_health_desync_is_warning_only(rig):
    rng = np.random.default_rng(4)
    mon = _monitor()
    for k in range(10):
        frames = _scene_frames(rig, rng, 33.3 * k)
        frames["Cam_Right"] = Frame(frames["Cam_Right"].image, 33.3 * k - 60.0)
        st = mon.update(frames)
    assert st["Cam_Right"].level == Level.WARNING and st["Cam_Right"].reasons == ("DESYNC",)


@pytest.mark.parametrize("exposure", [1.0, 0.25, 1.6])
def test_health_no_false_positives_on_clean_scenes(rig, exposure):
    rng = np.random.default_rng(5)
    mon = _monitor()
    for k in range(40):
        st = mon.update(_scene_frames(rig, rng, 33.3 * k, sigma=1.5, exposure=exposure))
        assert all(s.level == Level.OK for s in st.values()), {c: s.raw_reasons for c, s in st.items()}


# ----------------------------------------------------------------- runtime
def test_runtime_fast_arithmetic_is_exact_for_every_input():
    # Float32 reciprocal division == integer rounding division for all S, acc <= 255*S
    s_vals = np.arange(1, 256, dtype=np.int32)
    acc = np.concatenate([np.arange(255 * v + 1) for v in s_vals]).astype(np.int32)
    s = np.concatenate([np.full(255 * v + 1, v, np.int32) for v in s_vals])
    a3 = np.repeat(acc[:, None], 3, axis=1).reshape(1, -1, 3)
    s1 = s.reshape(1, -1)
    got = rounded_divide(a3, s1, s1 == 0, (0, 0, 0))[0, :, 0].astype(np.int64)
    np.testing.assert_array_equal(got, (acc.astype(np.int64) + s // 2) // s)
    # Gain lookup table == apply_gain_fixed for every value and a range of gains
    v = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, axis=2)
    for g in ([256, 256, 256], [0, 1, 65535], [300, 200, 511], [255, 257, 128]):
        g = np.array(g, np.uint16)
        np.testing.assert_array_equal(cv2.LUT(v, gain_table(g)), apply_gain_fixed(v, g))


def test_runtime_compose_matches_reference(rig):
    rt = SurroundViewRuntime(rig["package"])
    gains = {c: np.array([300, 230, 256], np.uint16) for c in CAMS}
    for enabled, g in ((CAMS, rt._static_gain), ([c for c in CAMS if c != "Cam_Back"], gains)):
        got, unc = rt.compose(rig["frames"], enabled, g)
        ref, blind = compose_fixed_reference(rig["package"], rig["frames"], enabled=enabled, gains_q88=g)
        np.testing.assert_array_equal(unc, blind)
        assert np.max(np.abs(got.astype(int) - ref.astype(int))) <= 1


def test_runtime_state_machine(rig):
    rng = np.random.default_rng(6)
    rt = SurroundViewRuntime(rig["package"], RuntimeConfig(frame_budget_ms=1e9))
    t = 0.0

    def tick(black=()):
        nonlocal t
        frames = _scene_frames(rig, rng, t)
        for c in black:
            frames[c] = Frame(np.zeros_like(frames[c].image), t)
        t += 33.3
        return rt.process(frames)

    r = tick()
    assert r.state == SystemState.NORMAL and not r.fault_blind_mask.any()
    for _ in range(3):
        r = tick(black=("Cam_Left",))
    assert r.state == SystemState.DEGRADED and r.enabled_cameras == tuple(c for c in CAMS if c != "Cam_Left")
    assert r.fault_blind_mask.any()
    # The nominal blind area under the car is not reported as a fault area
    _, nominal_blind = compose_fixed_reference(rig["package"], rig["frames"])
    assert not np.any(r.fault_blind_mask & nominal_blind)
    hmi = render_hmi(r)
    assert hmi.shape == r.image.shape and not np.array_equal(hmi, r.image)

    for _ in range(3):
        r = tick(black=("Cam_Left", "Cam_Right"))
    assert r.state == SystemState.UNAVAILABLE and r.enabled_cameras == ()
    assert np.all(r.image == 0)
    assert render_hmi(r).mean() > 20

    rt2 = SurroundViewRuntime(rig["package"], RuntimeConfig(critical_cameras=("Cam_Back",)))
    for k in range(3):
        frames = _scene_frames(rig, rng, 33.3 * k)
        frames["Cam_Back"] = None
        r = rt2.process(frames)
    assert r.state == SystemState.UNAVAILABLE


def test_runtime_never_composites_a_missing_frame_while_debouncing(rig):
    rng = np.random.default_rng(7)
    rt = SurroundViewRuntime(rig["package"])
    rt.process(_scene_frames(rig, rng, 0.0))
    frames = _scene_frames(rig, rng, 33.3)
    frames["Cam_Front"] = None
    r = rt.process(frames)  # first bad frame: still debouncing, must not crash
    assert r.camera_status["Cam_Front"].level == Level.WARNING
    assert r.state == SystemState.NORMAL and "Cam_Front" not in r.enabled_cameras


def test_runtime_deadline_counter_and_package_loading(rig, tmp_path):
    out = str(tmp_path / "pkg")
    write_runtime_package(out, rig["package"], vehicle_id="veh", surface="bev", calibration_sha256="x" * 64,
                          geometry={}, tool_version=svm.__version__)
    rt = SurroundViewRuntime.from_package_dir(out, RuntimeConfig(frame_budget_ms=0.0), expected_vehicle_id="veh")
    rng = np.random.default_rng(8)
    for k in range(5):
        r = rt.process(_scene_frames(rig, rng, 33.3 * k))
        assert r.deadline_missed
    stats = rt.latency_stats()
    assert stats["deadline_misses"] == 5 and stats["frames"] == 5
    assert stats["total_ms"]["p99"] >= stats["total_ms"]["p50"] > 0


# -------------------------------------------------------------- C++ parity
def _build_cpp(tmp_path_factory):
    cmake = shutil.which("cmake")
    if cmake is None:
        if os.environ.get("SVM_REQUIRE_CPP"):
            pytest.fail("cmake not found but SVM_REQUIRE_CPP is set")
        pytest.skip("cmake not available")
    build = tmp_path_factory.mktemp("cppbuild")
    subprocess.run([cmake, "-S", os.path.join(ROOT, "cpp"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"],
                   check=True, capture_output=True)
    subprocess.run([cmake, "--build", str(build), "-j"], check=True, capture_output=True)
    exe = build / ("svm_compose.exe" if sys.platform == "win32" else "svm_compose")
    if not exe.exists():
        exe = next(build.rglob("svm_compose*"))
    return str(exe)


@pytest.fixture(scope="module")
def cpp_exe(tmp_path_factory):
    return _build_cpp(tmp_path_factory)


@pytest.mark.parametrize("disabled, threads", [((), 1), (("Cam_Left",), 3), (("Cam_Front", "Cam_Back"), 2)])
def test_cpp_runtime_is_bit_exact(rig, cpp_exe, tmp_path, disabled, threads):
    pkg = dict(rig["package"], cameras=[dict(c) for c in rig["package"]["cameras"]])
    pkg["cameras"][1]["gain_q88"] = np.array([300, 240, 256], np.uint16)  # exercise the gain path
    lut = str(tmp_path / "lut.svmlut")
    write_svmlut(lut, pkg)
    args = [cpp_exe, "--lut", lut, "--out", str(tmp_path / "out.bgr"), "--blind", str(tmp_path / "blind.u8"),
            "--threads", str(threads)]
    for c in CAMS:
        p = tmp_path / f"{c}.bgr"
        np.ascontiguousarray(rig["frames"][c]).tofile(p)
        args += ["--in", str(p)]
    for c in disabled:
        args += ["--disable", c]
    subprocess.run(args, check=True)
    h, w = pkg["height"], pkg["width"]
    out = np.fromfile(tmp_path / "out.bgr", np.uint8).reshape(h, w, 3)
    blind = np.fromfile(tmp_path / "blind.u8", np.uint8).reshape(h, w).astype(bool)
    ref, ref_blind = compose_fixed_reference(pkg, rig["frames"], enabled=[c for c in CAMS if c not in disabled])
    np.testing.assert_array_equal(out, ref)
    np.testing.assert_array_equal(blind, ref_blind)


def test_cpp_runtime_rejects_corrupt_lut(rig, cpp_exe, tmp_path):
    lut = tmp_path / "lut.svmlut"
    write_svmlut(str(lut), rig["package"])
    data = bytearray(lut.read_bytes())
    data[200] ^= 0xFF
    lut.write_bytes(bytes(data))
    args = [cpp_exe, "--lut", str(lut), "--out", str(tmp_path / "o.bgr")]
    for c in CAMS:
        p = tmp_path / f"{c}.bgr"
        np.ascontiguousarray(rig["frames"][c]).tofile(p)
        args += ["--in", str(p)]
    res = subprocess.run(args, capture_output=True, text=True)
    assert res.returncode != 0 and "CRC32" in res.stderr
