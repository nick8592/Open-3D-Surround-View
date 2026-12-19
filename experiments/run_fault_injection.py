"""Experiment 8: production runtime under injected camera faults.

Runs ``svm.runtime.SurroundViewRuntime`` on a synthetic 4-camera sequence
(1280x960 fisheye, 1000x1000 bowl output, temporal sensor noise) with faults
injected on a fixed schedule, plus clean sequences for false-positive rates,
and measures:

* fault detection and recovery latency in frames, and the system state;
* false positives on clean sequences (normal, dark garage, exposure drift);
* fixed-point vs. float composition accuracy and LUT memory;
* Python runtime latency per stage, and C++ runtime latency if cmake exists.

Outputs ``experiments/fault_injection_results.json`` and two figures under
``docs/images/experiments/``. Run time is about two minutes.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from svm import __version__
from svm.artifacts import write_svmlut
from svm.geometry import bowl_z, make_bev_grid
from svm.health import Frame, Level
from svm.lut_fixed import build_fixed_luts, compose_fixed_reference, memory_bytes_per_camera
from svm.metrics import compare_images
from svm.projection import build_camera_lut, compose_from_luts, normalize_lut_weights
from svm.runtime import RuntimeConfig, SurroundViewRuntime, SystemState, render_hmi
from svm.synthetic import default_parking_obstacles, default_surround_rig, render_fisheye_scene

OUT_JSON = os.path.join(BASE_DIR, "experiments", "fault_injection_results.json")
OUT_IMG_DIR = os.path.join(BASE_DIR, "docs", "images", "experiments")
CAMS = list(config.CAMERA_NAMES)
IMG_W, IMG_H = 1280, 960
NOISE_SIGMA = 1.5
N_FRAMES = 340
DT_MS = 33.3

# (camera(s), kind, first frame, last frame inclusive)
SCHEDULE = [
    (("Cam_Left",), "BLACK", 50, 99),
    (("Cam_Back",), "FROZEN", 120, 169),
    (("Cam_Right",), "MISSING", 190, 209),
    (("Cam_Front",), "SATURATED", 230, 259),
    (("Cam_Back",), "DESYNC", 280, 289),
    (("Cam_Left", "Cam_Right"), "MISSING", 300, 319),
]


def build_scene():
    K, D, ext = default_surround_rig(IMG_W, IMG_H)
    X, Y = make_bev_grid(config.BOWL_TEX_WIDTH, config.BOWL_TEX_HEIGHT, config.BOWL_X_RANGE, config.BOWL_Y_RANGE)
    Z = bowl_z(X, Y, config.BOWL_FLAT_RECT_X, config.BOWL_FLAT_RECT_Y, config.BOWL_FLAT_MARGIN, config.BOWL_STEEPNESS)
    pts = np.stack((X, Y, Z), axis=-1)
    luts = normalize_lut_weights(
        {c: build_camera_lut(pts, K, D, ext[c][0], ext[c][1], IMG_W, IMG_H, cam_name=c) for c in CAMS}
    )
    cyl, boxes = default_parking_obstacles()
    base = {
        c: render_fisheye_scene(K, D, ext[c][0], ext[c][1], IMG_W, IMG_H, cylinders=cyl, boxes=boxes) for c in CAMS
    }
    return luts, base


class NoisyCamera:
    """Adds fresh Gaussian sensor noise to a static scene each frame."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self._noise = np.empty((IMG_H, IMG_W, 3), np.int16)

    def __call__(self, img: np.ndarray, sigma: float = NOISE_SIGMA, exposure: float = 1.0) -> np.ndarray:
        cv2.randn(self._noise, 0, sigma)
        src = img if exposure == 1.0 else cv2.convertScaleAbs(img, alpha=exposure)
        return cv2.add(src, self._noise, dtype=cv2.CV_8U)


def fault_frame(kind: str, cam: str, clean: Frame, k: int, held: dict) -> Frame | None:
    if kind == "BLACK":
        return Frame(np.zeros_like(clean.image), clean.timestamp_ms)
    if kind == "SATURATED":
        return Frame(np.full_like(clean.image, 255), clean.timestamp_ms)
    if kind == "MISSING":
        return None
    if kind == "FROZEN":
        held.setdefault(cam, clean.image)
        return Frame(held[cam], clean.timestamp_ms)
    if kind == "DESYNC":
        return Frame(clean.image, clean.timestamp_ms - 50.0)
    raise ValueError(kind)


def run_schedule(package, base):
    rt = SurroundViewRuntime(package, RuntimeConfig())
    noise = {c: NoisyCamera(i) for i, c in enumerate(CAMS)}
    levels = {c: [] for c in CAMS}
    states, totals, samples = [], [], {}
    held: dict = {}
    for k in range(N_FRAMES):
        t = k * DT_MS
        frames = {c: Frame(noise[c](base[c]), t) for c in CAMS}
        for cams, kind, a, b in SCHEDULE:
            if a <= k <= b:
                for c in cams:
                    frames[c] = fault_frame(kind, c, frames[c], k, held)
            elif k == b + 1:
                for c in cams:
                    held.pop(c, None)
        r = rt.process(frames)
        for c in CAMS:
            levels[c].append(int(r.camera_status[c].level))
        states.append(int(r.state))
        totals.append(r.timings_ms["total_ms"])
        if k == 75:
            samples["degraded"] = render_hmi(r)
        if k == 310:
            samples["unavailable"] = render_hmi(r)
        if k == 20:
            samples["normal"] = r.image
    return rt, levels, states, totals, samples


def latency_table(levels, states):
    rows = []
    for cams, kind, a, b in SCHEDULE:
        target = Level.WARNING if kind == "DESYNC" else Level.FAULT
        for c in cams:
            lv = levels[c]
            det = next((k - a for k in range(a, b + 1) if lv[k] >= target), None)
            rec = next((k - b for k in range(b + 1, N_FRAMES) if lv[k] == Level.OK), None)
            rows.append(
                {
                    "camera": c,
                    "fault": kind,
                    "frames": [a, b],
                    "detect_latency_frames": det,
                    "recover_latency_frames": rec,
                    "state_during_fault": SystemState(max(states[a + (det or 0):b + 1])).name,
                }
            )
    return rows


def false_positive_runs(package, base):
    runs = {
        "normal_noise": lambda k: (1.0, NOISE_SIGMA),
        "high_noise": lambda k: (1.0, 4.0),
        "dark_garage": lambda k: (0.25, 1.0),
        "exposure_drift": lambda k: (1.0 + 0.4 * np.sin(2 * np.pi * k / 150.0), NOISE_SIGMA),
    }
    out = {}
    for name, fn in runs.items():
        rt = SurroundViewRuntime(package, RuntimeConfig())
        noise = {c: NoisyCamera(100 + i) for i, c in enumerate(CAMS)}
        faults = warnings = 0
        n = 300
        for k in range(n):
            exp, sig = fn(k)
            r = rt.process({c: Frame(noise[c](base[c], sig, exp), k * DT_MS) for c in CAMS})
            faults += sum(s.level == Level.FAULT for s in r.camera_status.values())
            warnings += sum(s.level == Level.WARNING for s in r.camera_status.values())
        out[name] = {"camera_frames": n * len(CAMS), "fault_frames": faults, "warning_frames": warnings}
    return out


def cpp_benchmark(package, frames):
    cmake = shutil.which("cmake")
    if cmake is None:
        return {"available": False}
    with tempfile.TemporaryDirectory() as tmp:
        build = os.path.join(tmp, "build")
        subprocess.run([cmake, "-S", os.path.join(BASE_DIR, "cpp"), "-B", build, "-DCMAKE_BUILD_TYPE=Release"],
                       check=True, capture_output=True)
        subprocess.run([cmake, "--build", build, "-j"], check=True, capture_output=True)
        exe = os.path.join(build, "svm_compose")
        lut = os.path.join(tmp, "lut.svmlut")
        write_svmlut(lut, package)
        args = [exe, "--lut", lut, "--out", os.path.join(tmp, "out.bgr")]
        for c in CAMS:
            p = os.path.join(tmp, f"{c}.bgr")
            np.ascontiguousarray(frames[c]).tofile(p)
            args += ["--in", p]
        res = {"available": True, "compiler_flags": "Release (-O3), C++17, no SIMD intrinsics"}
        for th in (1, 4, os.cpu_count() or 4):
            r = subprocess.run(args + ["--threads", str(th), "--bench", "100"], check=True, capture_output=True,
                               text=True)
            res[f"threads_{th}"] = json.loads(r.stdout.strip().splitlines()[-1])
        out = np.fromfile(os.path.join(tmp, "out.bgr"), np.uint8).reshape(package["height"], package["width"], 3)
        ref, _ = compose_fixed_reference(package, frames)
        res["bit_exact_vs_reference"] = bool(np.array_equal(out, ref))
    return res


def plot_timeline(levels, states, totals, budget_ms, path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1.4]})
    colors = {0: "#4caf50", 1: "#ffb300", 2: "#e53935"}
    ax = axes[0]
    for i, c in enumerate(CAMS):
        lv = np.asarray(levels[c])
        for k in range(N_FRAMES):
            ax.barh(i, 1, left=k, color=colors[int(lv[k])], height=0.7, linewidth=0)
    for cams, kind, a, b in SCHEDULE:
        for c in cams:
            ax.add_patch(plt.Rectangle((a, CAMS.index(c) - 0.42), b - a + 1, 0.84, fill=False, ec="black", lw=1.0,
                                       ls="--"))
        ax.text((a + b) / 2, CAMS.index(cams[0]) + 0.5, kind, ha="center", va="bottom", fontsize=7)
    ax.set_yticks(range(len(CAMS)))
    ax.set_yticklabels(CAMS)
    ax.set_ylim(-0.6, len(CAMS) - 0.1)
    ax.set_title("Camera health (green OK, amber WARNING, red FAULT; dashed = injected fault)")
    ax.grid(False)

    ax = axes[1]
    st_colors = {0: "#4caf50", 1: "#ff9800", 2: "#b71c1c"}
    for k, s in enumerate(states):
        ax.barh(0, 1, left=k, color=st_colors[s], height=0.8, linewidth=0)
    ax.set_yticks([0])
    ax.set_yticklabels(["System"])
    ax.set_title("System state (green NORMAL, orange DEGRADED, dark red UNAVAILABLE)")
    ax.grid(False)

    ax = axes[2]
    ax.plot(totals, lw=0.8, color="#1565c0")
    ax.axhline(budget_ms, color="#e53935", ls="--", lw=1, label=f"frame budget {budget_ms:.1f} ms")
    ax.set_ylabel("Python runtime\nper frame [ms]")
    ax.set_xlabel("frame")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(0, N_FRAMES)
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def main() -> int:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 150,
                         "savefig.bbox": "tight"})
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    t0 = time.time()
    print("[exp8] building 1000x1000 bowl LUTs and the synthetic scene...")
    luts, base = build_scene()
    package = build_fixed_luts(luts, CAMS)

    flt = compose_from_luts(base, luts, cameras=CAMS)
    fixed, blind = compose_fixed_reference(package, base)
    acc = compare_images(flt, fixed, mask=~blind)
    mem = memory_bytes_per_camera(package["height"], package["width"])

    print("[exp8] fault schedule...")
    rt, levels, states, totals, samples = run_schedule(package, base)
    lat = rt.latency_stats()
    table = latency_table(levels, states)
    for row in table:
        print(f"  {row['camera']:<10} {row['fault']:<10} detect +{row['detect_latency_frames']} "
              f"recover +{row['recover_latency_frames']} -> {row['state_during_fault']}")

    print("[exp8] clean sequences (false positives)...")
    fp = false_positive_runs(package, base)
    print("  ", {k: v["fault_frames"] for k, v in fp.items()})

    print("[exp8] C++ benchmark...")
    cpp = cpp_benchmark(package, base)

    plot_timeline(levels, states, totals, rt.cfg.frame_budget_ms,
                  os.path.join(OUT_IMG_DIR, "fault_injection_timeline.png"))
    panel = np.hstack([cv2.resize(samples[k], (500, 500), interpolation=cv2.INTER_AREA)
                       for k in ("normal", "degraded", "unavailable")])
    cv2.imwrite(os.path.join(OUT_IMG_DIR, "fault_injection_hmi.png"), panel)

    results = {
        "version": __version__,
        "setup": {
            "cameras": f"4 x {IMG_W}x{IMG_H} fisheye (synthetic)",
            "output": f"{package['width']}x{package['height']} bowl",
            "noise_sigma": NOISE_SIGMA,
            "frames": N_FRAMES,
            "health_config": vars(rt.cfg.health),
            "max_faulted_cameras": rt.cfg.max_faulted_cameras,
        },
        "fixed_point_accuracy_vs_float": {k: acc[k] for k in ("psnr_db", "mae_255", "max_abs_diff")},
        "lut_memory_bytes_per_camera": mem,
        "fault_latency": table,
        "false_positives": fp,
        "python_runtime_latency_ms": {k: v for k, v in lat.items() if isinstance(v, dict)},
        "python_deadline_misses": lat["deadline_misses"],
        "cpp_runtime": cpp,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "cpu_count": os.cpu_count(),
        },
        "figures": ["docs/images/experiments/fault_injection_timeline.png",
                    "docs/images/experiments/fault_injection_hmi.png"],
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"[exp8] done in {results['runtime_s']} s -> {os.path.relpath(OUT_JSON, BASE_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
