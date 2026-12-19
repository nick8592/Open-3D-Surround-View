# 07 — Production Runtime: Fixed-Point LUTs, Packages, Health & Degradation

Chapters 01–06 cover how a surround view is *built* and *evaluated*. This
chapter covers what a vehicle needs to *run* it safely: integer arithmetic for
embedded targets, an artifact that cannot be loaded against the wrong
calibration, detection of failing cameras, a defined degraded mode, and a
timing budget. The code lives in `svm/lut_fixed.py`, `svm/artifacts.py`,
`svm/health.py`, `svm/runtime.py`, and the C++17 runtime in `cpp/`.

> **Scope.** This is a reference design for learning and research. It
> follows the structure of production SVM software but is **not** a
> safety-qualified product. See [the gap to production](#7-gap-to-a-real-production-system).

## 1. Fixed-point LUT specification (version 1)

Embedded SVM pipelines (DSP, Cortex-A/R, or GPU-less SoCs) rarely run float32
`remap`. Per output pixel and camera *i* the package stores:

| Field | Type | Meaning |
|---|---|---|
| `xi, yi` | int16 | integer source pixel, `INVALID = -32768` when not visible |
| `fx, fy` | uint8 (0..31) | sub-pixel fraction in 1/32 px (OpenCV's `INTER_BITS = 5`) |
| `w` | uint8 | blend weight; over all cameras **Σw = 255 exactly** for every covered pixel |
| `gain` | uint16 ×3 per camera | Q8.8 BGR gain, `256 = 1.0` |

Weights are quantised with largest-remainder rounding, so quantisation never
changes overall brightness. The composition is integer only:

```text
p   = ((32-fx)(32-fy)·P00 + fx(32-fy)·P01 + (32-fx)fy·P10 + fx·fy·P11 + 512) >> 10
pg  = min(255, (p·gain + 128) >> 8)
S   = Σ_{i ∈ E} w_i                       (E = enabled, i.e. healthy, cameras)
out = (Σ_{i ∈ E} w_i·pg_i + S//2) // S    if S > 0, else fill colour and blind = 1
```

Dividing by `S` instead of 255 is the key design choice: when a camera is
disabled after a fault, the remaining weights renormalise **exactly**, with no
re-quantisation and no per-subset LUTs (2⁴ subsets would otherwise need
storing).

`svm.lut_fixed.compose_fixed_reference` is the bit-exact NumPy reference. The
Python runtime (`cv2.remap` with OpenCV's own fixed-point maps, a per-channel
gain lookup table, and an exact float32 reciprocal division) and the C++
runtime are both tested against it.

**Measured (Exp. 8, 1000×1000 bowl, 4 × 1280×960 cameras):**

| | Value |
|---|---|
| Fixed vs. float32 composition (covered pixels) | **68.7 dB PSNR, MAE 0.009/255, max 1 LSB** |
| LUT memory per camera | **7.0 MB** fixed vs. 13.0 MB float32 NPZ (−46 %) vs. 6.0 MB float16 GPU textures |
| C++ vs. NumPy reference | **bit-exact** (all cameras, degraded subsets, non-unity gains, 1–8 threads) |

## 2. Runtime package and calibration binding

A package is a directory:

```text
runtime/bowl/
├── lut.svmlut      # binary LUT, little-endian, CRC32 trailer
└── manifest.json   # schema, tool version, vehicle id, surface, calibration SHA-256,
                    # geometry, per-camera image size & gains, SHA-256 of lut.svmlut
```

`lut.svmlut` layout (version 1):

```text
char[8] "SVMLUT01" | u32 version | u32 height, width, n_cams, frac_bits
n_cams × { char[16] name; u32 img_w, img_h; u16 gain_b, gain_g, gain_r, pad }
n_cams × { i16 xi[H·W]; i16 yi[H·W]; u8 fx[H·W]; u8 fy[H·W]; u8 w[H·W] }
u32 crc32 (zlib polynomial) of all preceding bytes
```

`calibration_fingerprint(K, D, extrinsics, image_sizes)` hashes the exact
calibration (floats encoded with `float.hex`, cameras sorted), so any change in
any parameter changes the fingerprint. `load_runtime_package` refuses to load
and raises `ArtifactError` with a specific reason when:

* the schema or format version is unknown, or the magic is wrong;
* the file SHA-256 does not match the manifest, or the CRC32 does not match;
* the package was built for a different calibration, vehicle id, or surface;
* the camera list in the manifest and the LUT disagree.

The C++ loader additionally rejects any source coordinate outside the camera
image, so a malformed file cannot cause an out-of-bounds read.

```bash
python3 pipeline/runtime/build_runtime_package.py --data-dir demo/workspace --surface bowl
# -> demo/workspace/runtime/bowl/{lut.svmlut, manifest.json}
```

Why this matters: after a windscreen or mirror replacement the camera is
re-calibrated at the service station. A runtime that silently kept the old LUT
would show a plausible but wrong picture: obstacles shifted by tens of
centimetres. Binding the LUT to the calibration hash turns that into a
detectable, logged error.

## 3. Camera health monitoring

`svm.health.CameraHealthMonitor` runs every frame (≈7 ms for 4 × 1280×960 in
Python) and reports DTC-style reason codes:

| Code | Level | Detection |
|---|---|---|
| `MISSING` | fault | no frame, or timestamp older than `max_age_ms` (100 ms) relative to the newest camera |
| `SIZE` | fault | resolution differs from the calibrated size |
| `BLACK` | fault | mean < 8 **and** 99th percentile < 24 inside the image circle (1/8 downsampled) |
| `SATURATED` | fault | > 85 % of pixels ≥ 250 |
| `FROZEN` | fault | sequence counter repeats or, without one, the 2× point-sampled frame is identical (mean absdiff < 0.02) to the previous one twice. Suppressed when BLACK/SATURATED already explain the frame |
| `DESYNC` | warning | timestamp > 25 ms from the camera median |

The frozen check relies on sensor noise: real sensors never produce two
identical frames. A noise-free or heavily denoised source would trip the pixel
fallback, which is why a transport-level sequence counter is preferred when
available.

**Debounce and hysteresis.** A camera enters FAULT only after
`fault_debounce = 3` consecutive failing frames (≈100 ms at 30 fps) and leaves
it only after `recover_debounce = 15` consecutive good frames (0.5 s). One bad
frame neither blanks the view nor makes it flicker. While a fault is still
debouncing the camera is shown as WARNING, but a frame that is missing, stale,
or of the wrong size is never composited, even before the fault is confirmed.

## 4. System state machine and HMI

| State | Condition | Output |
|---|---|---|
| `NORMAL` | no camera in FAULT | full composition |
| `DEGRADED` | 1 camera in FAULT (`max_faulted_cameras`), none critical | composition over healthy cameras (exact renormalisation); the area no healthy camera covers is returned as `fault_blind_mask` and hatched by the HMI with a "CAMERA FAULT – LEFT: BLACK" banner |
| `UNAVAILABLE` | more cameras faulted, or a camera in `critical_cameras` | no camera content (safe state); HMI shows "SURROUND VIEW UNAVAILABLE – check surroundings directly" |

`fault_blind_mask` excludes the nominal blind area (under the car), so the
driver is warned only about area that *should* be visible. Online gain
tracking is frozen outside `NORMAL`, so a failing camera cannot drag the
other cameras' gains.

![HMI states: normal, degraded (left camera black), unavailable](images/experiments/fault_injection_hmi.png)

## 5. Timing

`SurroundViewRuntime.process` measures health, gain, and composition per frame,
counts frames over `frame_budget_ms` (33.3 ms), and reports p50/p95/p99/max
over a sliding window (`latency_stats()`).

| Implementation (Apple Silicon arm64, 8 cores, 1000×1000 output) | p50 | p99 |
|---|---|---|
| Python runtime, total per frame (health 7.1 ms + compose 13.0 ms) | 20.2 ms | 22.2 ms |
| C++ composition, 1 thread | 16.0 ms | 16.7 ms |
| C++ composition, 4 threads | 4.3 ms | 4.5 ms |
| C++ composition, 8 threads | 3.6 ms | 4.3 ms |

The Python runtime had 0 deadline misses over the 340-frame run.

The C++ code is scalar portable C++17 with no SIMD intrinsics. The Python
path is fast because OpenCV's `remap`, `LUT`, `multiply`, and `add` are SIMD
and multi-threaded. Per-camera work is restricted to the bounding box of that
camera's non-zero weights. The C++ runtime is a readable, bit-exact
reference to port to a target (NEON, DSP, or GPU compute), not a tuned
implementation.

## 6. Experiment 8: fault injection

`python3 experiments/run_fault_injection.py` (≈2 min) runs the runtime on a
340-frame synthetic sequence with sensor noise σ = 1.5 and this schedule:

| Camera | Injected fault | Frames | Detected after | Recovered after | System state |
|---|---|---|---|---|---|
| Left | lens covered (BLACK) | 50–99 | 2 frames | 15 frames | DEGRADED |
| Back | stuck buffer (FROZEN, no seq counter) | 120–169 | 4 frames | 15 frames | DEGRADED |
| Right | link loss (MISSING) | 190–209 | 2 frames | 15 frames | DEGRADED |
| Front | glare / ISP failure (SATURATED) | 230–259 | 2 frames | 15 frames | DEGRADED |
| Back | 50 ms timestamp skew (DESYNC) | 280–289 | 0 frames (warning) | 1 frame | NORMAL |
| Left + Right | dual link loss | 300–319 | 2 frames | 15 frames | UNAVAILABLE |

"Detected after 2 frames" is the 3-frame debounce: the third bad frame
(index +2) raises the fault. FROZEN needs one more frame, because the first
held frame is still new. Every fault is detected and recovered with exactly the
configured debounce. On four clean 300-frame sequences (normal noise, σ = 4
noise, a dark garage at 25 % exposure, and a ±40 % exposure drift) there
were **0 false FAULT frames** out of 4 × 1200 camera-frames.

![Fault injection timeline](images/experiments/fault_injection_timeline.png)

Raw numbers: `experiments/fault_injection_results.json`.

## 7. Gap to a real production system

What this repository does **not** provide, and what an OEM/Tier-1 program
would add:

| Area | Production requirement | Here |
|---|---|---|
| Functional safety | ISO 26262 item definition, HARA, ASIL decomposition (the rating of a camera display depends on the HARA and differs between programs), safety case, FMEA/FTA | none; the state machine is a design illustration |
| Software process | ASPICE, MISRA C++:2023 / AUTOSAR C++14, static analysis, MC/DC coverage | C++17 with `-Wall -Wextra -Wpedantic -Wconversion -Werror` in CI |
| Regulation | UN R158 / FMVSS 111 rear-view timing (image within 2 s of reverse gear) and field-of-view requirements | not assessed |
| Video path | GMSL/FPD-Link serializer diagnostics (link lock, CRC errors), embedded sequence counters and timestamps, ISP statistics | health inferred from pixels and timestamps only |
| Image signal processing | per-camera AE/AWB/HDR/LFM tuning, coordinated exposure across cameras | synthetic images, global gain only |
| Calibration in the field | EOL target calibration, service-tool recalibration, online drift monitoring with persisted results | EOL gates and photometric refinement exist (v0.4); persistence and service flow do not |
| Target performance | measured on the target SoC (e.g. TDA4, R-Car, Snapdragon Ride) under thermal and memory-bandwidth load, WCET analysis | desktop measurements |
| Validation | HIL rigs, real-vehicle data across weather/lighting/load conditions, field monitoring | synthetic data and unit tests |
| Diagnostics | DTC storage and UDS reporting to the vehicle diagnostic manager, freeze-frame data | reason codes returned to the caller |
| Security | signed artifacts (not only hashes), secure boot, ISO/SAE 21434 | SHA-256 + CRC32 integrity, no signatures |

The intent is that each row is a concrete next step, and that the existing code
is shaped so the step can be added without redesign: for example, a signature
check plugs into `load_runtime_package`, and a serializer link status becomes
another reason code in `CameraHealthMonitor`.
