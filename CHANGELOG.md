# Changelog

## 0.5.0 — Production runtime release

Adds the layer a vehicle needs to *run* the surround view, not only build it:
integer LUTs for embedded targets, calibration-bound artifacts, camera health
monitoring with a defined degraded mode, timing budgets, and a C++ runtime.
See `docs/07_production_runtime.md`, including an explicit table of what a real
production program would still need (ISO 26262, MISRA, HIL, serializer
diagnostics, ISP tuning, signed artifacts).

### Added
- **Fixed-point LUT specification (`svm/lut_fixed.py`):** int16 source pixel +
  5-bit sub-pixel fraction, uint8 weights summing to exactly 255
  (largest-remainder rounding), Q8.8 gains, and an integer composition rule
  that divides by the sum of *enabled* weights, so dropping a faulty camera
  renormalises exactly. Bit-exact NumPy reference `compose_fixed_reference`.
  vs. float32: **68.7 dB PSNR, max 1 LSB**; LUT memory **13.0 → 7.0 MB/camera**.
- **Runtime packages (`svm/artifacts.py`, `pipeline/runtime/build_runtime_package.py`):**
  `lut.svmlut` binary with CRC32 trailer plus `manifest.json` with schema, tool
  version, vehicle id, surface, geometry, and the SHA-256 fingerprint of the
  exact calibration. Loading refuses corrupt files and packages built for
  another calibration, vehicle, or surface.
- **Camera health monitoring (`svm/health.py`):** MISSING, SIZE, BLACK,
  SATURATED, FROZEN faults and DESYNC warning, with 3-frame fault debounce and
  15-frame recovery hysteresis.
- **Production runtime (`svm/runtime.py`):** NORMAL / DEGRADED / UNAVAILABLE
  state machine, critical cameras, fault-blind mask (excluding the nominal
  blind area), hatched HMI overlay and "unavailable" screen, online gain
  frozen outside NORMAL, per-stage p50/p95/p99 latency and deadline counter.
  1000×1000 bowl from 4 × 1280×960 cameras: **20.2 ms p50 / 22.2 ms p99**
  per frame in Python, integer-exact to the reference.
- **C++17 runtime (`cpp/`):** dependency-free loader and row-parallel
  composition, **bit-exact** with the NumPy reference (all cameras, degraded
  subsets, non-unity gains, 1–8 threads); **16.0 ms** single-thread,
  **3.6 ms** on 8 threads; `svm_compose` CLI with `--disable` and `--bench`.
  Built with `-Werror` in CI, and the parity tests must run there.
- **Experiment 8 (`experiments/run_fault_injection.py`):** six injected faults
  over 340 frames, all detected within the configured debounce and recovered
  after 15 frames; **0 false faults** in 4,800 clean camera-frames (noise,
  dark garage, exposure drift).
- `config.VEHICLE_ID`, `svm.__version__`, and **28 tests** in
  `tests/test_v05_runtime.py` (89 total).

## 0.4.0 — Production-vehicle & online-adaptation release

Moves the pipeline closer to automotive production Surround-View Monitor (SVM)
architectures while keeping all research baselines and parity checks intact.

### Added
- **Online per-frame photometric gain adaptation (`svm.photometric.OnlineGainCompensator`):**
  precomputes sparse overlap coordinates directly from LUTs, rejects localized
  glare/shadow outliers, applies EMA temporal smoothing, and updates CPU paths
  and OpenGL shader `uGain[4]` live per frame (`--online-gain`, `--online-gain-per-channel`).
  Maintains **59.22 FPS** end-to-end on GPU (`Apple M1 Pro`, PBO + live gain).
- **Ackermann ADAS predictive trajectories & 3D vehicle chassis (`svm/adas.py`):**
  kinematic bicycle-model wheel tracks, outer clearance envelope, 0.5/1.0/2.0/3.0 m
  distance rungs, anti-aliased 2D BEV overlay, and unified 3D ribbon + low-poly
  sedan proxy mesh (`--show-car`, `--steer-deg`, `--forward`) rendered in OpenGL
  via `shaders/overlay.vert` and `shaders/overlay.frag`.
- **Production GPU infotainment presets & streaming (`render_bowl_opengl.py`):**
  added `--view-mode orbit|chase|topdown|split` (`split` renders top-down 360°
  and 3D chase side by side), double-buffered PBO DMA upload (`--use-pbo`),
  `GPUBowlSession` context manager for multi-frame playback, and `--lut-precision float16`
  (`RG16F`/`RGBA16F`, halving LUT VRAM footprint with **46.25 dB PSNR / 0.99900 SSIM**
  vs. `float32` CPU reference).
- **Arc-length 3D bowl UV parameterization (`--uv-mode arc_length`):**
  Gauss–Legendre radial 3D surface arc-length mapping in `svm/geometry.py`,
  giving uniform **14.45 px/m** wall texel density on steep `c=0.35` walls where
  `planar_xy` drops to `6.85 px/m` (**2.11×** higher rim resolution).
- **Checkerboard-free field drift self-calibration (`svm.calibration.refine_extrinsics_photometric`):**
  coarse-to-fine unquantized float64 bilinear photometric alignment on natural
  `Z = 0` overlap textures (recovers 1–1.5° mount bumps from `1.70° → 0.49°` and
  overlap MAE `22.44 → 8.84 / 255`).
- **End-of-Line (EOL) factory calibration gates (`--eol-check`)** via
  `svm.calibration.validate_eol_calibration`.
- **Radial lens vignetting & non-Lambertian simulation/correction:**
  vignetting + wet-asphalt specular sheen in `svm/synthetic.py`; log-space radial
  polynomial estimator `estimate_radial_vignetting` and correction in `svm/photometric.py`.
- **Real-time CPU multi-band composition (`compose_multiband_from_luts`)** and
  dynamic split-screen reverse-parking sequence demo (`pipeline/gpu_render/render_parking_demo.py`).
- **Experiments 5–7** in `experiments/run_ablation_suite.py` and **8 new tests** in
  `tests/test_v04_production.py` (**61 tests total**).

### Known limitations
- Real-time GPU rendering uses LUT weights (`radial`, `seam_feather`, `hard_seam`);
  multi-band Laplacian blending runs on the CPU path (~2.02 FPS at `1000×1000`)
  and is not yet implemented as a multi-pass OpenGL FBO pyramid.
- Photometric self-calibration optimizes rotation around each camera's optical
  center by default (`optimize_translation=False`) to avoid planar depth-rotation
  ambiguity; large physical bracket translations still require checkerboard calibration.
- Validation remains synthetic (including vignetting and specular ground); real
  vehicle camera logs are not bundled in the repository.

## 0.3.0 — Research-validity release

v0.2 made the pipeline modular and reproducible, but a review found that several
reported results did not measure what they claimed. This release fixes the
underlying code and re-runs the affected experiments. **The v0.2 numbers for the
bowl parallax ("−54.9%"), the blending ranking, and "consistent" refinement gains
are withdrawn.**

### Fixed
- **Bowl defaults produced an almost-flat bowl.** The flat floor (2.5 m rectangle
  + 1.5 m margin) reached beyond the 4.8 m rim on the diagonals, so the rim was
  0.32 m high on the axes and 0 m at 45°. The bowl now has its own ±10 m texture
  grid (`BOWL_X_RANGE`, `BOWL_Y_RANGE`, `BOWL_PIXELS_PER_METER`), a 9.5 m rim, and
  a flat floor sized to the car and calibration pads; the rim rises 2.6–5.1 m in
  every direction. Regression tests in `tests/test_v03_validity.py`.
- **Gain compensation never reached the real-time path.** Gains are now stored in
  each LUT (`gain`), folded into the CPU real-time weights, exported to
  `meta.json` (`camera_gains_rgb`) and applied in the shader (`uGain[4]`).
- **`seam_feather` seams were fixed at 45°.** Seams now point at the vehicle
  corners (`SEAM_ANGLE_DEG`, 21.6° for the default car); front/back and side
  sectors get their own widths.
- **Benchmarks reused stale assets.** `run_benchmarks.py` rebuilt the demo only
  when no GPU metadata existed, so a config change silently produced parity for
  old geometry. It now rebuilds by default (`--reuse-workspace` to skip) and
  stores repo-relative paths in `results.json`.
- GPU top-down projection and perspective camera now read the bowl extents from
  `meta.json` instead of assuming ±5 m.
- **CPU outputs truncated instead of rounding.** `astype(uint8)` floored every
  composited pixel while the GPU rounds to nearest; static textures also
  quantised gained frames twice. CPU paths now round once, so the static texture
  and the real-time CPU output are identical and shader parity rises from
  56.3 dB to 65.0 dB PSNR (MAE 0.020/255). Experiment 2–3 values moved in the
  second decimal.

### Changed (experiments)
- **Experiment 3 (blending)** now uses one fixed region for every method and two
  separate axes: error-field gradient (seam visibility, blur is not rewarded) and
  ghost fraction (mixed colours no camera saw). Result: a trade-off, not a winner.
- **Experiment 4 (parallax)** ray-traces against the configured `bowl_z`
  (`svm.geometry.ray_surface_intersection`) and reports signed displacement,
  including ground points, which the bowl pulls toward the car.
- **Experiment 1b** reports mean ± std, 95% CI of the paired difference and a
  Wilcoxon signed-rank p-value per noise level. Refinement is not significant at
  σ = 1.0 px.
- **Experiment 1** records the selected intrinsic stage and states that the
  noise-free, same-model dataset tests self-consistency only.
- `experiments/results.json` records library versions and seeds.
- CPU↔GPU parity is described as a shader check (orthographic top-down), not a
  validation of the 3D geometry.

### Added
- `svm.metrics`: `blend_evaluation_region`, `error_field_gradient`, `masked_mae`,
  `ghost_fraction`.
- `svm.geometry.ray_surface_intersection`.
- `docs/images/experiments/blending_tradeoff.png`.
- 13 tests (52 total).

### Known limitations
- `--blend-mode multiband` remains offline-only (static textures); real-time
  LUTs use radial weights.
- Gains are solved once at stitching time, not per frame.
- All experiments use synthetic Lambertian scenes; there is no real-camera
  benchmark yet.
