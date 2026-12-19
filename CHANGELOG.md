# Changelog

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
