# 6. Reproducible Experiments & Ablation Suite

To make **Open-3D-Surround-View** directly usable for research and coursework **without requiring Blender**, [`svm/synthetic.py`](../svm/synthetic.py) implements an analytical equidistant fisheye ray-tracer with exact ground-truth $(\mathbf{K}, \mathbf{D}, \mathbf{r}_k, \mathbf{t}_k)$, procedural parking markings, metric 1 m ground grid, and 3D vertical obstacles (bollards and boxes).

Run the entire suite in one command:

```bash
python3 experiments/run_ablation_suite.py
```

Outputs are saved to [`experiments/results.json`](../experiments/results.json) and `docs/images/experiments/`. The JSON also records the Python / NumPy / OpenCV / SciPy versions and the random seeds, because the calibration numbers depend on the OpenCV build.

> **v0.3 corrections.** v0.2 of this page reported three results that did not hold up under review: a "54.9% parallax reduction" computed against an idealised wall rather than the configured bowl, a blending ranking based on a metric that rewarded blur and was measured on different regions per method, and a refinement claim of "consistent" improvement without significance testing. Experiments 1b, 3 and 4 below were redesigned and re-run; the old numbers should not be cited.

---

## Experiment 1: End-to-End Blender-Free Calibration

Generates 15 diverse intrinsic checkerboard views plus 4 ground-pad extrinsic views (`960×720`, square-pixel equidistant fisheye with $f_x = f_y = 255.0\text{ px}$, $c_x = 479.5$, $c_y = 359.5$, $\mathbf{D} = [0.025, -0.018, 0.005, -0.0012]$) and executes the exact same `calibrate_intrinsic.py` → `evaluate_intrinsic.py` → `calibrate_extrinsic.py --refine` → `evaluate_extrinsic.py` pipeline used for real data.

- **Intrinsic Calibration (15/15 views, parsimonious Stage 1 selected):**
  - Stage-1 RMS ($k_1, k_2$): **`0.1898 px`** (Stage 2 did not yield $\ge 1\%$ RMS reduction, so `k3 = k4 = 0` is kept to avoid overfitting)
  - Recovered $f_x = 255.15\text{ px}$ (**0.060% error**), $f_y = 255.19\text{ px}$ (**0.076% error**), $f_x/f_y = 0.9998$
  - Plumb-line straightness mean error: **`0.0572 px`** (max `0.1986 px`)
- **Extrinsic Calibration (vs. exact SE(3) ground truth):**

| Camera | Translation Error (mm) | Geodesic Rotation Error (deg) | Mean Reprojection (px) |
|---|---:|---:|---:|
| `Cam_Front` | 1.01 | 0.0992° | 0.1410 |
| `Cam_Back` | 1.72 | 0.0885° | 0.2554 |
| `Cam_Left` *(auto-reversed)* | 3.84 | 0.1191° | 0.1704 |
| `Cam_Right` | 1.83 | 0.1381° | 0.2362 |

> **Scope:** the dataset is noise-free and rendered with the same equidistant model the solver fits, so these numbers verify the pipeline's self-consistency (detection, ordering, two-stage solve, pose disambiguation). They are not an estimate of accuracy on a real lens. `intrinsic_stage_selected` in `results.json` records which stage was kept.

> **Key Takeaway:** Two-stage fisheye calibration (`CALIB_FIX_K3 | CALIB_FIX_K4` followed by `CALIB_USE_INTRINSIC_GUESS`) completely eliminates the catastrophic divergence (`RMS > 1000 px`) we observed when optimizing all four distortion parameters from scratch with `cv2.fisheye.calibrate`.

---

## Experiment 1b: Extrinsic Noise Sensitivity — SQPNP vs. Fisheye TRF Refinement

Monte Carlo evaluation across **30 trials × 4 cameras** per corner-noise level $\sigma \in \{0.0, 0.25, 0.5, 1.0, 1.5, 2.0\}\text{ px}$ under strong equidistant distortion ($\mathbf{D} = [0.06, -0.04, 0.012, -0.002]$):

![Extrinsic Calibration Noise Sensitivity](images/experiments/noise_ablation.png)

Each (trial, camera) pair is one paired sample (n = 120 per noise level). The table reports mean ± sample std of the camera-centre error, the 95% CI of the paired difference (refined − SQPNP), and the Wilcoxon signed-rank p-value.

| Noise $\sigma$ (px) | SQPNP trans (mm) | Refined trans (mm) | Paired diff 95% CI (mm) | Wilcoxon p (trans) | Wilcoxon p (rot) |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.00 | 0.00 | — | — (identical) | — |
| 0.25 | 1.73 ± 0.91 | 1.57 ± 0.83 | [−0.24, −0.09] | 2.6e−5 | 3.4e−4 |
| 0.50 | 3.63 ± 1.74 | 3.40 ± 1.64 | [−0.38, −0.08] | 0.010 | 0.036 |
| 1.00 | 6.95 ± 4.14 | 6.69 ± 3.83 | [−0.55, +0.03] | 0.057 | 0.071 |
| 1.50 | 10.53 ± 5.84 | 10.02 ± 5.12 | [−1.06, +0.04] | 0.033 | 0.090 |
| 2.00 | 15.41 ± 8.71 | 13.77 ± 7.56 | [−2.34, −0.93] | 2.3e−5 | 3.1e−4 |

**Reading the result.** Refinement lowers the mean error at every noise level, but the effect is small relative to the trial-to-trial spread and is **not significant at σ = 1.0 px** (CI crosses zero, p = 0.057), nor for rotation at σ ∈ {1.0, 1.5}. The ~10.6% reduction at σ = 2.0 px is significant. The mean reprojection error also drops, but that is expected by construction (the refinement minimises exactly that residual), so it is not evidence on its own.

---

## Experiment 2: Photometric Gain & White-Balance Compensation

Applies realistic independent auto-exposure (`0.74× – 1.32×`) and BGR white-balance drift across the four cameras on the flat metric parking lot scene:

![Photometric Gain Ablation](images/experiments/gain_ablation.png)

| Method | Overlap MAE (/255) | PSNR (dB) | SSIM | Hard-Seam Ratio |
|---|---:|---:|---:|---:|
| No Compensation | 31.23 | 18.06 | 0.8153 | 1.43× |
| Scalar Luminance Gain (`--gain-comp`) | 9.30 | 25.62 | 0.8986 | 0.96× |
| **Per-Channel BGR Gain (`--gain-comp-per-channel`)** | **7.68** | **26.03** | **0.9006** | **0.93×** |

Scalar gain compensation removes **70.2%** of overlap intensity mismatch; extending to per-channel BGR gains further resolves the color-temperature tint (**75.4%** total MAE reduction).

Since v0.3 the solved gains are stored in each LUT (`gain` field) and exported to the GPU (`camera_gains_rgb` → `uGain[4]`), so compensation applies to every real-time frame on both the CPU and GPU paths. In v0.2 they only affected the static preview texture. The gains are solved once at stitching time; per-frame re-estimation for changing exposure is not implemented.

---

## Experiment 3: Blending Trade-off — Seam Visibility vs. Ghosting

Every method is evaluated on **one fixed region**: pixels seen by at least two cameras, eroded by 2 px (`svm.metrics.blend_evaluation_region`). Two scenes isolate the two failure modes:

- **Photometric scene** — ground only, per-camera exposure `0.85×–1.22×`. The reference is the same ground rendered with unit exposure (all views agree there).
  - *Seam visibility* = gradient of the photometric **error field** $E = I_{\text{blend}} - I_{\text{ref}}$ after a σ = 3 px Gaussian (`error_field_gradient`). Scene content cancels in $E$, so blurring the image is not rewarded; a hard exposure step is.
  - *Fidelity* = MAE against the reference.
- **Geometric scene** — four 1.5 m bollards and two parked boxes, no exposure drift.
  - *Ghosting* = among pixels where the contributing views disagree (> 30/255), the fraction whose output matches **none** of those views (> 15/255 from each) (`ghost_fraction`).

![Blending trade-off](images/experiments/blending_comparison.png)

| Blend mode | Error-gradient p99 ↓ | Error-gradient mean ↓ | MAE vs. ref ↓ | Ghost fraction ↓ |
|---|---:|---:|---:|---:|
| `hard_seam` | 2.99 | 0.400 | 10.17 | **0.000** |
| `radial` (1 − r²) | **1.20** | **0.155** | **4.64** | 0.903 |
| `seam_feather`, 45° seams (v0.2 default) | 2.18 | 0.300 | 7.42 | 0.249 |
| `seam_feather`, 21.6° seams (car corners, v0.3) | 2.43 | 0.363 | 10.61 | 0.028 |
| `multiband` (5 levels) | 2.44 | 0.371 | 9.53 | 0.082 |

![Trade-off scatter](images/experiments/blending_tradeoff.png)

**Reading the result.** No method wins both axes. Wide blending (`radial`) hides exposure differences best but mixes views almost everywhere they disagree, which produces the double bollard in the bottom row. `hard_seam` never ghosts but shows the full exposure step. The narrow-band methods sit in between; `multiband` and car-corner `seam_feather` give low ghosting with a moderate seam. This **replaces** the v0.2 conclusion that `multiband` gives "smooth exposure and a sharp bollard": its seam visibility here is close to `hard_seam`, because the exposure difference is not removed by blending; gain compensation (Experiment 2) is what removes it.

Limitations: `ghost_fraction` does not see objects that a hard seam cuts off (the bollard in the `hard_seam` crop is truncated at the seam, but that is not a "mixed" colour). The scene is synthetic with Lambertian shading.

---

## Experiment 4: 2D BEV vs. the Configured 3D Bowl — Ray-Traced Parallax

A pole of height $h$ stands at distance $d$ from the vehicle centre on the outward axis of `Cam_Front` (camera height 0.78 m) or `Cam_Left` (1.25 m). The pole top $P$ appears where the camera ray through $P$ meets the projection surface. We intersect that ray exactly (`svm.geometry.ray_surface_intersection`) with (a) the plane $Z = 0$ and (b) the **configured** `bowl_z` from `config.py`, and report the signed radial displacement of the hit point from the pole base (positive = pushed away from the car). $h = 0$ is a plain ground point.

![2D BEV vs 3D Bowl Parallax](images/experiments/bev_vs_bowl_parallax.png)

| Camera, $h$, $d$ | Flat plane (m) | Configured bowl (m) |
|---|---:|---:|
| Front, 0.5 m, 4 m | +2.95 | +1.78 |
| Front, 0.5 m, 6 m | +6.52 | +0.47 |
| Front, 1.0 m, 4 m | never hits (pole top above camera) | +4.09 |
| Left, 0.5 m, 4 m | +1.97 | +0.66 |
| Left, 1.0 m, 6 m | +19.80 | −0.11 |
| Front, **ground point**, 8 m | 0.00 | **−1.99** |
| Left, **ground point**, 8 m | 0.00 | **−2.91** |

**Reading the result.**
- Inside the flat floor (front: $d \le 4.5$ m, sides: $|y| \le 3.0$ m) the bowl and the plane are the same surface, so near objects get **no** benefit from the bowl. The gain appears only once the ray reaches the wall.
- Beyond the wall, elevated points are displaced far less (e.g. 6.52 m → 0.47 m), and points the plane cannot show at all (above camera height) land on the wall.
- The cost is on the ground: a ground point on the wall is pulled toward the car (−2.0 to −2.9 m at 8 m), because the wall is not where the ground is. This is the usual bowl trade-off and is the reason the flat floor is kept large enough to hold the calibration pads.

v0.2 reported "−54.9%" from a ray intersected with a wall that started at the pole's base, not with the configured bowl (which was flat at that distance and only ~0.3 m high at its rim). That number is withdrawn.

---

## Experiment 5: Dynamic Driving Sequence — Fixed vs. Online Gain Tracking

Simulates a 24-frame reverse-parking maneuver (`640×480`) where the rear camera enters a canopy shadow (`Cam_Back` exposure drops linearly from `1.05×` down to `0.63×` while `Cam_Front` stays at `1.05×–1.20×`):

![Dynamic Driving Sequence Gain Tracking](images/experiments/online_gain_sequence.png)

| Method | Final Frame Rear Overlap MAE (/255) | Sequence Mean MAE (/255) |
|---|---:|---:|
| No Gain Compensation | 26.22 | 15.39 |
| Static Frame-0 Gain (v0.3) | 26.56 | 15.65 |
| **Online Sparse Gain + EMA (v0.4)** | **21.56** | **12.53** |

Static stitching-time gains degrade once lighting shifts away from the calibration snapshot, whereas `OnlineGainCompensator` (with paired median-of-ratios outlier rejection) tracks the changing `Exp_Front / Exp_Back` ratio (`1.00× → 1.90×`, reaching `1.77×`) per frame using sparse LUT overlap samples even while adjacent 3D parked sedans introduce non-flat parallax in the rear overlap zone.

---

## Experiment 6: Checkerboard-Free Field Drift Self-Calibration

Simulates 1°–1.5° mount bumps on `Cam_Left`, `Cam_Back`, and `Cam_Right` alongside independent exposure drift (`0.86×–1.18×`). `svm.calibration.refine_extrinsics_photometric` runs coarse-to-fine unquantized bilinear optimization on natural $Z = 0$ road markings (no checkerboards):

![Photometric Self-Calibration](images/experiments/photometric_self_calib.png)

| State | Mean Rotation Error (°) | Overlap MAE (/255) | Overlap SSIM |
|---|---:|---:|---:|
| Ground Truth | 0.000° | 5.21 | 0.8608 |
| Bumped Mounts (1°–1.5°) | 1.696° | 22.44 | 0.5101 |
| **Photometric Self-Calibrated** | **0.489°** | **8.84** | **0.7737** |

---

## Experiment 7: 3D Bowl UV Parameterization (`planar_xy` vs. `arc_length`)

Compares surface texel resolution on a steep bowl wall ($c = 0.35\text{ m}^{-1}$, `tex_n = 600` across `±10 m`):

![Bowl UV Parameterization](images/experiments/arc_length_bowl_uv.png)

- **`planar_xy`:** surface resolution drops with wall slope as $1/\sqrt{1 + Z'^2}$, compressing rim walls down to **`6.85 px/m`** at $r = 9.0\text{ m}$.
- **`arc_length`:** allocates texture radius proportionally to 3D surface arc length, holding a uniform **`14.45 px/m`** across the steep wall (**`2.11×`** higher rim resolution).

## Experiment 8: Production Runtime Fault Injection

Run separately with `python3 experiments/run_fault_injection.py`. Method,
results, and figures are in
[`07_production_runtime.md` § 6](07_production_runtime.md#6-experiment-8-fault-injection).
