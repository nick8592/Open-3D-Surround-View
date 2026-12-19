# 6. Reproducible Experiments & Ablation Suite

To make **Open-3D-Surround-View** directly usable for research and coursework **without requiring Blender**, [`svm/synthetic.py`](../svm/synthetic.py) implements an analytical equidistant fisheye ray-tracer with exact ground-truth $(\mathbf{K}, \mathbf{D}, \mathbf{r}_k, \mathbf{t}_k)$, procedural parking markings, metric 1 m ground grid, and 3D vertical obstacles (bollards and boxes).

Run the entire suite in one command:

```bash
python3 experiments/run_ablation_suite.py
```

Outputs are saved to [`experiments/results.json`](../experiments/results.json) and `docs/images/experiments/`.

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

> **Key Takeaway:** Two-stage fisheye calibration (`CALIB_FIX_K3 | CALIB_FIX_K4` followed by `CALIB_USE_INTRINSIC_GUESS`) completely eliminates the catastrophic divergence (`RMS > 1000 px`) we observed when optimizing all four distortion parameters from scratch with `cv2.fisheye.calibrate`.

---

## Experiment 1b: Extrinsic Noise Sensitivity — SQPNP vs. Fisheye TRF Refinement

Monte Carlo evaluation across **30 trials × 4 cameras** per corner-noise level $\sigma \in \{0.0, 0.25, 0.5, 1.0, 1.5, 2.0\}\text{ px}$ under strong equidistant distortion ($\mathbf{D} = [0.06, -0.04, 0.012, -0.002]$):

![Extrinsic Calibration Noise Sensitivity](images/experiments/noise_ablation.png)

| Noise $\sigma$ (px) | SQPNP Trans (mm) | Refined Trans (mm) | SQPNP Rot (°) | Refined Rot (°) | SQPNP Reproj (px) | Refined Reproj (px) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.00 | 0.00 | 0.000° | 0.000° | 0.000 | 0.000 |
| 0.25 | 1.73 | **1.57** | 0.061° | **0.056°** | 0.300 | **0.299** |
| 0.50 | 3.63 | **3.40** | 0.129° | **0.123°** | 0.610 | **0.607** |
| 1.00 | 6.95 | **6.69** | 0.242° | **0.235°** | 1.198 | **1.192** |
| 1.50 | 10.53 | **10.02** | 0.380° | **0.365°** | 1.826 | **1.818** |
| 2.00 | 15.41 | **13.77** | 0.555° | **0.506°** | 2.400 | **2.387** |

Direct non-linear refinement on the raw fisheye image plane consistently outperforms undistorted-plane SQPNP across every noise level (reducing camera-center error by **~10.6%** at $\sigma = 2.0\text{ px}$).

---

## Experiment 2: Photometric Gain & White-Balance Compensation

Applies realistic independent auto-exposure (`0.74× – 1.32×`) and BGR white-balance drift across the four cameras on the flat metric parking lot scene:

![Photometric Gain Ablation](images/experiments/gain_ablation.png)

| Method | Overlap MAE (/255) | PSNR (dB) | SSIM | Hard-Seam Ratio |
|---|---:|---:|---:|---:|
| No Compensation | 31.23 | 18.06 | 0.8153 | 1.43× |
| Scalar Luminance Gain (`--gain-comp`) | 9.22 | 25.66 | 0.8983 | 0.96× |
| **Per-Channel BGR Gain (`--gain-comp-per-channel`)** | **7.60** | **26.05** | **0.9008** | **0.93×** |

Scalar gain compensation removes **70.5%** of overlap intensity mismatch; extending to per-channel BGR gains further resolves the color-temperature tint (**75.7%** total MAE reduction).

---

## Experiment 3: Blending Strategy Comparison

Evaluates four blending strategies under mild exposure drift (`0.85× – 1.22×`) with four **1.5 m vertical red/white bollards** placed directly in the camera overlap corners:

![Blending Strategy Comparison](images/experiments/blending_comparison.png)

| Blend Mode | Seam Grad | Interior Grad | Seam/Interior Ratio | Visual Behavior on Corner Bollard |
|---|---:|---:|---:|---|
| `hard_seam` | 50.58 | 41.29 | 1.225× | Sharp single bollard, visible diagonal exposure step |
| `radial` | 34.75 | 40.63 | **0.855×** | Smooth exposure, **double-vision ghosted bollard** |
| `seam_feather` (±12°) | 37.96 | 40.56 | 0.936× | Smooth narrow transition, single bollard |
| `multiband` (5-level) | 39.17 | 41.36 | 0.947× | Smooth low-frequency exposure **and** sharp single bollard |

---

## Experiment 4: 2D BEV vs. 3D Bowl Parallax Distortion

Compares the flat $Z = 0$ plane projection against the parabolic $C^1$ bowl wall ($c = 0.5\text{ m}^{-1}$) on the same parking scene with 1.5 m bollards and 1.1 m side obstacles:

![2D BEV vs 3D Bowl Parallax](images/experiments/bev_vs_bowl_parallax.png)

For a camera mounted at $h_{\text{cam}} = 1.25\text{ m}$ viewing an obstacle at horizontal distance $s = 2.5\text{ m}$:
- At object height $h_{\text{obj}} = 0.50\text{ m}$, flat $Z = 0$ projection displaces the top radially by **`1.64 m`**.
- Intersecting the same ray with the parabolic bowl wall reduces radial displacement to **`0.74 m`** (**54.9% reduction**).
