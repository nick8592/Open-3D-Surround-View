# 4. Evaluation Metrics & Validation Methodology

Rigorous evaluation of a Surround-View Monitor requires separating **intrinsic lens accuracy**, **extrinsic pose accuracy**, **photometric/structural overlap consistency**, **seam smoothness**, and **CPU↔GPU rendering parity**. All reusable metrics live in [`svm/metrics.py`](../svm/metrics.py) and [`svm/calibration.py`](../svm/calibration.py).

---

## 4.1 Intrinsic Calibration Metrics

1. **RMS Reprojection Error (`calibrate_intrinsic.py`):**
   $$\text{RMS} = \sqrt{\frac{1}{MN}\sum_{m=1}^{M}\sum_{i=1}^{N}\left\|\pi_{\text{fish}}(\mathbf{K}, \mathbf{D}, \mathbf{r}_m, \mathbf{t}_m; \mathbf{X}_i) - \mathbf{u}_{m,i}\right\|_2^2}$$
   Target: $< 0.5\text{ px}$ for clean synthetic or high-resolution physical captures.
2. **Plumb-Line Straightness Error (`evaluate_intrinsic.py`):**
   Undistorts detected checkerboard corners via `cv2.fisheye.undistortPoints(..., P=new_K)`, fits an $L_2$ line (`cv2.fitLine`) to each row and column, and reports perpendicular distance mean, max, and variance in pixels. Straight physical grid edges must remain straight after undistortion.

---

## 4.2 Extrinsic Pose & Reprojection Metrics

1. **3D→2D Fisheye Reprojection Error (`evaluate_extrinsic.py`):**
   Reports `mean_px`, `rmse_px`, and `max_px` using the exact same corner detector (`findChessboardCornersSB` + CLAHE fallback), 180°-reversal handling, and parametric pad geometry as calibration.
2. **SE(3) Ground-Truth Pose Errors (`svm/metrics.py`, when GT is known):**
   - **Translation error** (distance between optical centers $\mathbf{C} = -\mathbf{R}^T\mathbf{t}$):
     $$e_t = \|\mathbf{C}_{\text{est}} - \mathbf{C}_{\text{gt}}\|_2$$
   - **Geodesic rotation error on $SO(3)$:**
     $$e_R = \arccos\!\left(\operatorname{clip}\!\left(\frac{\operatorname{tr}(\mathbf{R}_{\text{gt}}^T \mathbf{R}_{\text{est}}) - 1}{2}, -1, 1\right)\right)$$

---

## 4.3 BEV Overlap Alignment Metrics (`evaluate_bev.py`)

For each adjacent corner pair $\Omega_{ij} = \text{valid}_i \cap \text{valid}_j$ (slightly eroded to exclude remap borders), we compute:

- **MAE / RMSE / P95** of grayscale absolute difference $|I_i - I_j|$ in `[0, 255]`
- **PSNR (dB):** $20 \log_{10}(255 / \text{RMSE})$
- **SSIM** (Wang et al., 2004): structural similarity over an $11\times11$ Gaussian window ($\sigma = 1.5$, $C_1 = (0.01 \cdot 255)^2$, $C_2 = (0.03 \cdot 255)^2$)
- **Sobel Gradient Correlation:** Pearson correlation of 3×3 Sobel gradient magnitudes inside the overlap region

### Interpreting Overlap MAE on the Bundled Sample (`data/sample/`)
> **Correction to Earlier Documentation:** An earlier revision of this document quoted `~47.7/255.0` and claimed uniform MAE alone proves perfect alignment. That interpretation is incorrect for two reasons:
> 1. **Per-camera object visibility:** In the original Blender capture script, `Calib_Pad_Front` was hidden from `Cam_Left`/`Cam_Right` (and `Calib_Pad_Back` likewise) so corner detectors would isolate a single pad. Where a side camera's wide FOV overlaps the front/back pad, one camera sees a black checkerboard and the other sees bare white floor—inflating photometric error regardless of calibration accuracy.
> 2. **Raised 3D corner blocks:** The four dark corner squares in `data/sample/` extend above $Z = 0$, introducing genuine parallax wedges around their edges in the flat-ground projection.
>
> `capture_extrinsic.py` now renders a second **consistent-visibility** set (`images_eval/`) for stitching and evaluation. On the legacy `data/sample/` images, `evaluate_bev.py` measures:

| Corner Pair | Overlap (px) | MAE (/255) | RMSE (/255) | P95 (/255) | PSNR (dB) | SSIM | GradCorr |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cam_Front \| Cam_Left` | 107,640 | 9.49 | 28.69 | 31.0 | 18.98 | 0.921 | +0.219 |
| `Cam_Front \| Cam_Right` | 107,640 | 9.56 | 28.89 | 31.0 | 18.92 | 0.921 | +0.207 |
| `Cam_Back \| Cam_Left` | 107,155 | 11.29 | 34.91 | 133.0 | 17.27 | 0.919 | +0.258 |
| `Cam_Back \| Cam_Right` | 107,170 | 10.91 | 33.97 | 130.0 | 17.51 | 0.919 | +0.251 |
| **Mean** | — | **10.31** | — | — | — | **0.920** | — |

The pure ground floor ($Z = 0$) in `evaluation_error_heatmap.png` is near zero error (deep blue), while the bright wedges occur exclusively on the elevated corner blocks and hidden checkerboard edges.

---

## 4.4 Seam Discontinuity Ratio (legacy) and Its Limits

`svm.metrics.compute_seam_discontinuity` compares the mean Sobel gradient along a dominant-camera transition (`seam_band`) with valid non-seam pixels (`interior`):

$$
\text{Seam Ratio} = \frac{\mathbb{E}_{p \in \text{seam\_band}}\|\nabla I(p)\|_2}{\mathbb{E}_{p \in \text{interior}}\|\nabla I(p)\|_2}
$$

It is only comparable between images that share the **same** seam mask (as in Experiment 2, where only the gains change). It should not be used to rank blending methods: each method has a different seam location, and blurring the image lowers the ratio, so it rewards exactly the averaging that causes ghosting.

## 4.5 Blending Metrics on a Fixed Region (v0.3)

For comparing blending methods, Experiment 3 uses three metrics on one shared region, `blend_evaluation_region` (pixels seen by ≥ 2 cameras, eroded 2 px):

- **Error-field gradient** (`error_field_gradient`): with a reference $I_{\text{ref}}$ (the same scene without exposure drift), $E = G_\sigma * (I - I_{\text{ref}})$ and the score is the mean / p99 of $\|\nabla E\|$. Content cancels, so a hard exposure step scores high and blur is not rewarded.
- **Masked MAE** (`masked_mae`) against the same reference.
- **Ghost fraction** (`ghost_fraction`): among pixels where valid views disagree by more than τ = 30/255, the share whose output is more than τ/2 from **every** valid view, i.e. a colour no camera saw. Hard seams score 0 by construction, so read it together with the error-field gradient. It does not detect objects truncated at a seam.

---

## 4.6 CPU ↔ GPU Shader Parity

`benchmarks/run_benchmarks.py` rebuilds the demo assets (unless `--reuse-workspace`) and renders the OpenGL 3.3 Core pipeline in `--top-down --unlit` orthographic mode at the bowl LUT resolution (`1000×1000`, ±10 m). It compares pixel-for-pixel with `bowl_texture.png` over observed texels (`r <= 9.2 m`, `total_w > 1e-3`):

| Metric | Value (`Apple M1 Pro`, `643,996 px`) |
|---|---|
| MAE | **0.020 / 255** |
| RMSE | **0.143 / 255** |
| P99 Absolute Diff | **1.0 / 255** |
| Max Absolute Diff | **3.0 / 255** |
| PSNR | **65.02 dB** |
| SSIM | **0.99975** |

**Scope.** This confirms that coordinates, texel-centre UVs, LUT sampling, gains and alpha blending agree between the CPU reference and the GLSL fragment shader. The orthographic top-down view discards Z, so it does **not** test the 3D surface, depth handling or the perspective view.
