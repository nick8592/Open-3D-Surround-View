# 1. Fisheye Camera Calibration & Coordinate Systems

This document formalizes the coordinate conventions, equidistant fisheye lens model, intrinsic/extrinsic calibration algorithms, and practical numerical pitfalls implemented in [`svm/calibration.py`](../svm/calibration.py), [`svm/geometry.py`](../svm/geometry.py), and [`pipeline/calibration/`](../pipeline/calibration/).

---

## 1.1 Vehicle Coordinate System (ISO 8855 Axes, Vehicle-Center Origin)

All 3D geometry, camera extrinsics, BEV grids, and 3D bowl meshes share a single right-handed world frame aligned with the **ISO 8855** axis directions:

- **$+X$ axis:** Forward (vehicle longitudinal axis, front bumper direction)
- **$+Y$ axis:** Left (vehicle lateral axis)
- **$+Z$ axis:** Up (perpendicular to the ground plane $Z = 0$)

> **Origin Convention Note:** Formal ISO 8855:2011 places the vehicle datum at the rear-axle midpoint (or a manufacturer reference point). In this repository, the origin $(0, 0, 0)$ is intentionally placed at the **geometric center of the vehicle footprint on the ground plane ($Z = 0$)** for front/rear symmetry across the four surround cameras and bowl mesh. To convert to a rear-axle frame, subtract the half-wheelbase/rear-axle offset $(x_{\text{ra}}, 0, 0)$ from all world points and camera centers.

The canonical OpenCV camera optical frame ($+Z_c$ forward along optical axis, $+X_c$ right, $+Y_c$ down) maps to a vehicle-aligned forward-facing camera via:

$$
\mathbf{R}_{c \to v}^{\text{base}} =
\begin{bmatrix}
0 & 0 & 1 \\
-1 & 0 & 0 \\
0 & -1 & 0
\end{bmatrix}
$$

Given OpenCV world-to-camera pose $(\mathbf{R}, \mathbf{t})$ where $\mathbf{X}_c = \mathbf{R}\mathbf{X}_w + \mathbf{t}$:

- **Camera optical center in world coordinates:** $\mathbf{C}_w = -\mathbf{R}^T \mathbf{t}$
- **Camera-to-vehicle rotation:** $\mathbf{R}_{\text{veh}} = \mathbf{R}^T (\mathbf{R}_{c \to v}^{\text{base}})^T$, decomposed via `ZYX` Euler angles $(\text{yaw}, \text{pitch}, \text{roll})$.

---

## 1.2 Kannala–Brandt Equidistant Fisheye Model

Wide-angle automotive cameras (~180°–195° FOV) violate the rectilinear pinhole projection $r = f \tan\theta$ near the periphery. We adopt the generic **equidistant fisheye model** (Kannala & Brandt, 2006) implemented in OpenCV (`cv2.fisheye`) and mirrored explicitly for educational inspection in `svm.calibration.project_fisheye_equidistant_numpy`:

1. Transform a world point $\mathbf{X}_w \in \mathbb{R}^3$ to camera coordinates:
   $$\mathbf{X}_c = [X_c, Y_c, Z_c]^T = \mathbf{R}\mathbf{X}_w + \mathbf{t}$$
2. Compute the incidence angle $\theta$ from the optical axis:
   $$r_{xy} = \sqrt{X_c^2 + Y_c^2}, \qquad \theta = \operatorname{atan2}(r_{xy}, Z_c)$$
3. Apply the odd-degree radial distortion polynomial with $\mathbf{D} = (k_1, k_2, k_3, k_4)$:
   $$\theta_d = \theta\left(1 + k_1 \theta^2 + k_2 \theta^4 + k_3 \theta^6 + k_4 \theta^8\right)$$
4. Map onto distorted normalized image coordinates:
   $$x_d = \frac{\theta_d}{r_{xy}} X_c, \qquad y_d = \frac{\theta_d}{r_{xy}} Y_c$$
5. Apply the intrinsic matrix $\mathbf{K}$:
   $$\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \begin{bmatrix} f_x & \alpha & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} x_d \\ y_d \\ 1 \end{bmatrix}$$

> **Note on `fx / fy` Aspect Ratio:** In the bundled sample [`data/sample/calibration.yaml`](../data/sample/calibration.yaml), $f_x = 561.48$ and $f_y = 449.18$, giving $f_x / f_y = 1.2500 = 1920 / 1536$. This reflects an aspect-stretched sensor mapping from the original Blender render (the raw fisheye circle appears horizontally elliptical). Our projection mask therefore supports `MASK_MODE = "elliptical"`, while the pure-Python synthetic rig in `svm/synthetic.py` uses square pixels ($f_x = f_y$).

---

## 1.3 Two-Stage Intrinsic Calibration (Avoiding High-Order Divergence)

Using planar checkerboard captures (Zhang, 2000), `pipeline/calibration/calibrate_intrinsic.py` detects inner corners with OpenCV's sector-based detector (`cv2.findChessboardCornersSB` with `EXHAUSTIVE | ACCURACY` flags), falling back to CLAHE-enhanced `findChessboardCorners` + `cornerSubPix`.

**Important Numerical Pitfall:** Calling `cv2.fisheye.calibrate` directly with $\mathbf{K} = \mathbf{0}$ and all four distortion parameters $(k_1, k_2, k_3, k_4)$ free can diverge catastrophically—even on noise-free synthetic corners—when the calibration target does not saturate the full peripheral FOV (we observed RMS $> 10^3\text{ px}$ with $k_3, k_4$ oscillating violently).

To guarantee stable convergence, `calibrate_intrinsic.py` uses a **two-stage coarse-to-fine solve**:

1. **Stage 1 (well-conditioned initialization):** Solve $(\mathbf{K}, k_1, k_2)$ with `CALIB_FIX_K3 | CALIB_FIX_K4 | CALIB_FIX_SKEW`.
2. **Stage 2 (full refinement):** Initialize from Stage 1 with `CALIB_USE_INTRINSIC_GUESS` and free $(k_1, k_2, k_3, k_4)$. Keep Stage 2 only if it converges cleanly with a meaningful improvement ($\text{RMS}_2 < 0.99 \cdot \text{RMS}_1$), avoiding overfitting peripheral polynomial terms that degrade ground-edge extrapolation.

---

## 1.4 Extrinsic Calibration: SQPNP + Direct Fisheye Refinement

For each surround camera, a planar ground calibration pad ($Z = 0$) is defined parametrically by `(pattern_w, pattern_h, square_size)` and center `(cx, cy)` in `svm.geometry.get_pad_3d_points` (shared identically by calibration and evaluation).

### Pose Solving & 180° Ambiguity Resolution
Symmetric ground checkerboards may be returned in 180°-reversed corner order by OpenCV detectors. `svm.calibration.solve_camera_pose`:

1. Undistorts both forward and reversed corner orderings via `cv2.fisheye.undistortPoints(..., P=K)`.
2. Solves each hypothesis with **SQPNP** (Terzakis & Lourakis, 2020; `cv2.SOLVEPNP_SQPNP`).
3. Selects the physically valid pose above ground ($Z > 0$) whose optical center is closer to the vehicle origin in the $XY$ plane.

### Direct Fisheye Image-Plane Refinement (`--refine`)
Because `SOLVEPNP_SQPNP` minimizes residuals in the *undistorted pinhole plane*, angular errors near the periphery of a wide-angle lens receive disproportionate weight compared to raw sensor pixels. Passing `--refine` to `calibrate_extrinsic.py` performs robust Trust-Region Reflective (`scipy.optimize.least_squares(..., loss="soft_l1")`) optimization directly on the raw equidistant fisheye image plane:

$$
\min_{\mathbf{r}, \mathbf{t}} \sum_{i=1}^{N} \rho\!\left(\left\|\pi_{\text{fish}}(\mathbf{K}, \mathbf{D}, \mathbf{r}, \mathbf{t}; \mathbf{X}_i) - \mathbf{u}_i\right\|_2\right)
$$

See [06_experiments_and_ablations.md](06_experiments_and_ablations.md) for Monte Carlo comparisons showing consistent translation, rotation, and reprojection improvements under corner noise.

---

## References
Full BibTeX entries are provided in [`docs/references.bib`](references.bib):
- Kannala & Brandt (2006), *IEEE TPAMI* — Equidistant fisheye model
- Zhang (2000), *IEEE TPAMI* — Planar checkerboard calibration
- Terzakis & Lourakis (2020), *ECCV* — SQPNP
- ISO 8855:2011 — Automotive coordinate axis definitions
