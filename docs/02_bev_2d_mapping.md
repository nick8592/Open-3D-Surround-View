# 2. 2D Bird's-Eye View (BEV) Mapping, Blending & Photometry

This document covers the reverse-projection geometry, pixel-center conventions, multi-camera blending strategies, photometric gain compensation, and Look-Up Table (LUT) runtime optimization implemented in [`svm/geometry.py`](../svm/geometry.py), [`svm/projection.py`](../svm/projection.py), and [`svm/photometric.py`](../svm/photometric.py).

---

## 2.1 Ground-Plane Assumption & Reverse Projection Mapping

For a 2D Bird's-Eye View covering $X \in [X_{\min}, X_{\max}]$ and $Y \in [Y_{\min}, Y_{\max}]$ at resolution $W \times H$, we construct a virtual ground plane at $Z = 0$.

Instead of *forward-mapping* camera pixels to the ground (which causes holes and aliasing), we perform **reverse projection**:

1. Generate pixel-center world coordinates $(X_{r,c}, Y_{r,c}, 0)$ via `svm.geometry.make_bev_grid`:
   $$X_{r} = X_{\max} - (r + 0.5)\frac{X_{\max} - X_{\min}}{H}, \qquad Y_{c} = Y_{\max} - (c + 0.5)\frac{Y_{\max} - Y_{\min}}{W}$$
   Row $0$ corresponds to $+X_{\max}$ (front / top of image), and column $0$ corresponds to $+Y_{\max}$ (left of image). This preserves exact origin symmetry: $X[r, c] = -X[H-1-r, c]$ and $Y[r, c] = -Y[r, W-1-c]$.
2. Project each 3D grid point through each camera's $(\mathbf{K}, \mathbf{D}, \mathbf{r}_k, \mathbf{t}_k)$ onto raw fisheye pixel coordinates $(u_k, v_k)$ using `cv2.fisheye.projectPoints`.
3. Mark a pixel valid if and only if:
   $$Z_{c,k} > 0 \quad\wedge\quad 0 \le u_k \le W_{\text{cam}} - 1 \quad\wedge\quad 0 \le v_k \le H_{\text{cam}} - 1 \quad\wedge\quad \text{finite}(u_k, v_k)$$
   Invalid entries are stored explicitly as `(-1.0, -1.0)` with `valid_mask = False`.

### Pixel-Center Alignment with OpenGL UVs
When uploading textures with OpenGL's bottom-left origin (NumPy array flipped vertically via `flipud`), `svm.geometry.world_xy_to_gl_uv` maps:
$$u_{\text{gl}} = \frac{Y_{\max} - Y}{Y_{\max} - Y_{\min}}, \qquad v_{\text{gl}} = \frac{X - X_{\min}}{X_{\max} - X_{\min}}$$
This guarantees exact half-texel alignment: pixel $(r=0, c=0)$ lands at $(u_{\text{gl}}, v_{\text{gl}}) = (0.5/W, 1 - 0.5/H)$.

---

## 2.2 Blending Modes & Weight Normalization

Each valid pixel receives a pre-normalized weight $w_k(r, c)$, normalized across cameras so $\sum_k \tilde{w}_k(r, c) = 1$ at every observed pixel. Four strategies are available via `--blend-mode`:

| Mode | Definition | Research / Visual Trade-off |
|---|---|---|
| `hard_seam` | Winner-take-all $\arg\max_k w_k$ | Sharpest edges, zero ghosting, but exposes exposure/alignment seams starkly. Ideal baseline. |
| `radial` | Elliptical/circular quadratic falloff $\max(0, 1 - d^2)$ | Very smooth exposure transitions, slightly broader ghosting zone on elevated 3D objects. |
| `seam_feather` | Angular smoothstep band $\pm\Delta\theta$ around seams pointing at the vehicle corners (`SEAM_ANGLE_DEG` = atan2(W/2, L/2) ≈ 21.6°; was a fixed 45° before v0.3) | Restricts blending to narrow corridors, reducing ghosting while staying LUT-friendly. The band half-width is capped at half the narrower sector. |
| `multiband` | 5-level Laplacian pyramid (Burt & Adelson, 1983) | Blends low frequencies broadly and high frequencies sharply, suppressing both seam lines and ghosting. |

### Elliptical vs. Circular Masking
For sensors with non-square pixel aspect ratios ($f_x \neq f_y$, such as the bundled 1920×1536 sample where $f_x/f_y = 1.25$), `mask_mode="elliptical"` normalizes $x$ and $y$ independently by $(W_{\text{cam}}/2)\cdot s$ and $(H_{\text{cam}}/2)\cdot s$, avoiding premature cropping of valid horizontal FOV pixels.

### Masked Multi-Band Laplacian Blending
For `blend_mode="multiband"`, `svm.photometric.blend_multiband`:
1. Fills out-of-footprint regions per camera via normalized Gaussian push to prevent dark borders bleeding inward across pyramid scales.
2. Builds a Gaussian pyramid for each camera's Voronoi partition mask and a Laplacian pyramid for each camera's filled warped image.
3. Combines and normalizes every band independently, reconstructs coarse-to-fine, and zeros pixels outside the union of valid masks.

---

## 2.3 Photometric Gain & White-Balance Compensation

Real surround cameras run independent auto-exposure (AE) and auto-white-balance (AWB) loops. Following Brown & Lowe (2007), `svm.photometric.solve_gain_compensation` estimates per-camera multiplicative gains $\{g_i\}$ minimizing pairwise overlap mismatch with an anchor regularizer toward $g_i = 1$:

$$
\min_{\mathbf{g}} \sum_{i < j} \frac{1}{|\Omega_{ij}|} \sum_{p \in \Omega_{ij}} \bigl(g_i I_i(p) - g_j I_j(p)\bigr)^2 + \lambda \sum_{i=1}^{N} (g_i - 1)^2
$$

Here $I_i(p) \in [0, 1]$ is either scalar mean luminance (`--gain-comp`) or each BGR channel independently (`--gain-comp-per-channel`). Dividing each pairwise term by $|\Omega_{ij}|$ balances corner pairs evenly. This forms a small $N \times N$ symmetric positive-definite linear system ($4 \times 4$ for 4 cameras) solved directly via `np.linalg.solve`, then mean-normalized and clamped to `[0.5, 2.0]`.

---

## 2.4 Real-Time Look-Up Table (LUT) Optimization

Because camera intrinsics and chassis mounts are fixed at calibration time, projecting $1000 \times 1000$ grid points across 4 cameras is performed **once offline**. Each camera's compressed archive (`lut_*.npz`) stores:

- `map_x`, `map_y`: `float32` source pixel coordinates
- `weight`: `float32` pre-normalized blend weights
- `valid_mask`: `uint8` boolean validity mask
- `image_size`: `int32[2]` source camera `(W, H)`

At runtime, `render_bev.py` skips all 3D geometry and executes four `cv2.remap` lookups plus a fused weighted accumulation (~60 FPS in Python/OpenCV on Apple M1 Pro).

---

## References
- Brown & Lowe (2007), *IJCV* — Regularized least-squares gain compensation
- Burt & Adelson (1983), *ACM TOG* — Multi-resolution Laplacian pyramid blending
- Liu, Lin & Chen (2008), *LNCS* — Automotive BEV monitoring
