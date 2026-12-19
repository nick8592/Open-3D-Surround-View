# 3. 3D Bowl Projection Architecture & Surface Geometry

Transitioning from a flat 2D BEV ($Z = 0$) to a curved **3D Bowl** addresses the primary geometric limitation of planar surround-view systems: severe radial stretching of elevated objects (curbs, poles, adjacent vehicles). This document specifies the exact analytical surface shared between [`svm/geometry.py`](../svm/geometry.py), [`pipeline/bowl_3d/build_bowl.py`](../pipeline/bowl_3d/build_bowl.py), and [`pipeline/bowl_3d/stitching_bowl.py`](../pipeline/bowl_3d/stitching_bowl.py).

---

## 3.1 Why Flat 2D BEV Stretches Elevated Objects

Consider a camera at height $h_{\text{cam}}$ viewing a vertical object of height $h_{\text{obj}}$ at horizontal distance $s$ from the camera. The ray from $(0, h_{\text{cam}})$ through the object top $(s, h_{\text{obj}})$ intersects the assumed ground plane $Z = 0$ at:

$$
s_{\text{proj}} = s \cdot \frac{h_{\text{cam}}}{h_{\text{cam}} - h_{\text{obj}}}
\quad\Longrightarrow\quad
\Delta s = s_{\text{proj}} - s = s \cdot \frac{h_{\text{obj}}}{h_{\text{cam}} - h_{\text{obj}}}
$$

Notice that $\Delta s \to \infty$ as $h_{\text{obj}} \to h_{\text{cam}}$. For a camera at $h_{\text{cam}} = 1.25\text{ m}$, a $0.5\text{ m}$ obstacle at $s = 2.5\text{ m}$ stretches outward by $1.67\text{ m}$ on the flat plane.

A bowl only helps where the ray actually reaches the wall. Inside the flat floor the bowl **is** the plane, so the displacement is unchanged. Beyond it, the ray meets the rising wall much closer to the object (e.g. 6.52 m → 0.47 m for a 0.5 m pole 6 m ahead of the car), at the cost of pulling true ground points on the wall toward the car. Experiment 4 in [06_experiments_and_ablations.md](06_experiments_and_ablations.md) ray-traces both effects against the configured surface.

---

## 3.2 $C^1$ Rounded-Rectangle Bowl Surface

A common bug in open-source SVM demos is generating the 3D mesh with a *circular* flat floor while generating the texture LUTs with a *rounded-rectangle* flat floor (creating huge height mismatches near the front/rear walls). In this repository, **both** `build_bowl.py` and `stitching_bowl.py` call the exact same function `svm.geometry.bowl_z(x, y)`.

Using the Minkowski-sum distance to an inner rectangle of half-length $a$ (`BOWL_FLAT_RECT_X`) and half-width $b$ (`BOWL_FLAT_RECT_Y`):

$$
d_x = \max(|x| - a, 0), \qquad d_y = \max(|y| - b, 0), \qquad r(x, y) = \sqrt{d_x^2 + d_y^2}
$$

With flat radial margin $m$ (`BOWL_FLAT_MARGIN`) and parabolic steepness $c$ (`BOWL_STEEPNESS`):

Default parameters (`config.py`, v0.3): $a = 3.0$, $b = 1.5$, $m = 1.5$, $c = 0.12\text{ m}^{-1}$, rim radius $9.5\text{ m}$. The flat floor then extends to $|x| = 4.5\text{ m}$ and $|y| = 3.0\text{ m}$, which holds the vehicle and all four calibration pads, and the rim rises to 3.0 m (front/back), 2.6–2.9 m (diagonals) and 5.1 m (sides). The bowl texture uses its own $\pm 10\text{ m}$ grid at 50 px/m (`BOWL_X_RANGE`, `BOWL_PIXELS_PER_METER`), separate from the $\pm 5\text{ m}$ 2D BEV grid.

> v0.2 used $a = b = 2.5$, $m = 1.5$, $c = 0.5$ on the $\pm 5\text{ m}$ BEV grid with a $4.8\text{ m}$ rim. The flat floor then reached past the rim on the diagonals: the "bowl" was 0.32 m high on the axes and flat at 45°. `tests/test_v03_validity.py` guards against this.

$$
Z(x, y) = \begin{cases}
0, & r(x, y) \le m \\
c\,(r(x, y) - m)^2, & r(x, y) > m
\end{cases}
$$

### Continuity Property ($C^1$)
At the transition curve $r = m$, both $Z = 0$ and the radial derivative $\frac{\partial Z}{\partial r} = 2c(r - m) = 0$ vanish continuously. Thus there is **no normal crease** or shading seam where the flat ground plane transitions into the curved wall.

### Analytical Gradient & Unit Surface Normals
Rather than approximating normals via finite differences or noisy face averaging, `svm.geometry.bowl_gradient` and `bowl_normals` evaluate exact partial derivatives:

$$
\frac{\partial Z}{\partial r} = \begin{cases}
2c(r - m), & r > m \\
0, & r \le m
\end{cases}
$$

$$
\frac{\partial Z}{\partial x} = \frac{\partial Z}{\partial r}\frac{d_x}{r}\operatorname{sgn}(x), \qquad
\frac{\partial Z}{\partial y} = \frac{\partial Z}{\partial r}\frac{d_y}{r}\operatorname{sgn}(y)
$$

$$
\mathbf{n}(x, y) = \frac{(-\partial Z/\partial x,\ -\partial Z/\partial y,\ 1)^T}{\sqrt{(\partial Z/\partial x)^2 + (\partial Z/\partial y)^2 + 1}}
$$

Verified against central finite differences to $< 10^{-5}$ in [`tests/test_geometry.py`](../tests/test_geometry.py).

---

## 3.3 Polar Tessellation & Outward Winding

- **Avoiding Corner Spikes ("Crown Artifact"):** Sampling a square Cartesian grid causes the diagonal corners ($\sqrt{2}$ further out) to shoot sharply upward under quadratic growth. `build_bowl_mesh` generates concentric polar rings up to `BOWL_MAX_RADIUS`, producing a smooth circular rim.
- **Consistent CCW Winding:** Every triangle (both the center fan and concentric quad splits) satisfies $(\mathbf{v}_1 - \mathbf{v}_0) \times (\mathbf{v}_2 - \mathbf{v}_0) \cdot \mathbf{n}_{\text{avg}} > 0$, enforced by unit tests so back-face culling and OpenGL normal lighting behave predictably.

---

## 3.4 UV Parameterization: `planar_xy` vs. `arc_length`

By default (`BOWL_UV_MODE = "planar_xy"`), the bowl texture/LUT grid is parameterized over top-down $(X, Y)$ coordinates. On shallow walls this works well, but on steep walls the surface resolution drops as $1/\sqrt{1 + (\partial Z / \partial r)^2}$.

Passing `--uv-mode arc_length` to `build_bowl.py` and `stitching_bowl.py` switches to **radial 3D surface arc-length parameterization** (`svm.geometry.bowl_surface_arc_length` & `arc_length_tex_grid_to_world_3d`):

$$
s(x, y) = \int_0^1 \sqrt{r^2 + \bigl(x\,\partial_x Z(tx, ty) + y\,\partial_y Z(tx, ty)\bigr)^2}\, dt,
\qquad
r_{\text{tex}}(x, y) = \frac{s(x, y)}{S_{\max}} R_{\max}
$$

Because $r_{\text{tex}}$ scales proportionally with true 3D surface arc length along every ray $\theta$ (with no $\theta = \pm\pi$ branch cut), steep walls retain uniform texel density (measured **2.11× higher** rim resolution at $c = 0.35\text{ m}^{-1}$ in Experiment 7). Extending this further to per-vertex GPU projection attributes interpolated directly in the fragment shader remains an open exercise on top of `svm.geometry`.
