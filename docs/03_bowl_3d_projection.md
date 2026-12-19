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

Notice that $\Delta s \to \infty$ as $h_{\text{obj}} \to h_{\text{cam}}$! In a real surround-view camera mounted at $h_{\text{cam}} \approx 1.25\text{ m}$, even a $0.5\text{ m}$ obstacle at $s = 2.5\text{ m}$ stretches outward by **$1.64\text{ m}$** on a flat $Z = 0$ plane.

Raising the periphery onto a curved wall intersects that ray much closer to the object's true horizontal location—reducing radial displacement by **54.9%** at $h_{\text{obj}} = 0.5\text{ m}$ with our default parabolic profile (see [06_experiments_and_ablations.md](06_experiments_and_ablations.md)).

---

## 3.2 $C^1$ Rounded-Rectangle Bowl Surface

A common bug in open-source SVM demos is generating the 3D mesh with a *circular* flat floor while generating the texture LUTs with a *rounded-rectangle* flat floor (creating huge height mismatches near the front/rear walls). In this repository, **both** `build_bowl.py` and `stitching_bowl.py` call the exact same function `svm.geometry.bowl_z(x, y)`.

Using the Minkowski-sum distance to an inner rectangle of half-length $a$ (`BOWL_FLAT_RECT_X`) and half-width $b$ (`BOWL_FLAT_RECT_Y`):

$$
d_x = \max(|x| - a, 0), \qquad d_y = \max(|y| - b, 0), \qquad r(x, y) = \sqrt{d_x^2 + d_y^2}
$$

With flat radial margin $m$ (`BOWL_FLAT_MARGIN`) and parabolic steepness $c$ (`BOWL_STEEPNESS`):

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

## 3.4 Limitations & Future Work (UV Parameterization)

Because the current texture/LUT grid is parameterized over top-down $(X, Y)$ coordinates, very steep or nearly vertical walls compress many vertical meters into fewer texels. Extending the architecture to either:
1. **Polar arc-length UV parameterization** $(\theta, s(r))$, or
2. **Per-vertex projection attributes** interpolated in the GLSL fragment shader

would support taller multi-meter bowl walls with uniform wall texel density and is a natural next research exercise on top of `svm.geometry`.
