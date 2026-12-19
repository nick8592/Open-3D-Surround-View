# 5. Real-Time GPU Rendering Pipeline (OpenGL 3.3 Core)

Moving per-pixel remapping and multi-camera blending from CPU (`cv2.remap`) into GLSL fragment shaders decouples geometric rendering from CPU memory bandwidth. This document explains the data layout, coordinate conventions, shader correctness fixes, and reproducible benchmark methodology implemented in [`pipeline/gpu_render/`](../pipeline/gpu_render/).

---

## 5.1 Two-Phase Architecture

### Phase 1: Offline Asset Export (`export_gpu_assets.py`)
Converts the 3D bowl NPZ LUTs into GPU-ready float32 binary buffers plus structured metadata:

- `lut_{Front,Back,Left,Right}.bin`: `RG32F` normalized camera UV coordinates `(u, v)`
- `blend_mask.bin`: `RGBA32F` packed blend weights (`R=Front, G=Back, B=Left, A=Right`)
- `meta.json` (+ legacy `meta.txt`): records `lut_width`, `lut_height`, `camera_sizes`, `images_dir`, `texel_center_offset`, and `invalid_uv_sentinel`

**Key correctness guarantees:**
1. **Dynamic camera resolution:** Reads `(img_w, img_h)` from LUT metadata or source images (no hardcoded `1920×1536`).
2. **Texel-center UV normalization:** Matches OpenGL `GL_LINEAR` texel centers:
   $$u = \frac{\text{map\_x} + 0.5}{W_{\text{cam}}}, \qquad v = \frac{\text{map\_y} + 0.5}{H_{\text{cam}}}$$
3. **Explicit invalid sentinel:** Out-of-bounds, behind-camera ($Z_c \le 0$), and zero-weight texels are written as `(-1.0, -1.0)` so shaders never sample arbitrary coordinates.

### Phase 2: Real-Time Rendering (`render_bowl_opengl.py`)
Uses an explicit headless offscreen **Framebuffer Object (FBO)** for deterministic output resolution across macOS Retina, Linux Xvfb, and Windows.

- **Texture filtering distinction (critical!):**
  - Raw fisheye camera textures (`texture*`): `GL_LINEAR` (smooth sub-pixel color interpolation)
  - Coordinate LUTs (`lut*`) & `blendMask`: **`GL_NEAREST`** (prevents `(-1, -1)` sentinel coordinates or zero weights from bleeding across seam boundaries)
- **Origin conventions:**
  - Raw camera images are uploaded **without** vertical flipping, so image row $0$ lies at OpenGL $v = 0$, matching `uv_v = (map_y + 0.5) / H`.
  - LUTs and `blendMask` are flipped vertically via `np.flipud` on upload so OpenGL bottom-left `TexCoord.y = 0` maps to `-X` (rear) and `1` maps to `+X` (front), matching `world_xy_to_gl_uv`.

---

## 5.2 Shader Correctness (`svm_bowl.vert` / `svm_bowl.frag`)

1. **Non-premultiplied alpha output:** Dividing weighted color sum by `totalW` outputs non-premultiplied RGB compatible with `glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)`, eliminating double-premultiplied dark rim halos.
2. **Consistent lighting frame:** Overhead light direction `vec3(0, 0, 1)` is transformed into the same model space as vertex normals (`mat3(model)` vs. `transpose(inverse(mat3(model)))`), with energy-conserving weights `ambient(0.75) + diffuse(0.25) = 1.0`.
3. **Unlit parity mode (`--unlit`):** Sets `uEnableLighting = 0` for photometric verification against CPU output (**65.02 dB PSNR / 0.99975 SSIM**, top-down orthographic). Because that view projects Z away, the check covers the shader's LUT sampling, gains and blending, not the 3D geometry or perspective view.
4. **Per-camera gains (`uGain[4]`):** `export_gpu_assets.py` writes the stitching-time gains to `meta.json` (`camera_gains_rgb`, converted from BGR); the fragment shader multiplies each sampled camera colour by its gain, matching the CPU real-time path.
5. **Bowl extents from metadata:** the top-down orthographic projection uses `bowl_x_range` / `bowl_y_range` from `meta.json`, and the perspective camera distance scales with `bowl_max_radius`.

---

## 5.3 Apples-to-Apples Throughput Benchmarks

A common pitfall in GPU surround-view benchmarks is measuring a tight loop that redraws **static** textures without uploading new camera frames each tick. `benchmarks/run_benchmarks.py` explicitly separates both regimes with a warm-up frame and `glFinish()` synchronization.

Measured on **Apple M1 Pro** (macOS `Darwin 27.3.0`, OpenGL `4.1 Metal - 91.7`, Python `3.12.16`, OpenCV `4.11.0`, NumPy `1.26.4`), source cameras `4 × 1920×1536`, LUT/BEV `1000×1000`, GPU preview `1280×720`:

| Execution Path | Frames | Measured FPS | What Is Timed |
|---|---:|---:|---|
| CPU 2D BEV (`render_bev.py`) | 30 | **58.94 FPS** | 4× `cv2.remap` + float32 blend |
| CPU 3D Bowl Texture (`render_bowl.py`) | 30 | **47.38 FPS** | 4× `cv2.remap` + blend + polar clip |
| GPU OpenGL static draw-only (`--static-only`) | 60 | **2,589.45 FPS** | Shader draw only (textures resident in VRAM) |
| GPU OpenGL **upload + draw** (realistic) | 60 | **78.37 FPS** | 4× `glTexSubImage2D` + shader draw + `glFinish()` |

Notice the ~33× gap between static draw-only and realistic per-frame camera upload. (The draw-only figure times only ~20 ms of work and varies by roughly ±30% between runs; treat it as an order of magnitude.) In embedded automotive ECUs, **zero-copy DMA/EGLImage/Vulkan external memory imports** eliminate the CPU→GPU upload bottleneck and approach the draw-only bound.

Reproduce locally:
```bash
python3 benchmarks/run_benchmarks.py
```
Full JSON metadata is written to [`benchmarks/results.json`](../benchmarks/results.json).
