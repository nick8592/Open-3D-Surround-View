# 5. Real-Time GPU Rendering Pipeline (OpenGL 3.3 Core)

Moving per-pixel remapping and multi-camera blending from CPU (`cv2.remap`) into GLSL fragment shaders decouples geometric rendering from CPU memory bandwidth. This document explains the data layout, coordinate conventions, shader correctness fixes, and reproducible benchmark methodology implemented in [`pipeline/gpu_render/`](../pipeline/gpu_render/).

---

## 5.1 Two-Phase Architecture

### Phase 1: Offline Asset Export (`export_gpu_assets.py`)
Converts the 3D bowl NPZ LUTs into GPU-ready floating-point binary buffers plus structured metadata:

- `lut_{Front,Back,Left,Right}.bin`: `RG32F` (`--lut-precision float32`) or `RG16F` (`--lut-precision float16`, halving LUT size from 8 MB to 4 MB per camera) normalized camera UV coordinates `(u, v)`
- `blend_mask.bin`: `RGBA32F` / `RGBA16F` packed blend weights (`R=Front, G=Back, B=Left, A=Right`)
- `meta.json` (+ legacy `meta.txt`): records `lut_width`, `lut_height`, `lut_dtype`, `uv_mode`, `camera_sizes`, `images_dir`, `camera_gains_rgb`, `bowl_x_range`, `bowl_y_range`, `bowl_max_radius`, `texel_center_offset`, and `invalid_uv_sentinel`

**Key correctness guarantees:**
1. **Dynamic camera resolution:** Reads `(img_w, img_h)` from LUT metadata or source images (no hardcoded `1920×1536`).
2. **Texel-center UV normalization:** Matches OpenGL `GL_LINEAR` texel centers:
   $$u = \frac{\text{map\_x} + 0.5}{W_{\text{cam}}}, \qquad v = \frac{\text{map\_y} + 0.5}{H_{\text{cam}}}$$
3. **Explicit invalid sentinel:** Out-of-bounds, behind-camera ($Z_c \le 0$), and zero-weight texels are written as `(-1.0, -1.0)` so shaders never sample arbitrary coordinates.

### Phase 2: Real-Time Infotainment Execution (`render_bowl_opengl.py`)
Uses `GPUBowlSession` with an explicit headless offscreen **Framebuffer Object (FBO)** for deterministic output resolution across macOS Retina, Linux Xvfb, and Windows.

- **Texture filtering distinction (critical!):**
  - Raw fisheye camera textures (`texture*`): `GL_LINEAR` (smooth sub-pixel color interpolation)
  - Coordinate LUTs (`lut*`) & `blendMask`: **`GL_NEAREST`** (prevents `(-1, -1)` sentinel coordinates or zero weights from bleeding across seam boundaries)
- **Production features:**
  - **Double-buffered PBO streaming (`--use-pbo`):** Ping-pong `GL_PIXEL_UNPACK_BUFFER` DMA uploads (primed at init for clean frame-0 rendering on Metal-OpenGL).
  - **Live per-frame gain tracking (`--online-gain`):** Runs `OnlineGainCompensator` on sparse overlap samples and updates `uGain[4]` uniforms every frame without rebuilding LUTs.
  - **Infotainment viewports (`--view-mode orbit|chase|topdown|split`):** `split` renders orthographic top-down 360° on the left and 3D rear-chase perspective on the right.
  - **3D chassis & ADAS guidelines (`--show-car`, `--steer-deg`):** Renders the low-poly sedan proxy and Ackermann steering ribbon trajectories (`svm/adas.py`) via `shaders/overlay.{vert,frag}`.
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
| CPU 2D BEV (`render_bev.py`) | 30 | **60.41 FPS** | 4× `cv2.remap` + float32 blend |
| CPU 3D Bowl Texture (`render_bowl.py`) | 30 | **46.39 FPS** | 4× `cv2.remap` + blend + polar clip |
| CPU 3D Bowl + Online Gain | 30 | **16.34 FPS** | Sparse gain solve + per-frame gain multiply + remap |
| CPU 3D Bowl Real-Time Multi-Band | 10 | **2.02 FPS** | 4× remap + 4-level Laplacian pyramid blend |
| GPU OpenGL static draw-only (`--static-only`) | 60 | **2,379.83 FPS** | Shader draw only (textures resident in VRAM) |
| GPU OpenGL **upload + draw** (realistic) | 60 | **70.60 FPS** | 4× `glTexSubImage2D` + shader draw + `glFinish()` |
| GPU OpenGL PBO upload + draw (`--use-pbo`) | 60 | **65.04 FPS** | Double-buffered PBO upload + draw + `glFinish()` |
| GPU OpenGL PBO + **online gain** (`--online-gain`) | 60 | **59.22 FPS** | PBO upload + `OnlineGainCompensator` → `uGain[4]` + draw |

CPU ↔ GPU orthographic `--unlit` parity (`643,996` observed pixels):
- **`float32` LUTs:** `MAE = 0.020/255`, `PSNR = 65.02 dB`, `SSIM = 0.99975`
- **`float16` LUTs (50% smaller VRAM):** `MAE = 0.125/255`, `PSNR = 46.25 dB`, `SSIM = 0.99900`

Notice the ~33× gap between static draw-only and realistic per-frame camera upload. (The draw-only figure times only ~20 ms of work and varies by roughly ±30% between runs; treat it as an order of magnitude.) In embedded automotive ECUs, **zero-copy DMA/EGLImage/Vulkan external memory imports** eliminate the CPU→GPU upload bottleneck and approach the draw-only bound.

Reproduce locally:
```bash
python3 benchmarks/run_benchmarks.py
```
Full JSON metadata is written to [`benchmarks/results.json`](../benchmarks/results.json).
