# Open-3D-Surround-View

An open-source, end-to-end Python and OpenGL 3.3 Core pipeline for **equidistant fisheye camera calibration**, **2D Bird's-Eye View (BEV) stitching**, **photometric gain & multi-band Laplacian blending**, **$C^1$ rounded-rectangle 3D bowl projection**, and **reproducible quantitative evaluation**—designed for research and learning.

- **Works with or without Blender:** includes a pure-Python analytical equidistant fisheye simulator (`svm/synthetic.py`) with exact ground-truth $(\mathbf{K}, \mathbf{D}, \mathbf{r}_k, \mathbf{t}_k)$, radial vignetting, specular ground sheen, and dynamic multi-frame parking sequences.
- **Production-vehicle architecture:** real-time `OnlineGainCompensator` (`uGain[4]` live updates at **59.22 FPS** with PBO streaming), Ackermann steering predictive guidelines + 3D sedan proxy (`svm/adas.py`), `split` infotainment viewports, `float16` LUT export (50% VRAM savings), arc-length bowl UVs, checkerboard-free photometric drift self-calibration, and End-of-Line (`--eol-check`) tolerance gates.
- **Shared mathematical core (`svm/`):** thin CLI scripts in `pipeline/` call pure, unit-tested functions so geometry, projection, metrics, and asset I/O never drift out of sync.
- **CPU ↔ GPU shader parity:** an orthographic, unlit, top-down OpenGL 3.3 Core render matches the CPU bowl texture to **65.02 dB PSNR / 0.99975 SSIM** (`MAE = 0.020/255`, `float32`) and **46.25 dB PSNR / 0.99900 SSIM** (`float16`). This checks LUT sampling, gains and blending in the shader; the top-down view projects Z away, so it does not validate the 3D surface or the perspective view.

---

## Quick Start

### 1. Isolated Sample Demo (5 seconds, no Blender needed)
```bash
git clone https://github.com/nick8592/Open-3D-Surround-View.git
cd Open-3D-Surround-View
pip install -r requirements.txt

python3 demo/demo.py
```
Runs 2D BEV, 3D bowl mesh/texture, and GPU asset export inside `demo/workspace/` (never overwrites user files in `data/calibration/`), producing:
- `demo/demo_bev.png` (2D flat-ground Bird's-Eye View)
- `demo/demo_bowl.png` (2D top-down 3D bowl texture map, clipped to `BOWL_CLIP_RADIUS`)

### 2. Full End-to-End Pipeline — No Blender Required
Generate a synthetic 4-camera parking-lot dataset with exact ground truth (`ground_truth.json`), calibrate intrinsics + extrinsics from scratch, stitch, evaluate, and render on GPU:

```bash
# Generate synthetic checkerboard + parking-lot dataset
python3 pipeline/synthetic_capture/generate_synthetic_dataset.py \
  --data-dir data_synth --exposure-mismatch

# Run calibration -> BEV -> 3D bowl -> evaluation -> GPU export/render
./run_pipeline.sh --data-dir data_synth --skip-capture \
  --refine-extrinsic --gain-comp-per-channel --blend-mode multiband \
  --with-eval --with-gpu-render
```

### 3. Production Split-Screen Parking Demo & Research Ablations
```bash
# Render 24-frame dynamic split-screen parking demo (PBO + float16 + online gain + ADAS)
python3 pipeline/gpu_render/render_parking_demo.py

# Run all 7 controlled ablations + generate figures in docs/images/experiments/
python3 experiments/run_ablation_suite.py

# Measure CPU/GPU throughput (including PBO, online gain, float16) and shader parity
python3 benchmarks/run_benchmarks.py

# Run unit & integration test suite (89 tests; C++ parity tests need cmake)
pytest -v
```

### 4. Production Runtime: Fixed-Point Package, Health Monitoring & C++ (v0.5)
```bash
# Build a calibration-bound fixed-point runtime package (lut.svmlut + manifest.json)
python3 pipeline/runtime/build_runtime_package.py --data-dir demo/workspace --surface bowl

# Build the dependency-free C++17 runtime (bit-exact with the NumPy reference)
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j

# Experiment 8: fault injection (black/frozen/missing/saturated/desync), latency & false positives
python3 experiments/run_fault_injection.py
```
See [`docs/07_production_runtime.md`](docs/07_production_runtime.md) for the
specification, the degraded-mode state machine, and an explicit table of what
a real production program would still need.

---

## Visual Overview

### Production Split-Screen Parking Maneuver (360° Top-Down + 3D Chase + Online Gain + Ackermann ADAS)
![Production Split-Screen Parking Maneuver](docs/images/parking_maneuver_split.gif)

### End-to-End Pipeline (`Fisheye Inputs → 2D BEV → 3D Bowl Texture`)
![Comparison Output](docs/images/comparison.png)

### Controlled Ablation Highlights
See [`docs/06_experiments_and_ablations.md`](docs/06_experiments_and_ablations.md) for full derivations and tables.

| Experiment | Key Result |
|---|---|
| **Two-stage synthetic calibration** (`960×720`, 15 views) | Intrinsic RMS `0.190 px`, plumb-line `0.057 px`; Extrinsic `1.01–3.84 mm` / `0.089–0.138°` |
| **SQPNP vs. Fisheye TRF refinement** (30×4 paired trials per σ) | Small but significant at σ = 2.0 px (`15.41 → 13.77 mm`, Wilcoxon p = 2e−5); **not significant at σ = 1.0 px** (p = 0.057) |
| **Gain & white-balance compensation** (`0.74×–1.32×` + BGR drift) | Overlap MAE reduced `31.23 → 7.68 / 255` (**−75.4%**), SSIM `0.815 → 0.901` |
| **Blending trade-off** (fixed region, 5 methods) | No method wins both axes: `radial` has the least visible seam but ghosts on 90% of disagreeing pixels; `hard_seam` never ghosts but shows the full exposure step |
| **Configured bowl vs. flat BEV** (ray-traced) | Pole top (h = 0.5 m, d = 6 m, front): `6.52 m → 0.47 m` displacement; no change inside the flat floor; ground points on the wall pulled inward by up to `2.9 m` at 8 m |
| **Online sparse gain tracking** (24-frame shadow sweep) | Rear overlap MAE at final frame (`0.63×` shadow): static Frame-0 gain `26.56` → **online gain `21.56 / 255`** (sequence mean `15.65 → 12.53`) |
| **Photometric field drift self-calib** (1°–1.5° bumped mounts) | Rotation error `1.696° → 0.489°`, overlap MAE `22.44 → 8.84 / 255`, SSIM `0.510 → 0.774` |
| **Arc-length bowl UVs** (`steepness=0.35`, `r=9.0 m`) | Rim wall texel density `6.85 → 14.45 px/m` (**2.11×** higher surface resolution) |
| **Fixed-point runtime LUT** (1000×1000 bowl, Exp. 8) | vs. float32: `68.7 dB`, max `1 LSB`; memory `13.0 → 7.0 MB/camera`; C++ runtime **bit-exact**, `16.0 ms` (1 thread) / `3.6 ms` (8 threads) |
| **Fault injection** (Exp. 8, 340 frames, 6 injected faults) | Every fault detected within the 3-frame debounce (FROZEN: 5 frames) and recovered after 15; **0 false faults** in 4,800 clean camera-frames (noise, dark garage, exposure drift) |
| **CPU ↔ GPU shader parity** (`Apple M1 Pro`, `643,996 px`, top-down unlit) | `float32`: `PSNR = 65.02 dB`, `SSIM = 0.99975`; `float16`: `PSNR = 46.25 dB`, `SSIM = 0.99900` |

![Blending Strategy Comparison](docs/images/experiments/blending_comparison.png)

### Measured Throughput (`benchmarks/results.json`)
Measured on **Apple M1 Pro** (`4 × 1920×1536` cameras, `1000×1000` LUT/BEV, `1280×720` OpenGL viewport, `glFinish()` synchronized):

| Path | FPS | What Is Timed |
|---|---:|---|
| CPU 2D BEV (`render_bev.py`) | **60.41 FPS** | 4× `cv2.remap` + float32 blend |
| CPU 3D Bowl Texture (`render_bowl.py`) | **46.39 FPS** | 4× `cv2.remap` + blend + polar clip |
| CPU 3D Bowl + Online Gain | **16.34 FPS** | Sparse gain solve + per-frame gain multiply + remap |
| CPU 3D Bowl Real-Time Multi-Band | **2.02 FPS** | 4× remap + 4-level Laplacian pyramid blend |
| GPU OpenGL static draw-only (`--static-only`) | **2,379.83 FPS** | Shader draw only (textures already resident) |
| GPU OpenGL **upload + draw** (realistic) | **70.60 FPS** | 4× `glTexSubImage2D` + shader draw + `glFinish()` |
| GPU OpenGL PBO upload + draw (`--use-pbo`) | **65.04 FPS** | Double-buffered PBO upload + draw + `glFinish()` |
| GPU OpenGL PBO + **online gain** (`--online-gain`) | **59.22 FPS** | PBO upload + `OnlineGainCompensator` → `uGain[4]` + draw |

---

## Learning Path (Code ↔ Theory)

1. **Coordinate Systems & Fisheye Optics:** [`docs/01_camera_calibration.md`](docs/01_camera_calibration.md) → [`svm/calibration.py`](svm/calibration.py) & [`pipeline/calibration/`](pipeline/calibration/)
2. **Reverse Projection, LUTs & Photometry:** [`docs/02_bev_2d_mapping.md`](docs/02_bev_2d_mapping.md) → [`svm/projection.py`](svm/projection.py) & [`svm/photometric.py`](svm/photometric.py)
3. **$C^1$ Rounded-Rectangle 3D Bowl:** [`docs/03_bowl_3d_projection.md`](docs/03_bowl_3d_projection.md) → [`svm/geometry.py`](svm/geometry.py) & [`pipeline/bowl_3d/`](pipeline/bowl_3d/)
4. **Evaluation Metrics & Diagnostics:** [`docs/04_evaluation_metrics.md`](docs/04_evaluation_metrics.md) → [`svm/metrics.py`](svm/metrics.py) & [`pipeline/bev_2d/evaluate_bev.py`](pipeline/bev_2d/evaluate_bev.py)
5. **OpenGL 3.3 Core Shaders & Parity:** [`docs/05_gpu_rendering_pipeline.md`](docs/05_gpu_rendering_pipeline.md) → [`pipeline/gpu_render/`](pipeline/gpu_render/)
6. **Reproducible Experiments & Ablations:** [`docs/06_experiments_and_ablations.md`](docs/06_experiments_and_ablations.md) → [`experiments/run_ablation_suite.py`](experiments/run_ablation_suite.py)
7. **Production Runtime, Health & Degradation:** [`docs/07_production_runtime.md`](docs/07_production_runtime.md) → [`svm/runtime.py`](svm/runtime.py), [`svm/health.py`](svm/health.py) & [`cpp/`](cpp/)

Full file layout: [`docs/DIRECTORY_STRUCTURE.md`](docs/DIRECTORY_STRUCTURE.md).

---

## Installation Options

### Option A: Local Python
```bash
pip install -e ".[gpu,viz,dev]"
```
*(Or minimal core only: `pip install -r requirements.txt`.)*

### Option B: Docker & DevContainer (Includes Blender 3.6 LTS)
If you want to capture custom scenes from `scenes/*.blend`, use Blender **3.6.x LTS** (matching the container).
```bash
docker build -t open3dsv .
docker run -it -v $(pwd):/app open3dsv
```
*(On macOS Apple Silicon or AMD/Intel GPUs, remove the Nvidia `runArgs`/`deploy` blocks in `.devcontainer/devcontainer.json` and `docker-compose.yml` to run with software `llvmpipe` OpenGL.)*

---

## Full Pipeline CLI (`run_pipeline.sh`)

```bash
# Blender-backed full run
./run_pipeline.sh \
  --scene-intrinsic scenes/calib_intrinsic.blend \
  --scene-extrinsic scenes/svm_v1.blend \
  --refine-extrinsic --gain-comp-per-channel --blend-mode seam_feather \
  --with-eval --with-gpu-render

# See all stage- and step-level skip flags
./run_pipeline.sh --help
```

### Centralized Configuration (`config.py`)
All scripts read vehicle dimensions, BEV bounds, bowl geometry, and blending defaults from `config.py`:
```python
X_RANGE = (-5.0, 5.0)         # Meters (+X forward, -X rear)
Y_RANGE = (-5.0, 5.0)         # Meters (+Y left, -Y right)
PIXELS_PER_METER = 100        # BEV_WIDTH / BEV_HEIGHT derived automatically

CAR_LENGTH = 4.8              # Meters along X
CAR_WIDTH = 1.9               # Meters along Y
DRAW_CAR_MASK = False

BOWL_X_RANGE = (-10.0, 10.0)  # Bowl texture/LUT grid (separate from the BEV grid)
BOWL_Y_RANGE = (-10.0, 10.0)
BOWL_PIXELS_PER_METER = 50    # -> 1000x1000 bowl LUT
BOWL_MAX_RADIUS = 9.5         # Polar mesh cutoff (meters)
BOWL_CLIP_RADIUS = 9.6        # Alpha clip radius for 2D bowl texture preview
BOWL_FLAT_RECT_X = 3.0        # Half-length of inner flat rectangle (meters)
BOWL_FLAT_RECT_Y = 1.5        # Half-width of inner flat rectangle (meters)
BOWL_FLAT_MARGIN = 1.5        # Flat margin: keeps car + all calibration pads on Z = 0
BOWL_STEEPNESS = 0.12         # Parabolic coefficient (m^-1): 3-5 m wall at the rim

MASK_RADIUS_SCALE = 1.05
MASK_MODE = "elliptical"      # "elliptical" | "circular"
BLEND_MODE = "radial"         # "radial" | "seam_feather" | "hard_seam" | "multiband"
SEAM_FEATHER_DEG = 15.0
SEAM_ANGLE_DEG = atan2(CAR_WIDTH/2, CAR_LENGTH/2)  # 21.6 deg: seams toward car corners
```

`--gain-comp` / `--gain-comp-per-channel` gains are stored in the LUTs and applied by the real-time CPU and GPU renderers. `--blend-mode multiband` is **offline only**: it affects `bev.png` / `bowl_texture.png`, while the real-time LUTs fall back to `radial` weights.

---

## Citation

If you use this codebase in academic research or teaching, please cite [`CITATION.cff`](CITATION.cff) (references in [`docs/references.bib`](docs/references.bib)):

```bibtex
@software{pai2026open3dsv,
  author  = {Pai, Nick},
  title   = {Open-3D-Surround-View},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/nick8592/Open-3D-Surround-View},
  license = {MIT}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
