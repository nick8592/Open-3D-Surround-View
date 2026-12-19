# Open-3D-Surround-View

An open-source, end-to-end Python and OpenGL 3.3 Core pipeline for **equidistant fisheye camera calibration**, **2D Bird's-Eye View (BEV) stitching**, **photometric gain & multi-band Laplacian blending**, **$C^1$ rounded-rectangle 3D bowl projection**, and **reproducible quantitative evaluation**—designed for research and learning.

- **Works with or without Blender:** includes a pure-Python analytical equidistant fisheye simulator (`svm/synthetic.py`) with exact ground-truth $(\mathbf{K}, \mathbf{D}, \mathbf{r}_k, \mathbf{t}_k)$ so students and researchers can run the entire calibration, ablation, and evaluation suite on any laptop or CI runner.
- **Shared mathematical core (`svm/`):** thin CLI scripts in `pipeline/` call pure, unit-tested functions so geometry, projection, metrics, and asset I/O never drift out of sync.
- **CPU ↔ GPU shader parity:** an orthographic, unlit, top-down OpenGL 3.3 Core render matches the CPU bowl texture to **65.02 dB PSNR / 0.99975 SSIM** (`MAE = 0.020/255`). This checks LUT sampling, gains and blending in the shader; the top-down view projects Z away, so it does not validate the 3D surface or the perspective view.
- **v0.3 corrections:** the bowl defaults, the parallax and blending experiments, and the refinement statistics were redesigned after review. See [`CHANGELOG.md`](CHANGELOG.md) and the note at the top of [`docs/06`](docs/06_experiments_and_ablations.md); v0.2 headline numbers for those experiments are withdrawn.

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

### 3. Reproducible Research Ablations & Benchmarks
```bash
# Run all 4 controlled ablations + generate figures in docs/images/experiments/
python3 experiments/run_ablation_suite.py

# Measure CPU/GPU throughput and CPU-vs-GPU orthographic parity
python3 benchmarks/run_benchmarks.py

# Run unit & integration test suite
pytest -v
```

---

## Visual Overview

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
| **CPU ↔ GPU shader parity** (`Apple M1 Pro`, `643,996 px`, top-down unlit) | `MAE = 0.020/255`, `PSNR = 65.02 dB`, `SSIM = 0.99975` |

![Blending Strategy Comparison](docs/images/experiments/blending_comparison.png)

### Measured Throughput (`benchmarks/results.json`)
Measured on **Apple M1 Pro** (`4 × 1920×1536` cameras, `1000×1000` LUT/BEV, `1280×720` OpenGL viewport, `glFinish()` synchronized):

| Path | FPS | What Is Timed |
|---|---:|---|
| CPU 2D BEV (`render_bev.py`) | **58.94 FPS** | 4× `cv2.remap` + float32 blend |
| CPU 3D Bowl Texture (`render_bowl.py`) | **47.38 FPS** | 4× `cv2.remap` + blend + polar clip |
| GPU OpenGL static draw-only (`--static-only`) | **2,589.45 FPS** | Shader draw only (textures already resident) |
| GPU OpenGL **upload + draw** (realistic) | **78.37 FPS** | 4× `glTexSubImage2D` + shader draw + `glFinish()` |

---

## Learning Path (Code ↔ Theory)

1. **Coordinate Systems & Fisheye Optics:** [`docs/01_camera_calibration.md`](docs/01_camera_calibration.md) → [`svm/calibration.py`](svm/calibration.py) & [`pipeline/calibration/`](pipeline/calibration/)
2. **Reverse Projection, LUTs & Photometry:** [`docs/02_bev_2d_mapping.md`](docs/02_bev_2d_mapping.md) → [`svm/projection.py`](svm/projection.py) & [`svm/photometric.py`](svm/photometric.py)
3. **$C^1$ Rounded-Rectangle 3D Bowl:** [`docs/03_bowl_3d_projection.md`](docs/03_bowl_3d_projection.md) → [`svm/geometry.py`](svm/geometry.py) & [`pipeline/bowl_3d/`](pipeline/bowl_3d/)
4. **Evaluation Metrics & Diagnostics:** [`docs/04_evaluation_metrics.md`](docs/04_evaluation_metrics.md) → [`svm/metrics.py`](svm/metrics.py) & [`pipeline/bev_2d/evaluate_bev.py`](pipeline/bev_2d/evaluate_bev.py)
5. **OpenGL 3.3 Core Shaders & Parity:** [`docs/05_gpu_rendering_pipeline.md`](docs/05_gpu_rendering_pipeline.md) → [`pipeline/gpu_render/`](pipeline/gpu_render/)
6. **Reproducible Experiments & Ablations:** [`docs/06_experiments_and_ablations.md`](docs/06_experiments_and_ablations.md) → [`experiments/run_ablation_suite.py`](experiments/run_ablation_suite.py)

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
  version = {0.2.0},
  url     = {https://github.com/nick8592/Open-3D-Surround-View},
  license = {MIT}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
