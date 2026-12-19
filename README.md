# Open-3D-Surround-View

An open-source, end-to-end Python and OpenGL 3.3 Core pipeline for **equidistant fisheye camera calibration**, **2D Bird's-Eye View (BEV) stitching**, **photometric gain & multi-band Laplacian blending**, **$C^1$ rounded-rectangle 3D bowl projection**, and **reproducible quantitative evaluation**—designed for research and learning.

- **Works with or without Blender:** includes a pure-Python analytical equidistant fisheye simulator (`svm/synthetic.py`) with exact ground-truth $(\mathbf{K}, \mathbf{D}, \mathbf{r}_k, \mathbf{t}_k)$ so students and researchers can run the entire calibration, ablation, and evaluation suite on any laptop or CI runner.
- **Shared mathematical core (`svm/`):** thin CLI scripts in `pipeline/` call pure, unit-tested functions so geometry, projection, metrics, and asset I/O never drift out of sync.
- **Verified CPU ↔ GPU parity:** orthographic unlit OpenGL 3.3 Core rendering matches the CPU reference texture to **56.86 dB PSNR / 0.99910 SSIM** (`MAE = 0.133/255`).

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
| **SQPNP vs. Fisheye TRF refinement** (`σ = 2.0 px`, 30×4 trials) | Translation error reduced `15.41 mm → 13.77 mm` (**−10.6%**) |
| **Gain & white-balance compensation** (`0.74×–1.32×` + BGR drift) | Overlap MAE reduced `31.23 → 7.60 / 255` (**−75.7%**), SSIM `0.815 → 0.901` |
| **3D Bowl vs. Flat 2D BEV parallax** (`h_obj=0.5 m`, `h_cam=1.25 m`) | Radial displacement reduced `1.64 m → 0.74 m` (**−54.9%**) |
| **CPU ↔ GPU parity** (`Apple M1 Pro`, `596,071 px`) | `MAE = 0.133/255`, `PSNR = 56.86 dB`, `SSIM = 0.99910` |

![Blending Strategy Comparison](docs/images/experiments/blending_comparison.png)

### Measured Throughput (`benchmarks/results.json`)
Measured on **Apple M1 Pro** (`4 × 1920×1536` cameras, `1000×1000` LUT/BEV, `1280×720` OpenGL viewport, `glFinish()` synchronized):

| Path | FPS | What Is Timed |
|---|---:|---|
| CPU 2D BEV (`render_bev.py`) | **60.39 FPS** | 4× `cv2.remap` + float32 blend |
| CPU 3D Bowl Texture (`render_bowl.py`) | **46.40 FPS** | 4× `cv2.remap` + blend + polar clip |
| GPU OpenGL static draw-only (`--static-only`) | **3,417.68 FPS** | Shader draw only (textures already resident) |
| GPU OpenGL **upload + draw** (realistic) | **75.72 FPS** | 4× `glTexSubImage2D` + shader draw + `glFinish()` |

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

BOWL_MAX_RADIUS = 4.8         # Polar mesh cutoff (meters)
BOWL_CLIP_RADIUS = 4.9        # Alpha clip radius for 2D bowl texture preview
BOWL_FLAT_RECT_X = 2.5        # Half-length of inner flat rectangle (meters)
BOWL_FLAT_RECT_Y = 2.5        # Half-width of inner flat rectangle (meters)
BOWL_FLAT_MARGIN = 1.5        # Additional flat radial margin before parabolic rise
BOWL_STEEPNESS = 0.5          # Parabolic coefficient (m^-1)

MASK_RADIUS_SCALE = 1.05
MASK_MODE = "elliptical"      # "elliptical" | "circular"
BLEND_MODE = "radial"         # "radial" | "seam_feather" | "hard_seam" | "multiband"
SEAM_FEATHER_DEG = 15.0
```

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
