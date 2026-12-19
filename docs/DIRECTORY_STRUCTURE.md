# Repository Directory Structure

```text
Open-3D-Surround-View/
├── svm/                                  # Shared pure-function core library
│   ├── __init__.py
│   ├── adas.py                           # Ackermann steering kinematics, 2D/GL ribbons & 3D car proxy
│   ├── artifacts.py                      # .svmlut binary format, CRC32, calibration-bound runtime packages
│   ├── calibration.py                    # Chessboard, equidistant, TRF/photometric self-calib & EOL gates
│   ├── geometry.py                       # Vehicle-center frame, BEV/arc-length bowl, normals, pads, raycast
│   ├── health.py                         # Camera health monitor: MISSING/SIZE/BLACK/SATURATED/FROZEN/DESYNC
│   ├── io.py                             # ProjectPaths, NPZ/XML/YAML/JSON/LUT/OBJ I/O (pickle-free archives)
│   ├── lut_fixed.py                      # Fixed-point LUT spec + bit-exact NumPy reference composition
│   ├── metrics.py                        # SE(3) pose errors, SSIM/PSNR/MAE, fixed-region blend metrics, parity
│   ├── photometric.py                    # Brown-Lowe, OnlineGainCompensator, vignetting, multiband blend
│   ├── projection.py                     # World->fisheye projection, LUTs, CPU lut/multiband composition
│   ├── runtime.py                        # SurroundViewRuntime: NORMAL/DEGRADED/UNAVAILABLE, timing, HMI
│   └── synthetic.py                      # Pure-Python fisheye simulator (scene, parking sequence, vignette)
├── pipeline/                             # Thin CLI scripts organized by stage
│   ├── synthetic_capture/
│   │   ├── capture_intrinsic.py          # Blender intrinsic checkerboard sweep
│   │   ├── capture_extrinsic.py          # Blender extrinsic + consistent images_eval/ capture
│   │   └── generate_synthetic_dataset.py # Blender-free end-to-end synthetic dataset generator
│   ├── calibration/
│   │   ├── calibrate_intrinsic.py        # Two-stage coarse-to-fine equidistant fisheye calibration
│   │   ├── evaluate_intrinsic.py         # Undistortion + plumb-line straightness evaluation
│   │   ├── calibrate_extrinsic.py        # SQPNP + optional --refine direct fisheye optimization
│   │   └── evaluate_extrinsic.py         # Shared-detector 3D->2D reprojection evaluation
│   ├── bev_2d/
│   │   ├── stitching_bev.py              # 2D BEV LUT generation (hard_seam/radial/seam_feather/multiband)
│   │   ├── render_bev.py                 # Real-time CPU LUT benchmark
│   │   └── evaluate_bev.py               # Overlap MAE, RMSE, P95, PSNR, SSIM, gradient correlation
│   ├── bowl_3d/
│   │   ├── build_bowl.py                 # Polar C^1 rounded-rectangle 3D bowl OBJ/MTL export
│   │   ├── stitching_bowl.py             # 3D bowl texture & LUT generation sharing svm.geometry.bowl_z
│   │   └── render_bowl.py                # Real-time CPU 3D bowl texture benchmark
│   ├── gpu_render/
│   │   ├── shaders/
│   │   │   ├── overlay.vert              # GLSL 330 Core shader for 3D sedan proxy & Ackermann ribbons
│   │   │   ├── overlay.frag              # Directional lit / unlit overlay fragment shader
│   │   │   ├── svm_bowl.vert             # GLSL 330 Core vertex shader (model-space overhead light)
│   │   │   └── svm_bowl.frag             # GLSL 330 Core multi-camera LUT fragment shader (--unlit parity)
│   │   ├── export_gpu_assets.py          # float32/float16 texel-center UV binary exporter + meta.json
│   │   ├── render_bowl_opengl.py         # GPUBowlSession: PBO, online gain, orbit/chase/topdown/split
│   │   └── render_parking_demo.py        # Dynamic split-screen reverse-parking sequence GIF renderer
│   ├── blender_render/
│   │   ├── preview_3d_bowl.py            # Blender GUI inspector (Z-Up, X-Forward)
│   │   └── render_cinematic.py           # Headless turntable MP4 renderer (Z-Up, X-Forward)
│   ├── runtime/
│   │   └── build_runtime_package.py      # Float LUTs + calibration -> lut.svmlut + manifest.json
│   └── utils/
│       └── generate_visuals.py           # Generates README comparison image & animation GIF
├── cpp/                                  # Dependency-free C++17 runtime (bit-exact with svm.lut_fixed)
│   ├── CMakeLists.txt
│   ├── README.md                         # Build, CLI and API usage
│   ├── include/svm/runtime.hpp           # Package/CameraLut types, load_svmlut, compose
│   ├── src/runtime.cpp                   # CRC32-verified loader, row-parallel integer composition
│   └── tools/svm_compose.cpp             # CLI: raw BGR frames in, composed frame out, --disable, --bench
├── demo/
│   ├── demo.py                           # Isolated quick-start demo (writes to demo/workspace/)
│   ├── export_yaml.py                    # Exports calibration + images into data/sample/
│   └── workspace/                        # Generated isolated demo outputs (never overwrites data/)
├── benchmarks/
│   ├── run_benchmarks.py                 # CPU vs. GPU FPS + orthographic unlit parity verification
│   └── results.json                      # Recorded benchmark & parity measurements
├── experiments/
│   ├── run_ablation_suite.py             # Blender-free quantitative ablation runner (Exp. 1-7)
│   ├── results.json                      # Recorded ablation metrics
│   ├── run_fault_injection.py            # Exp. 8: runtime fault injection, latency, false positives, C++ bench
│   └── fault_injection_results.json      # Recorded Exp. 8 metrics
├── tests/
│   ├── test_calibration_and_projection.py
│   ├── test_geometry.py
│   ├── test_photometric_and_gpu.py
│   ├── test_research_modules.py
│   ├── test_v03_validity.py              # Bowl defaults, ray tracing, seam angle, gains, blend metrics
│   ├── test_v04_production.py            # Online gain, Ackermann, arc-length UV, self-calib, EOL, float16
│   └── test_v05_runtime.py               # Fixed point, packages, health, state machine, C++ bit-exactness
├── docs/
│   ├── 01_camera_calibration.md          # Coordinate frames, Kannala-Brandt model, two-stage & TRF math
│   ├── 02_bev_2d_mapping.md              # Reverse projection, blending modes, Brown-Lowe photometry
│   ├── 03_bowl_3d_projection.md          # C^1 rounded-rectangle bowl SDF, gradients, normals, parallax
│   ├── 04_evaluation_metrics.md          # Calibration/overlap/seam/parity metrics + sample MAE analysis
│   ├── 05_gpu_rendering_pipeline.md      # OpenGL data layout, filtering rules, parity & FPS benchmarks
│   ├── 06_experiments_and_ablations.md   # Reproducible experiment reports & figures
│   ├── 07_production_runtime.md          # Fixed-point spec, packages, health, degradation, gap to production
│   ├── DIRECTORY_STRUCTURE.md            # This file
│   ├── references.bib                    # BibTeX citations
│   └── images/
│       └── experiments/                  # Generated publication-style ablation plots
├── data/
│   └── sample/                           # Bundled pre-calibrated 4-camera fisheye dataset (1920x1536)
├── scenes/                               # Blender 3.6 LTS scenes (calib_intrinsic, svm_v1, svm_square)
├── .github/workflows/ci.yml              # C++ build (-Werror) + pytest + bash syntax CI
├── CITATION.cff                          # Machine-readable academic citation metadata
├── config.py                             # Single source of truth for vehicle, BEV, bowl & blend params
├── pyproject.toml                        # Packaging metadata, pytest/black/isort config
├── requirements.txt                      # Core runtime dependencies
├── requirements-dev.txt                  # Development/test dependencies
├── run_pipeline.sh                       # End-to-end sequential runner with stage/step flags
├── Dockerfile
├── docker-compose.yml
└── README.md
```
