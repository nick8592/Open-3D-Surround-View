# Repository Directory Structure

```text
Open-3D-Surround-View/
├── svm/                                  # Shared pure-function core library
│   ├── __init__.py
│   ├── adas.py                           # Ackermann steering kinematics, 2D/GL ribbons & 3D car proxy
│   ├── calibration.py                    # Chessboard, equidistant, TRF/photometric self-calib & EOL gates
│   ├── geometry.py                       # Vehicle-center frame, BEV/arc-length bowl, normals, pads, raycast
│   ├── io.py                             # ProjectPaths, NPZ/XML/YAML/JSON/LUT/OBJ I/O (pickle-free archives)
│   ├── metrics.py                        # SE(3) pose errors, SSIM/PSNR/MAE, fixed-region blend metrics, parity
│   ├── photometric.py                    # Brown-Lowe, OnlineGainCompensator, vignetting, multiband blend
│   ├── projection.py                     # World->fisheye projection, LUTs, CPU lut/multiband composition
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
│   └── utils/
│       └── generate_visuals.py           # Generates README comparison image & animation GIF
├── demo/
│   ├── demo.py                           # Isolated quick-start demo (writes to demo/workspace/)
│   ├── export_yaml.py                    # Exports calibration + images into data/sample/
│   └── workspace/                        # Generated isolated demo outputs (never overwrites data/)
├── benchmarks/
│   ├── run_benchmarks.py                 # CPU vs. GPU FPS + orthographic unlit parity verification
│   └── results.json                      # Recorded benchmark & parity measurements
├── experiments/
│   ├── run_ablation_suite.py             # Blender-free 4-experiment quantitative ablation runner
│   └── results.json                      # Recorded ablation metrics
├── tests/
│   ├── test_calibration_and_projection.py
│   ├── test_geometry.py
│   ├── test_photometric_and_gpu.py
│   ├── test_research_modules.py
│   ├── test_v03_validity.py              # Bowl defaults, ray tracing, seam angle, gains, blend metrics
│   └── test_v04_production.py            # Online gain, Ackermann, arc-length UV, self-calib, EOL, float16
├── docs/
│   ├── 01_camera_calibration.md          # Coordinate frames, Kannala-Brandt model, two-stage & TRF math
│   ├── 02_bev_2d_mapping.md              # Reverse projection, blending modes, Brown-Lowe photometry
│   ├── 03_bowl_3d_projection.md          # C^1 rounded-rectangle bowl SDF, gradients, normals, parallax
│   ├── 04_evaluation_metrics.md          # Calibration/overlap/seam/parity metrics + sample MAE analysis
│   ├── 05_gpu_rendering_pipeline.md      # OpenGL data layout, filtering rules, parity & FPS benchmarks
│   ├── 06_experiments_and_ablations.md   # Reproducible experiment reports & figures
│   ├── DIRECTORY_STRUCTURE.md            # This file
│   ├── references.bib                    # BibTeX citations
│   └── images/
│       └── experiments/                  # Generated publication-style ablation plots
├── data/
│   └── sample/                           # Bundled pre-calibrated 4-camera fisheye dataset (1920x1536)
├── scenes/                               # Blender 3.6 LTS scenes (calib_intrinsic, svm_v1, svm_square)
├── .github/workflows/ci.yml              # Pytest + bash syntax CI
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
