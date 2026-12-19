#!/usr/bin/env bash
# run_pipeline.sh
# Sequentially executes the full Open-3D-Surround-View pipeline:
#   1. Synthetic capture   (Blender – skipped if no scene file provided)
#      └─ capture_intrinsic, capture_extrinsic (also renders images_eval/)
#   2. Calibration         (intrinsic -> extrinsic, optional evaluation)
#   3. BEV 2D              (stitch -> render, optional evaluation)
#   4. Bowl 3D             (build -> stitch -> render)
#   5. GPU asset export    (optional OpenGL render)
#
# Run with -h for full flag reference.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

BOLD='\033[1m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; RED='\033[0;31m'; NC='\033[0m'

log_stage()  { echo -e "\n${BOLD}${GREEN}▶ $*${NC}"; }
log_info()   { echo -e "  ${YELLOW}→${NC} $*"; }
log_skip()   { echo -e "  ${YELLOW}⚠ SKIP:${NC} $*"; }
log_error()  { echo -e "  ${RED}✗ ERROR:${NC} $*" >&2; }

DATA_DIR=""
SCENE_INTRINSIC=""
SCENE_EXTRINSIC=""
WITH_EVAL=0
WITH_GPU_RENDER=0
BLEND_MODE=""
GAIN_COMP=0
GAIN_COMP_PER_CHANNEL=0
REFINE_EXTRINSIC=0
EOL_CHECK=0
UV_MODE=""
LUT_PRECISION=""
GPU_EXTRA_ARGS=()

SKIP_CAPTURE=0
SKIP_CALIBRATION=0
SKIP_BEV=0
SKIP_BOWL=0
SKIP_GPU=0

SKIP_CAPTURE_INTRINSIC=0
SKIP_CAPTURE_EXTRINSIC=0
SKIP_CALIBRATE_INTRINSIC=0
SKIP_CALIBRATE_EXTRINSIC=0
SKIP_BEV_STITCH=0
SKIP_BEV_RENDER=0
SKIP_BOWL_BUILD=0
SKIP_BOWL_STITCH=0
SKIP_BOWL_RENDER=0

run_py() {
    log_info "python3 $*"
    python3 "$@"
}

run_blender() {
    local scene="$1"; shift
    if ! command -v blender >/dev/null 2>&1; then
        log_error "blender not found in PATH."
        exit 1
    fi
    if [[ -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null 2>&1; then
        log_info "xvfb-run -a blender -b $scene -P $*"
        xvfb-run -a blender -b "$scene" -P "$@"
    else
        log_info "blender -b $scene -P $*"
        blender -b "$scene" -P "$@"
    fi
}

require_arg() {
    if [[ $# -lt 2 || -z "${2:-}" ]]; then
        log_error "Option $1 requires a value."
        exit 1
    fi
}

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

General options:
  --data-dir <dir>                Root data directory (default: ./data)
  --scene-intrinsic <file>        Path to calib_intrinsic.blend
  --scene-extrinsic <file>        Path to svm_v1.blend
  --blend-mode <mode>             radial | seam_feather | hard_seam | multiband
  --gain-comp                     Enable least-squares exposure gain compensation
  --gain-comp-per-channel         Enable per-channel BGR gain compensation
  --refine-extrinsic              Refine camera extrinsics on raw fisheye image plane
  --eol-check                     Enforce End-of-Line calibration tolerance gates
  --uv-mode <mode>                planar_xy | arc_length (3D bowl UV parameterization)
  --lut-precision <dtype>         float32 | float16 (GPU LUT binary format)
  --online-gain                   Adapt gains per frame in real-time GPU render
  --use-pbo                       Use double-buffered PBO upload in GPU render
  --view-mode <mode>              orbit | chase | topdown | split (GPU render)
  --show-car                      Render 3D vehicle proxy in GPU render
  --steer-deg <deg>               Render Ackermann trajectory overlay in GPU render
  --with-eval                     Run intrinsic, extrinsic, and BEV evaluation scripts
  --with-gpu-render               Also execute render_bowl_opengl.py after export

Stage-level skip flags:
  --skip-capture                  Skip synthetic capture stage
  --skip-calibration              Skip calibration stage
  --skip-bev                      Skip BEV 2D stage
  --skip-bowl                     Skip Bowl 3D stage
  --skip-gpu                      Skip GPU asset export stage

Step-level skip flags:
  --skip-capture-intrinsic        Skip capture_intrinsic.py
  --skip-capture-extrinsic        Skip capture_extrinsic.py
  --skip-calibrate-intrinsic      Skip calibrate_intrinsic.py
  --skip-calibrate-extrinsic      Skip calibrate_extrinsic.py
  --skip-bev-stitch               Skip stitching_bev.py
  --skip-bev-render               Skip render_bev.py
  --skip-bowl-build               Skip build_bowl.py
  --skip-bowl-stitch              Skip stitching_bowl.py
  --skip-bowl-render              Skip render_bowl.py

  -h, --help                      Show this help message
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir)                 require_arg "$1" "${2:-}"; DATA_DIR="$2";         shift 2 ;;
        --scene-intrinsic)          require_arg "$1" "${2:-}"; SCENE_INTRINSIC="$2";  shift 2 ;;
        --scene-extrinsic)          require_arg "$1" "${2:-}"; SCENE_EXTRINSIC="$2";  shift 2 ;;
        --blend-mode)               require_arg "$1" "${2:-}"; BLEND_MODE="$2";       shift 2 ;;
        --gain-comp)                GAIN_COMP=1;                 shift ;;
        --gain-comp-per-channel)    GAIN_COMP_PER_CHANNEL=1;     shift ;;
        --refine-extrinsic)         REFINE_EXTRINSIC=1;          shift ;;
        --eol-check)                EOL_CHECK=1;                 shift ;;
        --uv-mode)                  require_arg "$1" "${2:-}"; UV_MODE="$2";          shift 2 ;;
        --lut-precision)            require_arg "$1" "${2:-}"; LUT_PRECISION="$2";    shift 2 ;;
        --online-gain)              GPU_EXTRA_ARGS+=(--online-gain); shift ;;
        --use-pbo)                  GPU_EXTRA_ARGS+=(--use-pbo);     shift ;;
        --view-mode)                require_arg "$1" "${2:-}"; GPU_EXTRA_ARGS+=(--view-mode "$2"); shift 2 ;;
        --show-car)                 GPU_EXTRA_ARGS+=(--show-car);    shift ;;
        --steer-deg)                require_arg "$1" "${2:-}"; GPU_EXTRA_ARGS+=(--steer-deg "$2"); shift 2 ;;
        --with-eval)                WITH_EVAL=1;                 shift ;;
        --with-gpu-render)          WITH_GPU_RENDER=1;           shift ;;
        --skip-capture)             SKIP_CAPTURE=1;              shift ;;
        --skip-calibration)         SKIP_CALIBRATION=1;          shift ;;
        --skip-bev)                 SKIP_BEV=1;                  shift ;;
        --skip-bowl)                SKIP_BOWL=1;                 shift ;;
        --skip-gpu)                 SKIP_GPU=1;                  shift ;;
        --skip-capture-intrinsic)   SKIP_CAPTURE_INTRINSIC=1;    shift ;;
        --skip-capture-extrinsic)   SKIP_CAPTURE_EXTRINSIC=1;    shift ;;
        --skip-calibrate-intrinsic) SKIP_CALIBRATE_INTRINSIC=1;  shift ;;
        --skip-calibrate-extrinsic) SKIP_CALIBRATE_EXTRINSIC=1;  shift ;;
        --skip-bev-stitch)          SKIP_BEV_STITCH=1;           shift ;;
        --skip-bev-render)          SKIP_BEV_RENDER=1;           shift ;;
        --skip-bowl-build)          SKIP_BOWL_BUILD=1;           shift ;;
        --skip-bowl-stitch)         SKIP_BOWL_STITCH=1;          shift ;;
        --skip-bowl-render)         SKIP_BOWL_RENDER=1;          shift ;;
        -h|--help)                  usage ;;
        *) log_error "Unknown option: $1"; usage ;;
    esac
done

DATA_ARGS=()
if [[ -n "$DATA_DIR" ]]; then
    DATA_ARGS=(--data-dir "$DATA_DIR")
fi

STITCH_ARGS=("${DATA_ARGS[@]+"${DATA_ARGS[@]}"}")
if [[ -n "$BLEND_MODE" ]]; then
    STITCH_ARGS+=(--blend-mode "$BLEND_MODE")
fi
if [[ "$GAIN_COMP" -eq 1 ]]; then
    STITCH_ARGS+=(--gain-comp)
fi
if [[ "$GAIN_COMP_PER_CHANNEL" -eq 1 ]]; then
    STITCH_ARGS+=(--gain-comp-per-channel)
fi

EXTR_ARGS=("${DATA_ARGS[@]+"${DATA_ARGS[@]}"}")
if [[ "$REFINE_EXTRINSIC" -eq 1 ]]; then
    EXTR_ARGS+=(--refine)
fi

EXTR_EVAL_ARGS=("${DATA_ARGS[@]+"${DATA_ARGS[@]}"}")
if [[ "$EOL_CHECK" -eq 1 ]]; then
    EXTR_EVAL_ARGS+=(--eol-check)
fi

BOWL_UV_ARGS=("${DATA_ARGS[@]+"${DATA_ARGS[@]}"}")
BOWL_STITCH_ARGS=("${STITCH_ARGS[@]+"${STITCH_ARGS[@]}"}")
if [[ -n "$UV_MODE" ]]; then
    BOWL_UV_ARGS+=(--uv-mode "$UV_MODE")
    BOWL_STITCH_ARGS+=(--uv-mode "$UV_MODE")
fi

GPU_EXPORT_ARGS=("${DATA_ARGS[@]+"${DATA_ARGS[@]}"}")
if [[ -n "$LUT_PRECISION" ]]; then
    GPU_EXPORT_ARGS+=(--lut-precision "$LUT_PRECISION")
fi

echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${BOLD}  SVM Pipeline Runner${NC}"
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

# ── Stage 1: Synthetic Capture ───────────────────────────────────────────────
log_stage "Stage 1 / 5 — Synthetic Capture"
if [[ "$SKIP_CAPTURE" -eq 1 ]]; then
    log_skip "Capture stage skipped (--skip-capture)"
else
    if [[ "$SKIP_CAPTURE_INTRINSIC" -eq 1 ]]; then
        log_skip "capture_intrinsic.py (--skip-capture-intrinsic)"
    elif [[ -z "$SCENE_INTRINSIC" ]]; then
        log_skip "No --scene-intrinsic provided; skipping capture_intrinsic.py"
    elif [[ ! -f "$SCENE_INTRINSIC" ]]; then
        log_error "Scene file not found: $SCENE_INTRINSIC"
        exit 1
    else
        run_blender "$SCENE_INTRINSIC" pipeline/synthetic_capture/capture_intrinsic.py
    fi

    if [[ "$SKIP_CAPTURE_EXTRINSIC" -eq 1 ]]; then
        log_skip "capture_extrinsic.py (--skip-capture-extrinsic)"
    elif [[ -z "$SCENE_EXTRINSIC" ]]; then
        log_skip "No --scene-extrinsic provided; skipping capture_extrinsic.py"
    elif [[ ! -f "$SCENE_EXTRINSIC" ]]; then
        log_error "Scene file not found: $SCENE_EXTRINSIC"
        exit 1
    else
        run_blender "$SCENE_EXTRINSIC" pipeline/synthetic_capture/capture_extrinsic.py
    fi
fi

# ── Stage 2: Calibration ─────────────────────────────────────────────────────
log_stage "Stage 2 / 5 — Calibration"
if [[ "$SKIP_CALIBRATION" -eq 1 ]]; then
    log_skip "Calibration stage skipped (--skip-calibration)"
else
    if [[ "$SKIP_CALIBRATE_INTRINSIC" -eq 1 ]]; then
        log_skip "calibrate_intrinsic.py (--skip-calibrate-intrinsic)"
    else
        run_py pipeline/calibration/calibrate_intrinsic.py "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}"
        if [[ "$WITH_EVAL" -eq 1 ]]; then
            run_py pipeline/calibration/evaluate_intrinsic.py "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}"
        fi
    fi
    if [[ "$SKIP_CALIBRATE_EXTRINSIC" -eq 1 ]]; then
        log_skip "calibrate_extrinsic.py (--skip-calibrate-extrinsic)"
    else
        run_py pipeline/calibration/calibrate_extrinsic.py "${EXTR_ARGS[@]+"${EXTR_ARGS[@]}"}"
        if [[ "$WITH_EVAL" -eq 1 ]]; then
            run_py pipeline/calibration/evaluate_extrinsic.py "${EXTR_EVAL_ARGS[@]+"${EXTR_EVAL_ARGS[@]}"}"
        fi
    fi
fi

# ── Stage 3: BEV 2D ──────────────────────────────────────────────────────────
log_stage "Stage 3 / 5 — BEV 2D"
if [[ "$SKIP_BEV" -eq 1 ]]; then
    log_skip "BEV stage skipped (--skip-bev)"
else
    if [[ "$SKIP_BEV_STITCH" -eq 1 ]]; then
        log_skip "stitching_bev.py (--skip-bev-stitch)"
    else
        run_py pipeline/bev_2d/stitching_bev.py "${STITCH_ARGS[@]+"${STITCH_ARGS[@]}"}"
    fi
    if [[ "$SKIP_BEV_RENDER" -eq 1 ]]; then
        log_skip "render_bev.py (--skip-bev-render)"
    else
        run_py pipeline/bev_2d/render_bev.py "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}"
    fi
    if [[ "$WITH_EVAL" -eq 1 ]]; then
        run_py pipeline/bev_2d/evaluate_bev.py "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}"
    fi
fi

# ── Stage 4: Bowl 3D ─────────────────────────────────────────────────────────
log_stage "Stage 4 / 5 — Bowl 3D"
if [[ "$SKIP_BOWL" -eq 1 ]]; then
    log_skip "Bowl stage skipped (--skip-bowl)"
else
    if [[ "$SKIP_BOWL_BUILD" -eq 1 ]]; then
        log_skip "build_bowl.py (--skip-bowl-build)"
    else
        run_py pipeline/bowl_3d/build_bowl.py "${BOWL_UV_ARGS[@]+"${BOWL_UV_ARGS[@]}"}"
    fi
    if [[ "$SKIP_BOWL_STITCH" -eq 1 ]]; then
        log_skip "stitching_bowl.py (--skip-bowl-stitch)"
    else
        run_py pipeline/bowl_3d/stitching_bowl.py "${BOWL_STITCH_ARGS[@]+"${BOWL_STITCH_ARGS[@]}"}"
    fi
    if [[ "$SKIP_BOWL_RENDER" -eq 1 ]]; then
        log_skip "render_bowl.py (--skip-bowl-render)"
    else
        run_py pipeline/bowl_3d/render_bowl.py "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}"
    fi
fi

# ── Stage 5: GPU Asset Export ────────────────────────────────────────────────
log_stage "Stage 5 / 5 — GPU Asset Export"
if [[ "$SKIP_GPU" -eq 1 ]]; then
    log_skip "GPU export stage skipped (--skip-gpu)"
else
    run_py pipeline/gpu_render/export_gpu_assets.py "${GPU_EXPORT_ARGS[@]+"${GPU_EXPORT_ARGS[@]}"}"
    if [[ "$WITH_GPU_RENDER" -eq 1 ]]; then
        if [[ -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null 2>&1; then
            xvfb-run -s "-screen 0 1280x720x24" python3 pipeline/gpu_render/render_bowl_opengl.py "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}" "${GPU_EXTRA_ARGS[@]+"${GPU_EXTRA_ARGS[@]}"}"
        else
            run_py pipeline/gpu_render/render_bowl_opengl.py "${DATA_ARGS[@]+"${DATA_ARGS[@]}"}" "${GPU_EXTRA_ARGS[@]+"${GPU_EXTRA_ARGS[@]}"}"
        fi
    fi
fi

echo -e "\n${BOLD}${GREEN}✔ Pipeline complete.${NC}\n"
