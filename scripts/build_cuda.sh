#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR=".build/cuda"
EXTRA_FLAGS=()
EXTRA_SOURCES=()
if [[ "${FCD_CUDA_NEDO:-0}" == 1 ]]; then
    OUT_DIR=".build/cuda-nedo"
    BVH_K="${FCD_BVH_TOP_K:-16}"
    case "$BVH_K" in
        4|8|16) ;;
        *) echo "FCD_BVH_TOP_K must be 4, 8 or 16" >&2; exit 2 ;;
    esac
    [[ "$BVH_K" == 16 ]] || OUT_DIR=".build/cuda-nedo-bvh${BVH_K}"
    EXTRA_FLAGS=(-DFCD_EE_BOTH_SIDES "-DFCD_BVH_TOP_K=${BVH_K}")
    EXTRA_SOURCES=(cuda/src/nedo_adapter.cu)
fi
if [[ -n "${FCD_BVH_TOP_K:-}" && "${FCD_CUDA_NEDO:-0}" != 1 ]]; then
    echo "FCD_BVH_TOP_K requires FCD_CUDA_NEDO=1" >&2
    exit 2
fi
case "${FCD_ST_KNN_SLOTS:-4}" in
    4) ;;
    8)
        if [[ "${FCD_CUDA_NEDO:-0}" != 1 ]]; then
            # Matched Warp comparisons retain canonical lower-ID EE ownership.
            EXTRA_FLAGS+=(-DFCD_BVH_TOP_K=8)
        fi
        OUT_DIR="${OUT_DIR}-k8"
        EXTRA_FLAGS+=(-DFCD_ST_KNN_SLOTS=8)
        ;;
    *) echo "FCD_ST_KNN_SLOTS must be 4 or 8" >&2; exit 2 ;;
esac
# st-knn operator ablations (paper Sec. 6, bench/ablation/run_ablation_cuda.sh): FCD_ST_ABLATE takes a
# comma-separated list of operators to turn off, FCD_ST_WING=0..4 sets the wing frontier depth.
if [[ -n "${FCD_ST_ABLATE:-}" || -n "${FCD_ST_WING:-}" ]]; then
    if [[ "${FCD_CUDA_NEDO:-0}" == 1 ]]; then
        echo "FCD_ST_ABLATE and FCD_ST_WING need the default build (no FCD_CUDA_NEDO)" >&2
        exit 2
    fi
    ABLATE_MASK=0
    ABLATE_TAG=""
    if [[ -n "${FCD_ST_ABLATE:-}" ]]; then
        IFS=',' read -r -a ABLATE_OPS <<< "$FCD_ST_ABLATE"
        for op in "${ABLATE_OPS[@]}"; do
            case "$op" in
                temporal)  bit=1 ;;
                reverse)   bit=2 ;;
                jfa)       bit=4 ;;
                vt-ee)     bit=8 ;;
                cfl)       bit=16 ;;
                reservoir) bit=32 ;;
                wide-face) bit=64 ;;
                wide-scan) bit=128 ;;
                remap)     bit=256 ;;
                *) echo "FCD_ST_ABLATE: unknown operator '$op' (temporal, reverse, jfa, vt-ee, cfl, reservoir, wide-face, wide-scan, remap)" >&2; exit 2 ;;
            esac
            ABLATE_MASK=$((ABLATE_MASK | bit))
        done
        ABLATE_TAG="${FCD_ST_ABLATE//,/+}"
        EXTRA_FLAGS+=("-DFCD_ST_ABLATE=${ABLATE_MASK}")
    fi
    if [[ -n "${FCD_ST_WING:-}" ]]; then
        case "$FCD_ST_WING" in
            0|1|2|3|4) ;;
            *) echo "FCD_ST_WING must be 0..4" >&2; exit 2 ;;
        esac
        ABLATE_TAG="${ABLATE_TAG:+${ABLATE_TAG}+}wing${FCD_ST_WING}"
        EXTRA_FLAGS+=("-DFCD_ST_WING=${FCD_ST_WING}")
    fi
    OUT_DIR=".build/cuda-ablate-${ABLATE_TAG}"
fi
if [[ "${FCD_ST_WORLDS:-0}" == 1 ]]; then
    if [[ "$OUT_DIR" != .build/cuda || -n "${FCD_ST_ABLATE:-}${FCD_ST_WING:-}" ]]; then
        echo "FCD_ST_WORLDS requires the default K4 CUDA configuration" >&2
        exit 2
    fi
    OUT_DIR=".build/cuda-st-worlds"
    EXTRA_FLAGS+=(-DFCD_ENABLE_ST_WORLDS)
fi
mkdir -p "$OUT_DIR"

# Detect local GPU architecture if FCD_CUDA_ARCH is not provided (e.g. FCD_CUDA_ARCH=sm_89)
ARCH_FLAG=""
if [ -n "${FCD_CUDA_ARCH:-}" ]; then
    ARCH_FLAG="-arch=${FCD_CUDA_ARCH}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    # Build for every distinct GPU on the host, as build_cuda.ps1 and the CMake default do. nvidia-smi
    # lists all GPUs whatever CUDA_VISIBLE_DEVICES says, so building for the first one only leaves no
    # code for the others on a mixed host. awk reads the whole list (head would SIGPIPE nvidia-smi).
    ARCH_FLAG="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk '{ gsub(/[.[:space:]]/, "") } /^[0-9]+$/ && !seen[$0]++ { printf "-gencode=arch=compute_%s,code=sm_%s ", $0, $0 }')"
fi
if [ -z "$ARCH_FLAG" ]; then
    ARCH_FLAG="-arch=native"
fi

echo "Building CUDA backend (${ARCH_FLAG}) -> ${OUT_DIR} ..."

nvcc -std=c++17 -O3 --use_fast_math ${ARCH_FLAG} \
    "${EXTRA_FLAGS[@]}" \
    --cudart shared -Xcompiler -fPIC,-fvisibility=hidden \
    -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources -Icuda/src \
    -shared \
    core/src/collision_mesh.cpp \
    core/src/fcd_core.cpp \
    core/src/meshlet_build.cpp \
    core/src/signed_transport.cpp \
    cuda/src/st_knn.cu \
    cuda/src/bvh8.cu \
    cuda/src/grid_hash.cu \
    cuda/src/meshlet_knn.cu \
    cuda/src/signed_transport.cu \
    cuda/src/directed_vt.cu \
    cuda/src/fast_collision_engine.cu \
    "${EXTRA_SOURCES[@]}" \
    -o "${OUT_DIR}/libFastCollisionCUDA.so"

nvcc -std=c++17 -O3 --cudart shared -Wno-deprecated-gpu-targets \
    "${EXTRA_FLAGS[@]}" \
    -Iinclude -Icuda/include -Icore/include -Icore/src -Icuda/src -Icuda/bench \
    cuda/bench/main.cpp core/src/collision_mesh.cpp \
    -L"${OUT_DIR}" -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA \
    -o "${OUT_DIR}/fcd-bench-cuda"

echo "Built:"
echo "  ${OUT_DIR}/libFastCollisionCUDA.so"
echo "  ${OUT_DIR}/fcd-bench-cuda"
