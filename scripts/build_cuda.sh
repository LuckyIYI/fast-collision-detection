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
            echo "FCD_ST_KNN_SLOTS=8 requires FCD_CUDA_NEDO=1" >&2
            exit 2
        fi
        OUT_DIR="${OUT_DIR}-k8"
        EXTRA_FLAGS+=(-DFCD_ST_KNN_SLOTS=8)
        ;;
    *) echo "FCD_ST_KNN_SLOTS must be 4 or 8" >&2; exit 2 ;;
esac
mkdir -p "$OUT_DIR"

# Detect local GPU architecture if FCD_CUDA_ARCH is not provided (e.g. FCD_CUDA_ARCH=sm_89)
ARCH_FLAG=""
if [ -n "${FCD_CUDA_ARCH:-}" ]; then
    ARCH_FLAG="-arch=${FCD_CUDA_ARCH}"
elif command -v nvidia-smi >/dev/null 2>&1; then
    # awk reads the whole list; head -n1 would SIGPIPE nvidia-smi on multi-GPU hosts and pipefail would abort.
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk 'NR == 1 { gsub(/[.[:space:]]/, ""); print }')"
    if [ -n "$CC" ]; then
        ARCH_FLAG="-arch=sm_${CC}"
    fi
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
    cuda/src/st_knn.cu \
    cuda/src/bvh8.cu \
    cuda/src/grid_hash.cu \
    cuda/src/meshlet_knn.cu \
    cuda/src/meshlet_ccd.cu \
    cuda/src/fast_collision_engine.cu \
    "${EXTRA_SOURCES[@]}" \
    -o "${OUT_DIR}/libFastCollisionCUDA.so"

nvcc -std=c++17 -O3 --cudart shared -Wno-deprecated-gpu-targets \
    -Iinclude -Icuda/include -Icore/include -Icore/src -Icuda/src -Icuda/bench \
    cuda/bench/main.cpp core/src/collision_mesh.cpp \
    -L"${OUT_DIR}" -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA \
    -o "${OUT_DIR}/fcd-bench-cuda"

echo "Built:"
echo "  ${OUT_DIR}/libFastCollisionCUDA.so"
echo "  ${OUT_DIR}/fcd-bench-cuda"
