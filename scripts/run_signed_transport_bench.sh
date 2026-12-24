#!/usr/bin/env bash
# Build and run the current-pose Top-8 bench for CUDA Signed Transport (issue #280).
# Compiles the engine with the flags scripts/build_cuda.sh uses for FCD_ST_KNN_SLOTS=8 and writes only
# to .build/cuda-signed-bench. Set BUILD_ONLY=1 to skip the run.
#
#   scripts/run_signed_transport_bench.sh [--out run.jsonl] [--timing-only | --accuracy-only]
#                                         [--check-reference] [--scene NAME] [--reps N] [--device N]
#   python3 bench/signed_transport/summarize.py run1.jsonl run2.jsonl run3.jsonl
set -euo pipefail
OUT_DIR="$(cd "$(dirname "$0")/.." && pwd)/.build/cuda-signed-bench"
BIN="$OUT_DIR/fcd-bench-signed-transport"
(
    cd "$(dirname "$0")/.."
    mkdir -p "$OUT_DIR"
    if [ -n "${FCD_CUDA_ARCH:-}" ]; then
        ARCH="-arch=${FCD_CUDA_ARCH}"
    else
        ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk '{ gsub(/[.[:space:]]/, "") } /^[0-9]+$/ && !seen[$0]++ { printf "-gencode=arch=compute_%s,code=sm_%s ", $0, $0 }')"
    fi
    # shellcheck disable=SC2086  # ARCH may hold several flags
    nvcc -std=c++17 -O3 --use_fast_math ${ARCH:--arch=native} -Wno-deprecated-gpu-targets \
        -DFCD_BVH_TOP_K=8 -DFCD_ST_KNN_SLOTS=8 --cudart shared -Xcompiler -pthread \
        -Xlinker --wrap=cudaMalloc -Xlinker --wrap=cudaFree \
        -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources -Icuda/src \
        cuda/bench/signed_transport_bench.cu \
        core/src/collision_mesh.cpp core/src/fcd_core.cpp core/src/meshlet_build.cpp core/src/signed_transport.cpp \
        cuda/src/st_knn.cu cuda/src/bvh8.cu cuda/src/grid_hash.cu cuda/src/meshlet_knn.cu \
        cuda/src/signed_transport.cu cuda/src/directed_vt.cu \
        -o "$BIN"
)
[ "${BUILD_ONLY:-0}" = 1 ] || "$BIN" "$@"
