#!/usr/bin/env bash
# Standalone 3D Dynamic Particle / Point-Cloud STNC benchmark (Issue #115), CUDA side.
# Works on sm_75+ (T4, A6000, 4090, etc.).
#
#   ARCH=sm_86 bash bench/particles/cuda/run_particles_cuda.sh [--out DIR] [--rounds 5]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ARCH="${ARCH:-sm_75}"
NVCC="${NVCC:-nvcc}"
BIN="${TMPDIR:-/tmp}/bench_particles_cuda"
"$NVCC" -O3 -std=c++14 -arch="$ARCH" -o "$BIN" "$HERE/particles_bench.cu"
exec "$BIN" "$@"
