#!/usr/bin/env bash
# Rods, cables and worm piles on the CUDA indexed-segment API (#197).
# Usage: bash bench/rods/run_rods.sh [--quick] [--scene NAME] [--csv FILE]
set -euo pipefail
cd "$(dirname "$0")/../.."
out=.build/rods
mkdir -p "$out"
nvcc -std=c++17 -O3 -arch="${FCD_CUDA_ARCH:-native}" -Icuda/include bench/rods/rods.cu -o "$out/rods"
"$out/rods" "$@"
