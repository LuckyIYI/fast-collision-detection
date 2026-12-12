#!/usr/bin/env bash
# Run from a clean checkout with one visible GPU. Tested with CUDA 12.9.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# -ge 1 && $# -le 2 && ( $# == 1 || $2 == --smoke || $2 == --trace ) ]] || { echo "usage: scale.sh NEW_OUTPUT_DIR [--smoke|--trace]" >&2; exit 2; }
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
b=$PWD/.build/cuda
d=bench/multi_env
cuda=$(dirname "$(dirname "$(command -v nvcc)")")
export LD_LIBRARY_PATH="$b:$cuda/lib64:$cuda/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}"
if [[ ! -f "$b/libFastCollisionCUDA.so" ]]; then bash scripts/build_cuda.sh; fi
nvcc -std=c++17 -O2 --cudart shared -Wno-deprecated-gpu-targets -Xcompiler -ffp-contract=off,-pthread \
        -Iinclude -Icuda/include -Icore/include -Icore/src "$d/scale.cpp" core/src/collision_mesh.cpp \
        -L"$b" -lFastCollisionCUDA -ldl -o "$b/scale"
python3 -B "$d/test_scale.py"
if [[ ${2:-} == --smoke ]]; then
    python3 -B "$d/run_scale.py" "$out" smoke
    exit 0
fi
python3 -B "$d/run_scale.py" "$out" measure
python3 -B "$d/run_scale.py" "$out" depth
if [[ ${2:-} == --trace ]]; then
    g++ -std=c++17 -fPIC -shared -O2 -I"$cuda/include" -I"$cuda/extras/CUPTI/include" "$d/trace.cpp" \
    -L"$cuda/lib64" -L"$cuda/extras/CUPTI/lib64" -lcupti -o "$b/trace.so"
    python3 -B "$d/run_scale.py" "$out" trace
fi
python3 -B "$d/analyze_scale.py" "$out"
