#!/usr/bin/env bash
# Run after building both NeDO variants with BVH8 K=16 (see docs/cuda.md).
set -euo pipefail
cd "$(dirname "$0")/.."
for k in 4 8; do
    out=.build/cuda-nedo
    if [[ $k == 8 ]]; then out+=-k8; fi
    nvcc -std=c++17 -O2 --cudart shared -Iinclude -Icuda/include \
        -DFCD_TEST_SPATIAL_ONLY -DFCD_EE_BOTH_SIDES -DFCD_BVH_TOP_K=16 -DFCD_ST_KNN_SLOTS="$k" tests/test_cuda.cpp \
        -L"$out" -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA -o "$out/test-spatial"
    "$out/test-spatial" --meshlet-spatial-only
    result=$("$out/fcd-bench-cuda" --meshlet-spatial --audit-frame "8K Two-Layer Shear" 0)
    echo "$result"
    [[ $result == *"VT Top-$k 0/"*"EE Top-$k 0/"*"Invalid 0" ]]
done
