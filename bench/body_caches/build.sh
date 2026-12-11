#!/usr/bin/env bash
# Isolated Linux CUDA libraries, one fixed topology per loaded module.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=.build/body-caches
src=bench/body_caches
flags=(-std=c++17 -O3 --use_fast_math -arch="${FCD_CUDA_ARCH:-native}" --cudart shared
       -Xcompiler -fPIC,-fvisibility=hidden -Iinclude -Icuda/include -Icore/include -Icore/src
       -ISources/FastCollision/Resources -Icuda/src -I"$src")
mkdir -p "$out"
build() {
    local variant=$1 dir=cuda/src k=4
    local opts=()
    case "$variant" in
        global8) k=8 ;;
        global4) ;;
        self4|cross4)
            dir="$out/$variant"
            mkdir -p "$dir"
            cp cuda/src/{st_knn,meshlet_knn}.cu "$dir/"
            patch --batch --fuzz=0 -s -d "$dir" -p1 < "$src/filter.patch"
            if [[ $variant == cross4 ]]; then opts+=(-DBODY_CROSS=1); else opts+=(-DBODY_CROSS=0); fi
            ;;
        *) echo "Unknown variant $variant" >&2; exit 2;;
    esac
    echo "Building $variant"
    nvcc "${flags[@]}" -DFCD_ST_KNN_SLOTS="$k" "${opts[@]}" -shared \
        core/src/{collision_mesh,fcd_core,meshlet_build}.cpp cuda/src/{bvh8,grid_hash,fast_collision_engine}.cu \
        "$dir"/{st_knn,meshlet_knn}.cu -o "$out/$variant.so"
}
if [[ $# == 0 ]]; then set -- global4 global8 self4 cross4; fi
for variant in "$@"; do
    if [[ $variant != driver ]]; then build "$variant"; fi
done
# Include only the original solver and its patch tests.
awk '
    /^#include "detector.hpp"/ { replaced = 1; next }
    /^void simulate\(/ { found = 1; print "}"; exit }
    { print }
    END { if (!replaced || !found) exit 1 }
' bench/rigid_deformable/grasp.cpp > "$out/pinch.inc"
nvcc -std=c++17 -O3 -arch="${FCD_CUDA_ARCH:-native}" --cudart shared -Xcompiler -ffp-contract=off -Xlinker --export-dynamic \
    -Iinclude -Icuda/include -Icore/include -Icore/src -I"$out" "$src/main.cpp" \
    core/src/collision_mesh.cpp -ldl -o "$out/bench"
