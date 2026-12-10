#!/usr/bin/env bash
# Checks the CUDA twin on a machine without nvcc or a GPU (macOS clang is enough):
#   1. gen_topk.py --check: the generated kernels are up to date;
#   2. clang -x cuda -fsyntax-only on the runner + all kernels (host and sm_75 device passes),
#      with cuda_stubs.h standing in for the toolkit;
#   3. host_check: runs the one-thread-per-query CUDA kernels on the CPU against the reference,
#      and diffs the synthetic-stream checksums against the Metal runner (if a binary is given).
# Usage: bench/topk/cuda/check_cuda.sh [metal_runner_binary] [file.tks ...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TOPK="$(dirname "$HERE")"
TMP="${TMPDIR:-/tmp}/topk_cuda_check"
mkdir -p "$TMP"
CLANG="${CLANG:-clang}"
CXX="${CXX:-c++}"

python3 "$TOPK/gen_topk.py" --check

echo "== clang -x cuda -fsyntax-only (host + sm_75 device)"
"$CLANG" -x cuda --cuda-gpu-arch=sm_75 -nocudainc -nocudalib -std=c++17 -fsyntax-only \
    -Wall -Wextra -Wno-unused-parameter -DTK_CUDA_SYNTAX_STUBS -I"$HERE" "$HERE/topk_bench.cu"
echo "syntax OK"

echo "== host_check (thread variants on the CPU)"
"$CXX" -std=c++17 -O2 -Wall -Wno-unused-function -DTK_HOST_EMU -I"$HERE" "$HERE/host_check.cpp" -o "$TMP/host_check"
METAL_BIN="${1:-}"
[ $# -gt 0 ] && shift
"$TMP/host_check" "$@" | tee "$TMP/host_check.txt"

if [ -n "$METAL_BIN" ]; then
    echo "== checksum parity with the Metal runner"
    "$METAL_BIN" --kernels "$TOPK/topk_kernels.metal" --checksums --no-synthetic --out "$TMP/metal" \
        | grep -E 'Q=[0-9]+ +[0-9a-f]{16}$' | tr -s ' ' > "$TMP/metal_sums.txt"
    grep -E 'Q=[0-9]+ +[0-9a-f]{16}$' "$TMP/host_check.txt" | tr -s ' ' > "$TMP/cuda_sums.txt"
    if diff "$TMP/metal_sums.txt" "$TMP/cuda_sums.txt"; then
        echo "checksums identical ($(wc -l < "$TMP/cuda_sums.txt") streams)"
    else
        echo "CHECKSUM MISMATCH"; exit 1
    fi
fi
