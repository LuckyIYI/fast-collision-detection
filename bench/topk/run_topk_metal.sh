#!/usr/bin/env bash
# Top-K scaling microbenchmark (issue #97), Metal side. Standalone: not part of `swift build`,
# fcd-bench or score.sh, and it changes nothing in the st-knn / meshlet-knn kernels.
#
#   bash bench/topk/run_topk_metal.sh --check --streams bench/topk/streams   # every variant/K vs the CPU reference (exit 1 on mismatch)
#   bash bench/topk/run_topk_metal.sh --stats --streams DIR                  # acceptance statistics on recorded streams
#   bash bench/topk/run_topk_metal.sh --time --occupancy --streams DIR --quiet-gate 10 --out OUTDIR
#   python3 bench/topk/metal_shader_stats.py                                 # AIR allocas + native code size per kernel
#   python3 bench/topk/metal_spill_trace.py "${TMPDIR:-/tmp}/bench_topk_metal"  # driver-reported spill bytes per kernel
#
# DIR holds recorded st-knn / meshlet-knn candidate streams (*.tks, TKS1 format in tks_tool.py),
# written by bench/topk/capture/capture.sh; bench/topk/streams/ is a small committed sample.
# Synthetic streams are generated in-process. CUDA twin: bench/topk/cuda/run_t4.sh.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
python3 "$ROOT_DIR/bench/topk/gen_topk.py" --check >/dev/null || {
    echo "bench/topk/topk_kernels.metal is stale: run python3 bench/topk/gen_topk.py" >&2; exit 2; }
BIN="${TMPDIR:-/tmp}/bench_topk_metal"
swiftc -O "$ROOT_DIR/bench/topk/TopkBench.swift" -o "$BIN"
cd "$ROOT_DIR"
exec "$BIN" --kernels "$ROOT_DIR/bench/topk/topk_kernels.metal" "$@"
