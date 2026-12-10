#!/usr/bin/env bash
# Standalone 3D Dynamic Particle / Point-Cloud STNC benchmark (Issue #115), Metal side.
# Not part of `swift build`, fcd-bench, or score.sh; changes nothing in cloth backends.
#
#   bash bench/particles/run_particles_metal.sh [--out bench/particles/results/m5] [--rounds 5]
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="${TMPDIR:-/tmp}/bench_particles_metal"
swiftc -O "$ROOT_DIR/bench/particles/ParticlesBench.swift" -o "$BIN"
cd "$ROOT_DIR"
exec "$BIN" --kernels "$ROOT_DIR/bench/particles/particles_kernels.metal" "$@"
