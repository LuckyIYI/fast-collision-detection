#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=bench/failure_modes/meshlet_closing_fold
case "${1:-}" in
    ""|--cpu) ;;
    *) echo "usage: $0 [--cpu]" >&2; exit 2 ;;
esac
swift build -c release
bin=$(swift build -c release --show-bin-path)
out=.build/meshlet-closing-fold
mkdir -p "$out"
swiftc -O -module-cache-path "$out/modules" -target "$(uname -m)-apple-macosx14.0" -I "$bin/Modules" -I "$bin/FastCollisionCore.build" \
    -L "$bin" -lFastCollisionC -Xlinker -rpath -Xlinker "$bin" \
    Sources/fcd-bench/Oracle.swift "$src/Scene.swift" "$src/main.swift" -o "$out/probe"
cp -R "$bin/FastCollision_FastCollision.bundle" "$out/"
if [[ ${1:-} != --cpu ]]; then
    # No timings are reported. Still keep sibling GPU sweeps undisturbed.
    if pgrep -fl fcd-bench; then
        echo 'fcd-bench is running. Retry after the sweep finishes.' >&2
        exit 1
    else
        rc=$?
        [[ $rc == 1 ]] || { echo 'Cannot inspect running benchmarks.' >&2; exit "$rc"; }
    fi
fi
"$out/probe" "$@"
