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
    # The full-command check can match a parent shell or an agent prompt.
    # Only a benchmark executable should hold the GPU. Include the sibling rod sweep.
    pgrep -fl fcd-bench >/dev/null || [[ $? == 1 ]] || exit 2
    while true; do
        if pgrep -l '^(fcd-bench($|-)|segments-metal$)'; then
            echo 'Waiting for the active GPU benchmark to finish...' >&2
            sleep 10
        else
            rc=$?
            [[ $rc == 1 ]] || exit "$rc"
            break
        fi
    done
fi
"$out/probe" "$@"
