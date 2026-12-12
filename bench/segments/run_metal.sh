#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"
work="$root/.build/segments-benchmark"
mkdir -p "$work"

# Use the actual release resource bundle and engine. Private-state instrumentation
# lives in this transient compilation unit, outside the package's public targets.
if [[ -n "${FCD_RELEASE_DIR:-}" ]]; then
    release="$FCD_RELEASE_DIR"
else
    swift build -c release
    release="$(swift build -c release --show-bin-path)"
fi
cat Sources/FastCollision/SegmentCollisionEngine.swift "$here/Profile.swift.inc" > "$work/SegmentCollisionEngine.swift"
swiftc -O -module-cache-path "$work/modules" "$work/SegmentCollisionEngine.swift" \
    "$release/FastCollision.build/DerivedSources/resource_bundle_accessor.swift" \
    "$here/Scenes.swift" "$here/Verify.swift" "$here/main.swift" -o "$work/segments-metal"
if [[ "${1:-}" == "--build-only" ]]; then exit 0; fi
out="${1:-$work/results}"
mkdir -p "$out"
# Status 1 means no match. A permissions error cannot establish an idle GPU.
while true; do
    if pgrep -fl fcd-bench; then
        echo "Waiting for fcd-bench to finish..." >&2
        sleep 10
    else
        status=$?
        if [[ $status -eq 1 ]]; then break; fi
        exit "$status"
    fi
done
"$work/segments-metal" "$out/frames.json"
python3 "$here/summarize.py" "$out/frames.json"
