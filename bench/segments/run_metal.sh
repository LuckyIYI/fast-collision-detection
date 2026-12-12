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
# Full command lines can contain entire issue descriptions. Never print them.
# Check the executable name before treating a match as a live benchmark.
if pgrep -fl fcd-bench >/dev/null; then
    :
else
    status=$?
    [[ $status -eq 1 ]] || exit "$status"
fi
while true; do
    if pgrep -lx 'fcd-bench([._-].*)?|segments-metal'; then
        echo "Waiting for an active benchmark executable to finish..." >&2
        sleep 10
    else
        status=$?
        [[ $status -eq 1 ]] || exit "$status"
        break
    fi
done
"$work/segments-metal" "$out/frames.json"
python3 "$here/summarize.py" "$out/frames.json"
