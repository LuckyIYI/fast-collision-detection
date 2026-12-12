#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-metal}
case "$mode" in cpu|metal) ;; *) echo 'usage: run.sh cpu|metal [output-directory]' >&2; exit 2;; esac
here=bench/volumetric_softbody
build=.build/volumetric-softbody
out=${2:-$build/$mode}
mkdir -p "$out" "$build"
swift build --disable-sandbox -c release --cache-path .build/swiftpm-cache \
  -Xswiftc -module-cache-path -Xswiftc .build/module-cache
bin=.build/release
swiftc -O -module-cache-path .build/module-cache -I "$bin/Modules" -I "$bin/FastCollisionCore.build" \
  "$here/main.swift" "$here/Score.swift" Sources/fcd-bench/Oracle.swift \
  "$bin"/FastCollision.build/*.o "$bin"/FastCollisionCore.build/src/*.o -lc++ -o "$build/volume"
cp -R "$bin/FastCollision_FastCollision.bundle" "$build/"
python3 "$here/scenes.py" "$build/fixtures"
"$build/volume" "$mode" "$build/fixtures" "$out" 2>&1 | tee "$out/driver.log"
python3 "$here/verify.py" "$mode" "$out" --write-summary
