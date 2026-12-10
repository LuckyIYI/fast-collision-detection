#!/usr/bin/env bash
# Records real per-query Top-K candidate streams (TKS1 files) from Suite v3 st-knn (VT, EE) and
# meshlet-knn runs, for the issue #97 Top-K scaling benchmark.
#
#   bash bench/topk/capture/capture.sh [out_dir]      # default out_dir: $TMPDIR/topk97_streams
#
# Never touches this checkout: it exports HEAD (git archive) to a scratch tree under $TMPDIR,
# applies topk_capture_hook.patch there (a recording copy of the st-knn Top-4 structs and a
# recording pass in meshlet-knn's query kernel), adds capture_driver.swift as an executable
# target that compiles the shared Sources/fcd-bench/SuiteScenes.swift via a symlink, builds with
# -DTOPK_HOOK, runs every scene, writes the streams + capture_stats.csv, and deletes the scratch tree.
#
# What is recorded, per query, in kernel visit order:
#   st-knn VT / EE   (candidate id, exact d^2) for every candidate that passes the K-independent
#                    filters (valid id, not self / not sharing a vertex, EE extent gate, local-crease
#                    gate) and before any Top-K read, at steps mid and mid+1 of each scene; r2 = qR^2.
#   meshlet Top-M    (candidate meshlet, FP16 box gap^2 as float) for every meshlet of every
#                    32-meshlet block whose SuperBox32 entry passes the radius test (the stream the
#                    32 lanes of a query meshlet score), at the first discovery step >= mid;
#                    r2 = the FP16 radius threshold. The K=4 running bound is not applied.
# Streams are deduplicated per query (first occurrence kept): the real kernels skip ids already in
# the list, so a duplicate can never change the Top-K.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
OUT_ARG="${1:-${TMPDIR:-/tmp}/topk97_streams}"
OUT="$(mkdir -p "$OUT_ARG" && cd "$OUT_ARG" && pwd)"
WT="$(mktemp -d "${TMPDIR:-/tmp}/topk_capture.XXXXXX")"
trap 'rm -rf "$WT"' EXIT

git -C "$ROOT" archive HEAD | tar -x -C "$WT"

cd "$WT"
patch -p1 --quiet < "$HERE/topk_capture_hook.patch"
mkdir -p Sources/topk-capture
cp "$HERE/capture_driver.swift" Sources/topk-capture/main.swift
ln -s ../fcd-bench/SuiteScenes.swift Sources/topk-capture/SuiteScenes.swift
python3 - <<'EOF'
p = "Package.swift"
s = open(p).read()
anchor = '        .testTarget(name: "OracleTests"'
assert anchor in s, "Package.swift layout changed"
s = s.replace(anchor, '        .executableTarget(name: "topk-capture", dependencies: ["FastCollision"], path: "Sources/topk-capture"),\n' + anchor, 1)
open(p, "w").write(s)
EOF
swift build -c release --product topk-capture -Xswiftc -DTOPK_HOOK
"$WT/.build/release/topk-capture" "$OUT"
echo "streams written to $OUT"
