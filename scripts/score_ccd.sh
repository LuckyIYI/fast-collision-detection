#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
swift build -c release --product fcd-ccd-bench
.build/release/fcd-ccd-bench "$@"
