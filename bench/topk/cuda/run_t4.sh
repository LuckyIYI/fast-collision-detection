#!/usr/bin/env bash
# CUDA half of the Top-K scaling microbenchmark (issue #97): build, register/spill report,
# correctness check, occupancy, timing. Written for a T4 (sm_75), works on any sm_70+ GPU.
#
#   bench/topk/cuda/run_t4.sh [streams_dir]        # streams_dir: *.tks files (optional)
#
# Env: ARCH (sm_75), OUT (bench/topk/results/<gpu name>), ROUNDS (7), NVCC (nvcc).
# Outputs in $OUT: gpu.txt, ptxas_raw.log, ptxas.csv (registers + spills per kernel), check.log,
# occupancy.csv, samples.csv, summary.md, run.log.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ARCH="${ARCH:-sm_75}"
NVCC="${NVCC:-nvcc}"
ROUNDS="${ROUNDS:-7}"
STREAMS="${1:-}"
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')"
OUT="${OUT:-$HERE/../results/$GPU}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

echo "== $(date -u +%FT%TZ) $GPU"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit,temperature.gpu --format=csv | tee "$OUT/gpu.txt"
"$NVCC" --version | tail -2 | tee -a "$OUT/gpu.txt"

echo "== build ($ARCH, -O3, ptxas -v)"
"$NVCC" -O3 -std=c++17 -arch="$ARCH" -lineinfo -Xptxas -v -o "$OUT/topk_bench" "$HERE/topk_bench.cu" > "$OUT/ptxas_raw.log" 2>&1 \
    || { cat "$OUT/ptxas_raw.log"; exit 1; }

# One row per kernel: registers, stack frame, spill stores, spill loads (bytes per thread).
awk '
  /Compiling entry function/ { n = $0; sub(/.*entry function .\047?/, "", n); sub(/\047.*/, "", n); name = n; stack = ss = sl = 0 }
  /bytes stack frame/        { stack = $1; ss = $5; sl = $9 }
  /Used [0-9]+ registers/    { for (i = 1; i <= NF; i++) if ($i == "Used") regs = $(i + 1);
                               split(name, p, "_"); k = p[3]; sub(/^k/, "", k);
                               printf "%s,%s,%s,%s,%s,%s,%s\n", name, p[2], k, regs, stack, ss, sl }
' "$OUT/ptxas_raw.log" | sort -t, -k3,3n -k2,2 > "$OUT/ptxas.body"
{ echo "kernel,variant,k,registers,stack_bytes,spill_store_bytes,spill_load_bytes"; cat "$OUT/ptxas.body"; } > "$OUT/ptxas.csv"
rm -f "$OUT/ptxas.body"
echo "kernels with spills or stack:"
awk -F, 'NR > 1 && ($5 > 0 || $6 > 0 || $7 > 0)' "$OUT/ptxas.csv" || true
echo
echo "registers / spill-store bytes per thread (variant x K):"
awk -F, 'NR > 1 { r[$2 "," $3] = $4 "/" $6 }
  END { nv = split("null a a2 b nullw c32 c16 cw e", V, " "); nk = split("4 8 16 32 64", K, " ");
        printf "%-6s", "var"; for (j = 1; j <= nk; j++) printf " %10s", "K=" K[j]; print "";
        for (i = 1; i <= nv; i++) { printf "%-6s", V[i]; for (j = 1; j <= nk; j++) printf " %10s", r[V[i] "," K[j]]; print "" } }' "$OUT/ptxas.csv"

S=()
[ -n "$STREAMS" ] && S=(--streams "$STREAMS")

# From here on a failing step is reported and the run goes on: one rental, keep every result.
echo "== correctness"
"$OUT/topk_bench" --check ${S[@]+"${S[@]}"} --out "$OUT" | tee "$OUT/check.log" || true
grep -q "CHECK PASSED" "$OUT/check.log" || echo "!! CHECK FAILED: failing variant/K are listed above; --time excludes them per workload"

echo "== checksums (must match the Metal runner's --checksums)"
"$OUT/topk_bench" --checksums --out "$OUT" | grep -E 'Q=[0-9]+ ' | tr -s ' ' | tee "$OUT/checksums.txt" || true
# Printed by the Metal runner (TopkBench.swift --checksums) on Apple M5:
cat > "$OUT/checksums_metal.txt" <<'SUMS'
synthetic L=32 pIn=0.05 iid Q=1024 7dd3687d0786260d
synthetic L=32 pIn=0.25 iid Q=1024 c0a34a6228ef02b3
synthetic L=32 pIn=1.0 iid Q=1024 10ec477c7b1e0c74
synthetic L=128 pIn=0.05 iid Q=1024 c430cb26d87c0977
synthetic L=128 pIn=0.25 iid Q=1024 120dc9af7ff41a98
synthetic L=128 pIn=1.0 iid Q=1024 53102b797c30d339
synthetic L=512 pIn=0.05 iid Q=1024 e4b2c4d388bf9309
synthetic L=512 pIn=0.25 iid Q=1024 0a6702055f2182ee
synthetic L=512 pIn=1.0 iid Q=1024 4fd2d72c94d4fd21
synthetic L=128 pIn=1.0 desc Q=1024 e2cfc934757535c9
edge cases Q=208 946689beddf467ec
SUMS
if diff "$OUT/checksums_metal.txt" "$OUT/checksums.txt" >/dev/null; then echo "checksums match the Metal runner";
else echo "!! CHECKSUM MISMATCH with the Metal runner: synthetic streams differ"; fi

echo "== occupancy"
"$OUT/topk_bench" --occupancy --out "$OUT" | tee "$OUT/occupancy.md" || true

echo "== timing (clocks as the driver sets them; locked clocks need root: nvidia-smi -lgc)"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv
"$OUT/topk_bench" --time --rounds "$ROUNDS" ${S[@]+"${S[@]}"} --out "$OUT" || echo "!! timing reported excluded kernels (see EXCLUDED lines)"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv
echo "== done: $OUT"
