# Replicating Suite v3

This snapshot accompanies [#161](https://github.com/LuckyIYI/fast-collision-detection/issues/161).
It measures the eight native configurations at **one common detector revision**.
The M5 and Tesla T4 reference table in the paper is a historical comparison.
Keep these new results separate, particularly for the updated fast preset.

Vulkan exact BVH8 runs at the same revision come from a different harness
and timing path. They are kept apart in [vulkan-results](vulkan-results/README.md).

## Protocol

Measure a clean checkout of `85b612a9297ec6c8bf7c4688f48cd4074d34f036` using
the default four-slot STNC configuration. Record the compiler, OS, GPU, driver,
timing path and revision with each group. Use a fresh directory per device.
The following examples write outside the checkout.

```sh
# Metal
mkdir -p ../m5
swift build -c release
for i in 1 2 3 4 5 6; do
    .build/release/fcd-bench --json "../m5/m$i.json" || exit 1
done

# CUDA, device-only timing
mkdir -p ../rtx
bash scripts/build_cuda.sh
for i in 1 2 3 4 5 6; do
    .build/cuda/fcd-bench-cuda --device-only --json "../rtx/c$i.json" || exit 1
done
```

With this PR's analysis code, run the following from the repository root
using Python 3.9 or later. Each argument requests a separate device summary.

```sh
python3 bench/replication/test_summary.py
python3 bench/replication/summarize.py ../m5 ../rtx
# Without arguments the script reads the bundled runs.
python3 bench/replication/summarize.py
```

The validator requires at least three logs per device, all 13 distinct
scenes and all eight configurations per scene. It checks for malformed
pairs, per-scene bloat above 2.5, missing results, non-finite values and
inconsistent summaries. CUDA writes four decimals, so the sum check
allows for independent rounding in each row. The logs omit commit and timing
mode. Check these manually before grouping files. Keep raw logs even if a
run fails validation.

## Reading the [results](summary.md)

- The frozen harness sums per-scene GPU times after omitting the first five
  steps of each scene. Metal uses per-detect GPU times. CUDA device-only
  uses resident position buffers and a timed stream interval. The reported
  ratios compare modes within one device and run.
- Times are medians of the complete suite totals with ranges across runs.
  The relative time is the median of the paired BVH8 / method ratios.
  Recall is the mean of the harness's per-run averages. Each scene receives
  equal weight regardless of how many contacts it contains.
- The snapshot includes two batches of three complete runs on each platform.
  The first M5 batch was more variable, so both batches are included.
  Small differences in time should be interpreted in light of the range.
- The M4 Pro group is an independent replication with one batch of three runs.
  Ordinary desktop applications were open during the runs, at a few percent
  CPU each, so treat its ranges as an upper bound on an idle machine.
- The M2 Max group is an independent replication with one batch of three runs
  on AC power. The CPU was 91–95% idle before each run. In the three Metal
  groups, the recall columns of `bvh8 (amort, s=2)` and the VT columns of
  `meshlet-knn` repeat exactly from run to run and agree between the M5 and
  M4 Pro. The M2 Max values differ from those in three scenes each, by at
  most 0.003 points.
- The M5 Pro, RTX 5090, and H20 groups are independent three-run replications
  from a clean checkout of `85b612a9297ec6c8bf7c4688f48cd4074d34f036`. The
  M5 Pro runs were collected on AC power (low-power mode off) with no other
  GPU workloads running (run 1 shows higher variance on `st-knn (hash s=2)`).
  The RTX 5090 and H20 runs were collected in Linux containers with no other
  workload on the GPU using `scripts/build_cuda.sh`
  (`FCD_CUDA_ARCH=sm_120` and `sm_90`, respectively) and
  `fcd-bench-cuda --device-only --json`.
- The RTX 5090 Laptop group is an independent replication with one batch of
  three runs on AC power in the performance profile. `nvidia-smi` reports a
  95 W default and 175 W maximum power limit for this GPU. The CPU was at
  least 99% idle before each run.
- The RTX 3090 and V100 groups are independent three-run replications
  from a clean checkout of `85b612a9297ec6c8bf7c4688f48cd4074d34f036`, built
  with `scripts/build_cuda.sh` (`FCD_CUDA_ARCH=sm_86` and `sm_70`) and run
  with `fcd-bench-cuda --device-only --json`. Both GPUs are in one Linux host
  (no container) at their default power limits. The six runs alternated
  between the two GPUs, one at a time, and each GPU was idle before every
  run. No porting fixes were needed.
- The M3 group contains three consecutive Metal runs at the pinned revision
  using `bash scripts/score.sh --json` on AC power with low-power mode off.
  Orca desktop was open. The benchmark process check passed before each run.
- The Tesla T4 group is an independent three-run replication from the
  pinned revision (`git archive` of `85b612a9297ec6c8bf7c4688f48cd4074d34f036`),
  built with `scripts/build_cuda.sh` (architecture from `nvidia-smi`, `sm_75`)
  and run with `fcd-bench-cuda --device-only --json`. The host was a rented
  single-T4 Linux container (Ubuntu 22.04, driver 580.178.04, CUDA 12.4.1,
  GCC 11.4) at the default 70 W limit. The runs were consecutive, and the GPU
  was idle with no other compute process before each one. No porting fixes
  were needed. The paper's T4 reference column comes from an earlier revision.
- The H100 group is an independent three-run replication from the pinned
  revision (`git archive` of `85b612a9297ec6c8bf7c4688f48cd4074d34f036`),
  built with `scripts/build_cuda.sh` (architecture from `nvidia-smi`, `sm_90`)
  and run with `fcd-bench-cuda --device-only --json`. It ran in a single-GPU
  Linux container (Ubuntu 22.04, driver 580.126.16, CUDA 13.1.115) at a 650 W
  limit. The GPU was idle before the build and the runs were consecutive.
  No porting fixes were needed.
- The H200 group is an independent three-run replication from a clean checkout
  of `85b612a9297ec6c8bf7c4688f48cd4074d34f036`, built with
  `scripts/build_cuda.sh` (architecture from `nvidia-smi`, `sm_90`) and run
  with `fcd-bench-cuda --device-only --json` in a Linux virtual machine without
  a container, at the default 700 W limit. The runs were consecutive and no
  other process used the GPU, but unrelated jobs kept the 16 virtual CPUs busy
  (load average about 40). In 14 of the 104 scene rows, one run took more than
  1.2 times the median, by up to 2.5 times. Treat the ranges as an upper bound
  on an idle machine. No porting fixes were needed.
- The BVH8 mode called `exact` performs a full traversal at every step.
  The displayed 100.0% hides small disagreements with the CPU reference.
  On 32K Two-Layer Shear, for example, the first M5 run has 99.9856% critical
  EE recall. Invalid counts measure malformed output, independently of
  missed reference slots.

| Logs | Hardware and software | Timing |
|---|---|---|
| [M5](results/m5) | Apple M5, macOS 26.7.1, Swift 6.3.3 | Release Metal |
| [RTX](results/rtx) | NVIDIA RTX PRO 6000 Blackwell Server Edition, Linux, CUDA 12.8.93, driver 580.159.04 | CUDA device-only, sm_120 |
| [M4 Pro](results/m4pro) | Apple M4 Pro (14 CPU / 20 GPU cores), macOS 27.2, Swift 6.4.2 | Release Metal |
| [M2 Max](results/m2max) | Apple M2 Max (12 CPU / 38 GPU cores), macOS 27.2.1, Swift 6.4.2 | Release Metal |
| [M5 Pro](results/m5pro) | Apple M5 Pro (18 CPU / 20 GPU cores, 64 GB), macOS 26.5, Swift 6.3.3 | Release Metal |
| [RTX 5090](results/rtx5090) | NVIDIA GeForce RTX 5090 (32 GB, 575 W), Linux (Ubuntu 24.04.2 LTS container), CUDA 12.9.86, driver 570.153.02 | CUDA device-only, sm_120 |
| [RTX 5090 Laptop](results/rtx5090-laptop) | NVIDIA GeForce RTX 5090 Laptop GPU (24 GB), Linux (Ubuntu 24.04.5 LTS), CUDA 12.9.86, driver 580.178.04 | CUDA device-only, sm_120 |
| [H20](results/h20) | NVIDIA H20 (96 GB, 500 W), Linux (Ubuntu 24.04.2 LTS container), CUDA 12.9.86, driver 535.183.06 | CUDA device-only, sm_90 |
| [RTX 3090](results/rtx3090) | NVIDIA GeForce RTX 3090 (24 GB, 350 W), Linux (Ubuntu 22.04.5 LTS), CUDA 12.0.140, driver 580.196.07 | CUDA device-only, sm_86 |
| [V100](results/v100) | NVIDIA Tesla V100-DGXS-32GB (32 GB, 300 W), Linux (Ubuntu 22.04.5 LTS), CUDA 12.0.140, driver 580.196.07 | CUDA device-only, sm_70 |
| [M3](results/m3) | Apple M3 (8 CPU / 10 GPU cores, 24 GB), macOS 27.2, Swift 6.2.3 | Release Metal |
| [H100](results/h100) | NVIDIA H100 (80 GB HBM3, 650 W), Linux (Ubuntu 22.04 container), CUDA 13.1.115, driver 580.126.16 | CUDA device-only, sm_90 |
| [H200](results/h200) | NVIDIA H200 (141 GB HBM3e, 700 W), Linux (Ubuntu 24.04.4 LTS), CUDA 13.0.88, driver 580.159.04 | CUDA device-only, sm_90 |
