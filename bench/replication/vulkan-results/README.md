# Vulkan exact BVH8 runs of Suite v3

These logs accompany [#161](https://github.com/LuckyIYI/fast-collision-detection/issues/161).
The Vulkan backend has its own harness, two exact BVH8 configurations and a
different timing path from the Metal and CUDA groups in [results](../results),
so `summarize.py` does not read this folder. Each subfolder holds the JSON and
the full output of three runs from a clean checkout of
`85b612a9297ec6c8bf7c4688f48cd4074d34f036`. From the repository root:

```sh
device=Intel    # or NVIDIA: any part of the device name
mkdir -p "../vulkan-$device"
for i in 1 2 3; do
    bash scripts/score_vulkan.sh --device "$device" --json "../vulkan-$device/v$i.json" \
        > "../vulkan-$device/v$i.log" 2>&1 || exit 1
done
```

## Timing boundary

Each scene and configuration replays its trajectory from one reusable command
buffer, with positions already on the GPU, and timestamps the interval from
the end of step five to the end of the last step. After six warm-up replays
the harness takes three samples of five replays each, divides each by its
number of timed steps and keeps the median. Submission, upload and the
separate quality readback fall outside the interval. A run's total is the sum
of the 13 per-scene values. This is not the Metal or the CUDA device-only
timing path, so compare these totals only with other Vulkan runs.

## Results

The table gives the median and range of the suite total and the mean recall
over three runs.

| Logs | Device and driver | Configuration | Sum GPU ms | Min–max | VT crit % | EE crit % | VT Top-4 % | EE Top-4 % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [RTX 5090 Laptop](rtx5090-laptop) | NVIDIA GeForce RTX 5090 Laptop GPU, driver 580.178.04 | bvh8-vulkan (fp32) | 1.853 | 1.838–1.856 | 99.9998 | 99.9961 | 99.9999 | 99.9968 |
|  |  | bvh8-vulkan (fp16) | 2.668 | 2.660–2.681 | 99.9998 | 99.9961 | 99.9999 | 99.9968 |
| [Intel ARL](intel-arl) | Intel Graphics (ARL), integrated in a Core Ultra 9 275HX, Mesa 25.2.8 | bvh8-vulkan (fp32) | 17.877 | 17.830–18.018 | 99.9998 | 99.9957 | 99.9999 | 99.9962 |
|  |  | bvh8-vulkan (fp16) | 31.876 | 31.837–31.887 | 99.9998 | 99.9957 | 99.9999 | 99.9963 |

- Both configurations run on both devices. All 12 summary rows are `PASS`,
  invalid is 0 in all 156 scene/mode observations, and recall and bloat repeat
  exactly from run to run on each device. Worst per-scene bloat is 0.68×
  (Coarse X-Crossing).
- `fp16` takes 1.44× the `fp32` suite time on the NVIDIA GPU and 1.78× on the
  Intel GPU.
- Both devices are in one laptop running Ubuntu 24.04.5 LTS, on AC power in
  the performance profile. The CPU was at least 99% idle before each run.
  The build used GCC 13.3.0, CMake 3.28.3 and `glslc` from shaderc
  v2026.5-rc1.
