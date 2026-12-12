# Independent CUDA environments

This is a baseline for [#151](https://github.com/LuckyIYI/fast-collision-detection/issues/151).
It measures one lockstep batch of collision queries across independent worlds with
one detector per world. By default each detector owns a copy of the same rest
topology. The optional shared modes reuse immutable ST-kNN tables. Positions,
counters, temporal state and output arrays are always disjoint.

See [moving-world dispatch scaling](scale.md) for a separate controlled comparison of direct submission and per-step graph replay.

## Reproduce

From the repository root on a dedicated GPU with the CUDA toolkit and Python 3.9+:

```sh
bash scripts/build_cuda.sh
bash bench/multi_env/run.sh > sweep.csv
python3 bench/multi_env/summarize.py sweep.csv
# One point: mode, side length in vertices, worlds, worker streams
bash bench/multi_env/run.sh hash 32 256 8
```

The runner uses the library in `.build/cuda` if present. Rebuild after changing source.
It uses CUDA device 0, so set `CUDA_VISIBLE_DEVICES` before running to select a GPU.
Each point runs in a fresh process. The default sweep uses 1, 4, 16, 64 and 256 worlds,
each with one or up to eight worker streams. The single-point interface accepts
grid sides 16–128, 1–4096 worlds and 1–worlds workers, subject to available memory.
The largest default point used about 7.5 GiB beyond the context here.

Modes match the Suite v3 settings for STNC-Hash (`hash` stride 2, `fast` stride 6),
STNC-Meshlet (`meshlet` default), BVH8 (`bvh` exact, `amort` stride 2) and
`grid` (grid-hash). No solver or external baseline is included.

## CUDA memory comparison

Rebuild the library first. Run each of these in a fresh process on the same idle GPU.
The default sweep and its CSV validator still use the original six modes.

```sh
bash scripts/build_cuda.sh
bash bench/multi_env/run.sh hash        64 1024 8
bash bench/multi_env/run.sh hash-shared 64 1024 8
bash bench/multi_env/run.sh fast        64 1024 8
bash bench/multi_env/run.sh fast-shared 64 1024 8
```

For a given preset, compare `created_mib` and `peak_sampled_mib` with the same
worker count. The shared modes create the first ST-kNN detector normally and
call `fcd_cuda_clone` for the rest. Each clone starts with cold history and the
same configuration, including fast budget. It shares the host rest mesh, device
faces, edges, adjacency and any Morton permutations. Each world still has its
own Morton position scratch, hash, temporal caches and stream submissions.
The source must be idle, outside graph capture, with its device current.
The source may be destroyed before the clones. Finish a world's GPU work and
graph replays before destroying that world.

All CUDA modes defer standalone host staging and pair buffers until the first
synchronous `fcd_detect`. That call can now report allocation failure even if
creation succeeded. A failed allocation can be retried. The stream path never
needs these buffers. To measure this change separately, compare the ordinary
(non-shared) mode against the same mode from a separate pre-change build.

## Historical results at 256 worlds (before lazy staging and sharing)

[Raw sweep](results.csv) on NVIDIA RTX PRO 6000 Blackwell Server Edition,
CUDA 12.8.93, driver 580.159.04, detector revision `8a827e4`.
Time is per batch. Throughput and device memory use eight workers.

| Vertices | Mode | 1 stream (ms) | 8 streams (ms) | Speedup | World steps/s | MiB/world |
|---:|:---|---:|---:|---:|---:|---:|
| 2,048 | hash | 10.470 | 2.072 | 5.05× | 123,546 | 3.84 |
| 2,048 | fast | 9.690 | 2.113 | 4.58× | 121,135 | 3.84 |
| 2,048 | meshlet | 14.649 | 2.378 | 6.16× | 107,650 | 6.02 |
| 2,048 | bvh | 17.671 | 3.053 | 5.79× | 83,864 | 3.84 |
| 2,048 | amort | 12.049 | 2.244 | 5.37× | 114,079 | 4.45 |
| 2,048 | grid | 37.689 | 7.025 | 5.37× | 36,442 | 7.23 |
| 8,192 | hash | 11.433 | 3.251 | 3.52× | 78,737 | 12.66 |
| 8,192 | fast | 10.270 | 2.866 | 3.58× | 89,308 | 12.66 |
| 8,192 | meshlet | 15.504 | 2.815 | 5.51× | 90,942 | 18.36 |
| 8,192 | bvh | 19.961 | 4.538 | 4.40× | 56,414 | 12.66 |
| 8,192 | amort | 12.770 | 2.978 | 4.29× | 85,965 | 15.14 |
| 8,192 | grid | 56.741 | 13.784 | 4.12× | 18,573 | 29.73 |

With 2,048 vertices, hash reaches 123.5k world steps/s on eight streams.
At 8,192 vertices, meshlet reaches 90.9k, close to fast at 89.3k, but uses
5.7 MiB more per world. The equal memory totals for hash and exact BVH8
reflect the engine allocating both backends at creation in this revision.
These measurements establish a multi-stream baseline for testing shared
topology or batched kernels. They do not isolate a hardware bottleneck.

## Measurement boundaries

- **Input.** Two-layer shear from [the shared generator](../scenes.hpp), with
  fixed spacing 0.6/63 m, gap 4.5 mm and radius 7.5 mm. Side lengths 32 and 64
  give 2,048 and 8,192 vertices. World i starts at step i modulo 8. All worlds
  advance without wrapping. Compare worker counts at fixed world count, since
  the phase mix changes below eight worlds.
- **Timing.** Each of five rollouts resets all detectors, warms up six steps
  and times 24 steps, including amortized skips. Every step uploads positions
  before the start event. Workers wait on that event, then the host enqueues
  `fcd_cuda_encode_detect` round-robin. The stop event waits for all workers.
  The interval includes synchronization on the GPU and any idle gaps during
  host submission. Creation, uploads and readback are outside the interval.
  The CSV reports min/median/max of the five mean step times. Throughput is
  1,000 × worlds / median batch ms.
- **Memory.** `created_mib` is the drop in device-wide free memory after stream
  and detector creation relative to a fresh CUDA context. `peak_sampled_mib`
  uses the largest drop sampled there, after allocating caller buffers, and
  after every synchronized step including warmup. It includes code loaded on
  demand, allocator rounding and graph state. It can miss temporary allocations
  between samples. Small batches are particularly sensitive to rounding.
- **Sanity checks.** The runner verifies launch/skip status on every step
  and rejects empty or over-capacity counters for any timed world. Counts
  average over all timed world steps, including lists held on skipped steps.
  Counts do not measure recall. Use the frozen Suite v3 scoreboard for quality.
