# NVIDIA CUDA Backend (`cuda/`)

Full feature-parity CUDA C++17 port of **`st-knn`**, **`meshlet-knn`**, and **`bvh8`** (96-byte conservative FP16 `__half2` nodes, warp-level prefix-sum compaction, shared C99 ABI [`include/fast_collision.h`](../include/fast_collision.h), plus zero-copy CUDA stream / CUDA Graph integration via [`cuda/include/fast_collision_cuda.h`](../cuda/include/fast_collision_cuda.h)).

## Build & Scoreboard

```bash
# Linux (auto-detects local GPU arch, or set FCD_CUDA_ARCH=sm_89)
bash scripts/build_cuda.sh
bash scripts/score_cuda.sh                 # standalone sync C ABI (mirrors fcd-bench)
bash scripts/score_cuda.sh --device-only   # zero-copy device stream (mirrors encodeDetect)
bash scripts/score_cuda.sh --device-only --meshlet-spatial # include opt-in direct EE spatial preset

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/build_cuda.ps1
powershell -ExecutionPolicy Bypass -File scripts/score_cuda.ps1 --device-only
```

`FcdConfig.meshlet_high_recall = 2` enables the CUDA Meshlet direct EE spatial
discovery preset. It is off by default, implies high recall, and uses the core
rest-midpoint ordering plus refitted 16-edge leaves and 256-edge blocks on
discovery steps. Each owner keeps up to K targets (4 or 8). Standard builds
only accept higher-ID targets. NeDO builds allow either direction on both
discovery and reuse, so the reverse owner can retain an otherwise dropped pair.
Only this preset allocates the extra edge bounds.

For a cold or temporal single-frame Top-K audit, replay the scene up to the
requested step and compare that frame against the independent CPU oracle:

```bash
bash scripts/score_cuda.sh --meshlet-spatial --audit-frame "<Suite v3 scene name>" 0
FCD_ST_KNN_SLOTS=8 bash scripts/score_cuda.sh --device-only --meshlet-spatial
```

The audit uses the compiled Meshlet width (4 or 8), even when the shared
buffers are sized for BVH8 K=16. In NeDO builds it rejects repeated directed
pairs but counts opposite directions once against the undirected oracle.
It exits nonzero on a VT/EE Top-K miss or malformed pair. The frozen
three-frame scoreboard always evaluates Top-4, even with an eight-slot build.

In the initial T4 run (sm_75, CUDA 13.5, before specializing the reuse
kernels by mode), the spatial preset reached 100% VT/EE
critical and Top-4 recall with zero invalid pairs on each of 13 Suite v3
scenes. Summed device times in ms/step were:

| Build | Spatial | BVH8 exact (s=1) |
|---|---:|---:|
| K=4 | 5.4031 | 5.5408 |
| K=8 | 7.5829 | 7.0468 |

Only K=4 beat BVH8 in this run. In a separate single-frame audit over all
380 frames, K=4 missed 0 of 14,681,134 VT slots and 1 of 37,917,559 EE slots.
K=8 missed 0 of 27,405,932 VT slots and 2 of 68,041,360 EE slots.
The K=4 EE miss occurs at the radius boundary and can be reproduced with
`--meshlet-spatial --audit-frame "8K Two-Layer Shear" 16`.

### High-recall schedule (`meshlet-knn (s=6, high)`)

`FcdConfig.meshlet_high_recall = 1` picks one of three modes on the GPU at each step:

| Mode | When | VT | EE |
|---|---|---|---|
| Full discovery | first step, every 6th step, a vertex moved more than `0.45 r` in one step or since the last full discovery, a non-finite position, or a changed radius | search | search |
| VT refresh | the summed relative motion since the last VT search exceeds `0.45 r` | search | reuse, seeded by the new VT faces |
| Reuse | otherwise | reuse, plus the faces that can fold onto a vertex within its 1-ring | reuse |

One step adds `min(2 max|u|, |max u - min u|)` to the relative motion, where `u` is the displacement of a
vertex and the second term is the diagonal of the box around all displacements. Translating the whole mesh
adds nothing. Motion that reverses still adds up.

For a real vertex, reuse probes up to eight crease faces if it has a seed or the relative motion sum is
positive. Propagation reads at most eight neighbors, but the 2.4 mm crease cutoff uses the full 1-ring,
including neighbors beyond the eighth. External-only searches skip the crease probes and locality checks.

Limits: a pair that first comes into range while the sum is at most `0.45 r` can stay unseen until the next
VT search. A VT refresh does not repeat the EE search, so an EE pair without a nearby VT pair can wait for
the next full discovery. One fast part of the mesh refreshes VT for the whole mesh.

## Zero-Copy Stream & CUDA Graph Integration

Enqueue detection directly into an existing `cudaStream_t` (CUDA Graph capturable, zero host copies/sync):

```c
#include "fast_collision_cuda.h"

int32_t ran = fcd_cuda_encode_detect(
    det, d_positions, 0.0075f,
    d_vt_v, d_vt_f, d_ee_0, d_ee_1, d_counters,
    0, 0, stream
);
```

`meshlet-knn` alternates between two sets of history buffers. Capture **two consecutive steps** in one
CUDA Graph. Each replay must start on the same parity as capture. For example, capture on even parity
after `fcd_reset` or an even number of warm-up steps. If you capture after one warm-up step, replay from
that odd parity. Run only even numbers of uncaptured steps between launches. A single-step graph would
keep reading the same history.

Keep the detector, its meshlet workspace and all captured buffers alive at their captured addresses
until the last replay completes. Serialize accesses to this history. A radius outside
`[0.67, 1.5] × builtRadius` requires a workspace rebuild, which is rejected during capture. After a
rebuild, capture a new graph before replaying.

For regular high recall, each captured step can use a different in-range radius. On every execution the
GPU compares both the radius and its square with the previous step and selects full discovery on change,
preserving history and advancing the step counter. For standard and spatial modes, keep the radius
constant from warm-up through replay to avoid recording a history reset in the graph.

### Workspace Allocation & Switching

CUDA allocates ST-kNN and BVH8 workspaces at creation for the selected backend or on the first switch to that backend. Call `fcd_set_backend` outside CUDA Graph capture. Switching can allocate and synchronize, but previously selected workspaces stay allocated until `fcd_destroy`. If the first ST-kNN or BVH8 switch fails to allocate, detection returns an error; call `fcd_set_backend` again to retry or return to the previous backend.

## Opt-in CUDA Builds for Contact-Dense Solvers

Two environment variables select separate builds for a solver that needs every in-radius pair, such as NeDO. The default build, its output directory, and its scoreboard are unchanged.

```bash
FCD_CUDA_NEDO=1 bash scripts/build_cuda.sh                       # .build/cuda-nedo
FCD_CUDA_NEDO=1 FCD_ST_KNN_SLOTS=8 bash scripts/build_cuda.sh    # .build/cuda-nedo-k8
FCD_CUDA_NEDO=1 FCD_BVH_TOP_K=4 bash scripts/build_cuda.sh       # .build/cuda-nedo-bvh4 (4, 8 or 16)
```

To test spatial discovery with the default NeDO BVH8 width of 16, build the
first two variants above and run `bash scripts/test_cuda_spatial_nedo.sh`.
It checks reverse ownership on cold and reuse steps with more than K targets,
then checks that the frame audit reports Top-4 and Top-8 respectively.

- `FCD_CUDA_NEDO=1` admits both directions of every edge-edge pair (the default keeps one owner per pair), compiles `bvh8` with 16 slots per query (`FCD_BVH_TOP_K=16`), and adds `cuda/src/nedo_adapter.cu`, which converts the raw pairs to the solver's vertex-face and edge-edge lists: it drops pairs in the solver's 1-ring, applies an FP64 radius test, and deduplicates the two edge directions.
- `FCD_ST_KNN_SLOTS=8` widens the `st-knn` (and `signed-transport`) candidate caches from 4 to 8 slots per query; it works standalone (`FCD_ST_KNN_SLOTS=8 bash scripts/build_cuda.sh`) or combined with `FCD_CUDA_NEDO=1`. It costs about 2× the `st-knn` detector time in the closed-loop scene below.
- Metal has no 8-slot `st-knn` yet. A port touches the shader-local slot count and caches in `StKnn.metal` (VT history, reverse hints, short and long EE caches, warm starts, scatter and compaction), the capacity and ping-pong allocation in `FastCollisionEngine.swift`, and the pipeline cache key in `CollisionPipelines.swift`.

`python/bench_nedo_closed_loop.py` runs NeDO's two-layers cloth scene with FastCollision as its detector and counts cloth self-crossings per run (setup steps are in its docstring). With 4 slots per query both `st-knn` and exact `bvh8` cross in nearly every run, with 8 slots `st-knn` crosses in 5 of 60 runs, and `bvh8` with 16 slots and NeDO's own grid stay crossing-free in 60 of 60 (NVIDIA H100).

## Related Benchmarks & Specialized CUDA Modes

- Multi-environment CUDA benchmark: [`bench/multi_env/`](../bench/multi_env/)
- Split self/external contact searches: [`docs/split.md`](split.md)
- Directed point-to-surface batching (`W` worlds): [`docs/directed_vt.md`](directed_vt.md)
- Indexed 1D segments & temporal rod queries: [`docs/segments.md`](segments.md)
