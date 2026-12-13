# NVIDIA CUDA Backend (`cuda/`)

Full feature-parity CUDA C++17 port of **`st-knn`**, **`meshlet-knn`**, and **`bvh8`** (96-byte conservative FP16 `__half2` nodes, warp-level prefix-sum compaction, shared C99 ABI [`include/fast_collision.h`](../include/fast_collision.h), plus zero-copy CUDA stream / CUDA Graph integration via [`cuda/include/fast_collision_cuda.h`](../cuda/include/fast_collision_cuda.h)).

## Build & Scoreboard

```bash
# Linux (auto-detects local GPU arch, or set FCD_CUDA_ARCH=sm_89)
bash scripts/build_cuda.sh
bash scripts/score_cuda.sh                 # standalone sync C ABI (mirrors fcd-bench)
bash scripts/score_cuda.sh --device-only   # zero-copy device stream (mirrors encodeDetect)

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/build_cuda.ps1
powershell -ExecutionPolicy Bypass -File scripts/score_cuda.ps1 --device-only
```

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

### Workspace Allocation & Switching

CUDA allocates ST-kNN and BVH8 workspaces at creation for the selected backend or on the first switch to that backend. Call `fcd_set_backend` outside CUDA Graph capture. Switching can allocate and synchronize, but previously selected workspaces stay allocated until `fcd_destroy`. If the first ST-kNN or BVH8 switch fails to allocate, detection returns an error; call `fcd_set_backend` again to retry or return to the previous backend.

## Opt-in CUDA Builds for Contact-Dense Solvers

Two environment variables select separate builds for a solver that needs every in-radius pair, such as NeDO. The default build, its output directory, and its scoreboard are unchanged.

```bash
FCD_CUDA_NEDO=1 bash scripts/build_cuda.sh                       # .build/cuda-nedo
FCD_CUDA_NEDO=1 FCD_ST_KNN_SLOTS=8 bash scripts/build_cuda.sh    # .build/cuda-nedo-k8
FCD_CUDA_NEDO=1 FCD_BVH_TOP_K=4 bash scripts/build_cuda.sh       # .build/cuda-nedo-bvh4 (4, 8 or 16)
```

- `FCD_CUDA_NEDO=1` admits both directions of every edge-edge pair (the default keeps one owner per pair), compiles `bvh8` with 16 slots per query (`FCD_BVH_TOP_K=16`), and adds `cuda/src/nedo_adapter.cu`, which converts the raw pairs to the solver's vertex-face and edge-edge lists: it drops pairs in the solver's 1-ring, applies an FP64 radius test, and deduplicates the two edge directions.
- `FCD_ST_KNN_SLOTS=8` (requires `FCD_CUDA_NEDO=1`) widens the `st-knn` candidate caches from 4 to 8 slots per query. It costs about 2× the `st-knn` detector time in the closed-loop scene below.
- Metal has no 8-slot `st-knn` yet. A port touches the shader-local slot count and caches in `StKnn.metal` (VT history, reverse hints, short and long EE caches, warm starts, scatter and compaction), the capacity and ping-pong allocation in `FastCollisionEngine.swift`, and the pipeline cache key in `CollisionPipelines.swift`.

`python/bench_nedo_closed_loop.py` runs NeDO's two-layers cloth scene with FastCollision as its detector and counts cloth self-crossings per run (setup steps are in its docstring). With 4 slots per query both `st-knn` and exact `bvh8` cross in nearly every run, with 8 slots `st-knn` crosses in 5 of 60 runs, and `bvh8` with 16 slots and NeDO's own grid stay crossing-free in 60 of 60 (NVIDIA H100).

## Related Benchmarks & Specialized CUDA Modes

- Multi-environment CUDA benchmark: [`bench/multi_env/`](../bench/multi_env/)
- Split self/external contact searches: [`docs/split.md`](split.md)
- Directed point-to-surface batching (`W` worlds): [`docs/directed_vt.md`](directed_vt.md)
- Indexed 1D segments & temporal rod queries: [`docs/segments.md`](segments.md)
