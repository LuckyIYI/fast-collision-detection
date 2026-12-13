# Directed Point-to-Surface Batching (CUDA)

For probe-based contact or parallel RL rollouts querying external points against a shared target mesh across `W` independent worlds (no EE or target self-contact), use `fcd_create_directed_vt` and `fcd_cuda_encode_directed_vt` in [`cuda/include/fast_collision_cuda.h`](../cuda/include/fast_collision_cuda.h).

Both `FCD_BACKEND_BVH8` and `FCD_BACKEND_MESHLET_KNN` are supported behind the same handle:

- Static target topology (meshlets, face indices, BVH8 skeleton) is built once at setup and shared read-only across all `W` worlds.
- Per-world FP16 quantization uses world-local bounding boxes so large world spacing never degrades precision.
- An optional `d_active_queries` byte mask (`uint8_t[W * query_count]`) lets upstream coarse-AABB culling skip distant probes directly in both CFL and reuse passes. Use a coarse hysteresis band (e.g. `2r`) rather than a tight moving cutoff so probes do not flip active/inactive every substep and cancel `s=6` reuse.

## Usage

```c
#include "fast_collision_cuda.h"

FcdConfig cfg;
fcd_default_config(FCD_BACKEND_MESHLET_KNN, 0.006f, &cfg);
FcdDetector* det = fcd_create_directed_vt(
    rest_target, target_verts, faces, face_count,
    rest_queries, query_count, world_count, &cfg
);

// Zero-copy, single-step CUDA Graph capturable (d_active_queries may be NULL):
// Option A: Top-K compacted pair list (d_vt_q, d_vt_f, d_counters)
fcd_cuda_encode_directed_vt(
    det, d_target_xyz, d_query_xyz, d_active_queries,
    0.006f, d_vt_q, d_vt_f, d_counters, 0, stream
);

// Option B: Nearest-face (Top-1) direct output (no atomic output compaction; d_nearest_dist2 may be NULL):
// d_nearest_face[w * query_count + q] = local face index in [0, face_count - 1], or -1 on miss/inactive.
fcd_cuda_encode_directed_vt_nearest(
    det, d_target_xyz, d_query_xyz, d_active_queries,
    0.006f, d_nearest_face, d_nearest_dist2, stream
);
```

Use `FCD_BACKEND_BVH8` when minimal VRAM, exact nearest-face guarantees, or large per-step displacements/rapid shear dominate; use `FCD_BACKEND_MESHLET_KNN` (optionally with `d_active_queries`) for peak fine-substep throughput. On `fcd_cuda_encode_directed_vt_nearest`, `FCD_BACKEND_BVH8` searches exhaustively for the exact nearest face within `query_radius`, whereas `FCD_BACKEND_MESHLET_KNN` returns the closest candidate found and can miss an isolated probe during temporal reuse (so `-1` does not prove the radius is empty).

### Choosing Top-1 (`_nearest`) vs. Top-K (`fcd_cuda_encode_directed_vt`)

- **Top-1 (`fcd_cuda_encode_directed_vt_nearest`):** Useful for per-target external contact on smooth or convex volumetric bodies where each target mesh is queried separately and a single nearest face suffices (on a closed, consistently oriented surface with an accurate closest feature, inside/outside signs can be resolved from Top-1 via precomputed vertex/edge angle-weighted pseudonormals).
- **Top-K (`fcd_cuda_encode_directed_vt`, `K = 4/8/16`):** Prefer when a single target mesh has tight concave corners/grooves where a probe simultaneously touches multiple non-adjacent walls, or for multi-layer folded shells/cloth where Top-1 can hide secondary layers.

## Benchmark & Results

- Benchmark source: [`cuda/bench/directed_vt.cpp`](../cuda/bench/directed_vt.cpp)
- RTX PRO 6000 Blackwell results (`W = 1..1,024`): [`bench/directed_vt/results/rtx_pro_6000.md`](../bench/directed_vt/results/rtx_pro_6000.md)
