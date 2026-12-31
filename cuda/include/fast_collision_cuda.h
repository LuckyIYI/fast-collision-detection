#ifndef FAST_COLLISION_CUDA_H
#define FAST_COLLISION_CUDA_H

#include <stddef.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

#include "fast_collision.h"

#ifdef __cplusplus
extern "C" {
#endif

// Create an independent, cold ST-kNN world on the source's current CUDA device.
// Copies the configuration (including fast budget), shares only immutable mesh
// and topology tables. Either detector may be reset, switched or destroyed first.
// Call at setup outside capture, with the source idle. Returns NULL on failure,
// including a different current device or a source not using ST-kNN.
// As with fcd_create, keep the detector alive through its own graph replays.
FcdDetector* fcd_cuda_clone(const FcdDetector* source);

// Zero-copy GPU-resident detection encoded directly into a caller-provided CUDA stream
// (100% CUDA Graph capturable, zero host copies, zero host synchronization).
//
// All pointer arguments except `det` and `stream` MUST be CUDA device pointers:
//   d_positions : const float[vertex_count * 3]
//   d_vt_v/f    : uint32_t[max_vt]  (max_vt / max_ee from fcd_get_pair_capacity, or your overrides)
//   d_ee_0/1    : uint32_t[max_ee]
//   d_counters  : uint32_t[2]  (d_counters[0] = vt_count, d_counters[1] = ee_count)
//
// `override_max_vt` / `override_max_ee` == 0 uses the detector's configured capacities.
// `query_radius` <= 0 uses the detector's configured query_radius.
//
// CUDA Graph capture note: host-side temporal scheduling (ping-pong buffers and stride phase)
// is frozen at capture time. For multi-step amortized BVH8 replay (including
// `fcd_set_bvh_high_recall`), warm step 0 outside capture and record a full `2 * bvh_stride`
// step cycle so ping-pong history buffers alternate across replays.
//
// Returns:
//   1  if GPU kernels were enqueued into `stream`
//   0  if this step was skipped (amortized BVH8 stride; pair buffers & counters stay valid)
//      Changing any output pointer or increasing output capacity forces a search.
//  <0  on invalid arguments or CUDA launch error.
int32_t fcd_cuda_encode_detect(
    FcdDetector* det,
    const float* d_positions,
    float query_radius,
    uint32_t* d_vt_v,
    uint32_t* d_vt_f,
    uint32_t* d_ee_0,
    uint32_t* d_ee_1,
    uint32_t* d_counters,
    uint32_t override_max_vt,
    uint32_t override_max_ee,
    cudaStream_t stream
);

// Zero-copy GPU-resident directed VT-only detection across `world_count` worlds
// encoded directly into a caller-provided CUDA stream (single-step CUDA Graph capturable,
// zero host copies, zero host synchronization).
//
// All pointer arguments except `det` and `stream` MUST be CUDA device pointers:
//   d_target_xyz    : const float[world_count * target_vertex_count * 3]
//   d_query_xyz     : const float[world_count * query_count * 3]
//   d_active_queries: optional const uint8_t[world_count * query_count] mask
//                     (NULL = all queries active; non-zero byte = active query).
//                     Enables upstream coarse-AABB/patch culling before traversal.
//   d_vt_q / d_vt_f : uint32_t[max_vt] (flat world-strided indices:
//                     q_global = w * query_count + q_local,
//                     f_global = w * face_count + f_local)
//   d_counters      : uint32_t[2] (d_counters[0] = uncapped total VT pairs, d_counters[1] = 0)
//
// `override_max_vt` == 0 uses the detector's configured VT capacity.
// `query_radius` <= 0 uses the detector's configured query_radius.
//
// Returns 1 if GPU kernels were enqueued into `stream`, <0 on invalid arguments or error.
int32_t fcd_cuda_encode_directed_vt(
    FcdDetector* det,
    const float* d_target_xyz,
    const float* d_query_xyz,
    const uint8_t* d_active_queries,
    float query_radius,
    uint32_t* d_vt_q,
    uint32_t* d_vt_f,
    uint32_t* d_counters,
    uint32_t override_max_vt,
    cudaStream_t stream
);

// Zero-copy GPU-resident directed VT nearest-face (Top-1) query across `world_count`
// worlds encoded directly into a caller-provided CUDA stream (single-step CUDA Graph
// capturable, zero host copies, zero host synchronization, no atomic output compaction).
//
// Supported on handles created with `fcd_create_directed_vt` (`FCD_BACKEND_BVH8` or
// `FCD_BACKEND_MESHLET_KNN`). Every element of `d_nearest_face` is deterministically
// written every call:
//   d_nearest_face  : int32_t[world_count * query_count]
//                     Local target face index in [0, face_count - 1], or -1 on miss/inactive.
//   d_nearest_dist2 : optional float[world_count * query_count] (may be NULL).
//                     Squared distance to `d_nearest_face`, or `query_radius^2` on miss/inactive.
//
// Backend guarantees:
//   - FCD_BACKEND_BVH8        : exact nearest face within `query_radius`; -1 guarantees no
//                               target face lies within `query_radius`.
//   - FCD_BACKEND_MESHLET_KNN : returns the closest candidate found (approximate during
//                               CFL-gated temporal reuse; e.g., an isolated probe entering
//                               from outside the discovery band without triggering a refresh
//                               can have no cached seed, so -1 does not prove the radius is
//                               empty). Note: Meshlet still uses global atomicExch for its
//                               per-world CFL discovery flag.
//
// Returns 1 if GPU kernels were enqueued into `stream`, <0 on invalid arguments or error.
int32_t fcd_cuda_encode_directed_vt_nearest(
    FcdDetector* det,
    const float* d_target_xyz,
    const float* d_query_xyz,
    const uint8_t* d_active_queries,
    float query_radius,
    int32_t* d_nearest_face,
    float* d_nearest_dist2,
    cudaStream_t stream
);

// Query the active CUDA device name (returns 0 on success, -1 on failure).
int32_t fcd_cuda_device_name(char* out_name, size_t max_len);

// Select the CUDA device used by subsequent fcd_create calls (returns 0 on success).
int32_t fcd_cuda_set_device(int32_t device_id);

#ifdef __cplusplus
}
#endif

#endif // FAST_COLLISION_CUDA_H
