#ifndef FAST_COLLISION_H
#define FAST_COLLISION_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FcdDetector FcdDetector;

typedef enum FcdBackend {
    FCD_BACKEND_ST_KNN    = 0, // Spatio-Temporal k-NN (Graph-JFA + lossy rotating hash sampler)
    FCD_BACKEND_BVH8      = 1, // 8-wide conservative FP16 Newton-style GPU BVH8
    FCD_BACKEND_GRID_HASH = 2, // Counting-sort uniform-grid spatial hash (exact baseline)
    FCD_BACKEND_MESHLET_KNN = 3, // Meshlet Top-K discovery + temporal re-verification
    FCD_BACKEND_SIGNED_TRANSPORT = 4 // Current-pose Top-4 on FastCollisionCPU or FastCollisionC
} FcdBackend;

typedef struct FcdConfig {
    FcdBackend backend;
    float query_radius;
    uint32_t max_vt_pairs;   // 0 = auto (vertex_count * K); query the result with fcd_get_pair_capacity
    uint32_t max_ee_pairs;   // 0 = auto (edge_count * K); K = 4, or min(16, 4 * bvh_stride) when bvh_stride > 1 (grid-hash stops at this cap)
    uint32_t hash_stride;    // ST-kNN spatial discovery stride (default 2, 1 = every step, 0 = disabled)
    uint32_t bvh_stride;     // BVH8: refit+query every N steps (default 1 = exact every step; 2 = amortized, keeps 4*N nearest per query)
    uint32_t meshlet_high_recall; // Meshlet-kNN: 0 = fast default, 1 = high recall, 2 = CUDA opt-in direct EE spatial discovery
} FcdConfig;

typedef struct FcdDetectStats {
    uint32_t vt_count;
    uint32_t ee_count;
    double gpu_ms; // 0 when the selected backend does no GPU work
} FcdDetectStats;

// Fill a default configuration for the chosen backend.
void fcd_default_config(FcdBackend backend, float query_radius, FcdConfig* out_config);

// Create a collision detector from triangle mesh topology + rest positions.
// FastCollisionCPU accepts only SIGNED_TRANSPORT. FastCollisionC supports it alongside the other backends.
// FastCollisionCUDA returns NULL for SIGNED_TRANSPORT and other unsupported backends.
// rest_positions: float[vertex_count * 3] (x, y, z)
// faces:          uint32_t[face_count * 3] (v0, v1, v2), each index < vertex_count
// Returns NULL on failure (e.g., no GPU device) and on invalid input: a NULL rest_positions
// or faces, a zero vertex_count or face_count, a face index >= vertex_count, or a rest
// position that is NaN or infinite.
FcdDetector* fcd_create(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const FcdConfig* config
);

// Create a directed point-set -> triangle-mesh (VT-only) detector shared across
// `world_count` homogeneous environments (world_count >= 1).
//
// Static topology (faces, BVH8 / meshlet tables, spatially sorted query order) is built
// once from the rest pose and shared read-only across all worlds. No edge tree or
// self-contact buffers are allocated. Currently implemented on CUDA for FCD_BACKEND_BVH8
// and FCD_BACKEND_MESHLET_KNN; returns NULL on unsupported backends, invalid inputs,
// index overflow (world_count * query_count or world_count * face_count > UINT32_MAX),
// or platforms without directed-VT support.
//
// rest_target_xyz: float[target_vertex_count * 3]
// faces:           uint32_t[face_count * 3], each index < target_vertex_count
// rest_query_xyz:  float[query_count * 3]
FcdDetector* fcd_create_directed_vt(
    const float* rest_target_xyz,
    uint32_t target_vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const float* rest_query_xyz,
    uint32_t query_count,
    uint32_t world_count,
    const FcdConfig* config
);

void fcd_destroy(FcdDetector* det);

// Switch backend at runtime without rebuilding mesh topology.
// A single-backend library retains its only backend.
// On CUDA an unsupported selection makes detection fail until a supported backend is selected.
// On Metal, failure to prepare Signed Transport is reported by detection. The caller can switch back.
void fcd_set_backend(FcdDetector* det, FcdBackend backend);

// Toggle ST-kNN Tier-3 fast propagation budget (0 = standard Tier-2 budget, non-zero = fast Tier-3 budget).
void fcd_set_fast_budget(FcdDetector* det, int enabled);

// Toggle BVH8 Tier-2 high-recall amortized mode for bvh_stride > 1 (0 = default Tier-3 midpoint
// amortization; non-zero = full-window lookahead extrapolation + GPU 0.25r prediction-error CFL refresh).
void fcd_set_bvh_high_recall(FcdDetector* det, int enabled);

// Reset temporal candidate caches (call on simulation reset / teleport).
void fcd_reset(FcdDetector* det);

// Set optional per-query and per-face exclusion group IDs on a directed-VT detector.
// When set, candidate pairs (q, f) with query_group_ids[q] == face_group_ids[f] are
// skipped before Top-K / nearest-face insertion (e.g., querying a concatenated multi-object
// scene mesh while excluding self-object triangles). Pass NULL for both pointers to clear
// the filter. Both arrays are copied to device memory, shared read-only across all worlds,
// and temporal candidate caches are reset.
//
// Budget note: exclusion groups filter same-group triangles only; they do not reserve
// per-target quotas. Top-1 returns the single closest external face and Top-K shares its
// K slots across all external groups (so one nearby external object can fill all K slots).
//
// CUDA Graph lifetime: once allocated on the first non-NULL call, the internal group
// buffers keep stable device addresses until fcd_destroy (in-place updates and (NULL, NULL)
// clears never cause use-after-free on replay). Updates synchronize before returning so
// subsequent launches on nonblocking caller streams observe the new state immediately.
// However, enabling groups after capturing a graph while filtering was disabled requires
// recapturing the graph.
//
// Returns 0 on success, non-zero on invalid arguments or unsupported detector type.
int32_t fcd_set_directed_groups(
    FcdDetector* det,
    const uint32_t* query_group_ids,
    const uint32_t* face_group_ids
);

// Pair capacity: the most VT / EE pairs fcd_detect will write (and the length
// the output arrays must have). Fixed at fcd_create and the same for every
// backend, so fcd_set_backend is safe. Size output arrays from this rather
// than recomputing the auto formula above.
void fcd_get_pair_capacity(const FcdDetector* det, uint32_t* out_max_vt, uint32_t* out_max_ee);

// Pairs the most recent fcd_detect found, before clamping to the output capacity.
// FcdDetectStats counts never exceed the capacity, so a found count above the matching
// stats count means pairs were dropped: raise max_vt_pairs / max_ee_pairs.
// Both are 0 before the first detection and after fcd_reset.
// The stream entry points (fcd_cuda_encode_detect, Metal encodeDetect) do not update them;
// their caller-owned counters already hold the uncapped totals.
void fcd_get_found_counts(const FcdDetector* det, uint32_t* out_found_vt, uint32_t* out_found_ee);

// Query mesh edge count and edge vertex index array (uint32_t[edge_count * 2]).
uint32_t fcd_edge_count(const FcdDetector* det);
void fcd_get_edges(const FcdDetector* det, uint32_t* out_edges);

// Run broad-phase + exact distance-filtered self-collision detection for the current frame.
// positions:    float[vertex_count * 3]
// query_radius: > 0 overrides config.query_radius for this step
// out_vt_v/f:   optional output arrays of length >= max_vt from fcd_get_pair_capacity (may be NULL to query counts/timing only)
// out_ee_0/1:   optional output arrays of length >= max_ee from fcd_get_pair_capacity
// Returns 0 on success, non-zero for invalid arguments or a detection failure.
// CUDA allocates host staging and device output buffers at the first fcd_detect.
// A large pair capacity may therefore fit at creation but fail here. A staging
// allocation failure leaves the detector usable for retry or device-only encode.
// A NaN, infinite or far-flung position (a solver blow-up) is not an error: the call returns,
// and which pairs involving that vertex are reported is unspecified.
int32_t fcd_detect(
    FcdDetector* det,
    const float* positions,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    FcdDetectStats* out_stats
);

// Run directed point-set -> triangle-mesh VT detection across all `world_count` worlds.
// target_xyz:   float[world_count * target_vertex_count * 3]
// query_xyz:    float[world_count * query_count * 3]
// query_radius: > 0 overrides config.query_radius for this step
// out_vt_q/f:   optional output arrays of length >= max_vt from fcd_get_pair_capacity;
//               entries hold world-strided flat indices:
//                 q_global = w * query_count + q_local,
//                 f_global = w * face_count + f_local.
// Returns 0 on success, non-zero on invalid arguments or failure.
int32_t fcd_detect_directed_vt(
    FcdDetector* det,
    const float* target_xyz,
    const float* query_xyz,
    float query_radius,
    uint32_t* out_vt_q,
    uint32_t* out_vt_f,
    FcdDetectStats* out_stats
);

// Retain K candidate IDs per query for Signed Transport (disabled by default).
// Each subsequent call reprojects them at the current pose. Disabling clears
// history. Returns 0 on success or a nonzero value on failure, preserving mode.
int32_t fcd_set_signed_transport_reuse(FcdDetector* det, int32_t enabled);

// Select per-owner Top-K width (4 or 8) for Signed Transport and ST-kNN.
// Updates auto-sized pair capacity when max_vt_pairs / max_ee_pairs were 0.
// Returns 0 on success or a nonzero value on unsupported K or backend.
int32_t fcd_set_top_k(FcdDetector* det, int32_t top_k);

// Select ST-kNN spatial discovery source on supported GPU libraries:
//   0 = hash (default)
//   1 = signed-transport (Fast scheduled discovery, full K slots per owner)
//   2 = signed-transport-exact (Exact current-pose Top-K seeded by STNC)
// Returns 0 on success or a nonzero value on unsupported mode or backend.
int32_t fcd_set_st_signed_discovery(FcdDetector* det, int32_t mode);

#if defined(__APPLE__) || defined(FCD_CPU)
// Standalone result capacity. Includes both Top-K lists on a fast swept frame.
// Explicit configuration limits apply to both detection entry points.
void fcd_get_result_capacity(const FcdDetector* det, uint32_t* out_max_vt, uint32_t* out_max_ee);

// As fcd_detect, with caller-supplied lengths (in pairs) for the two output lists.
// Counts are clamped to these lengths even when the corresponding pointers are NULL.
int32_t fcd_detect_sized(
    FcdDetector* det,
    const float* positions,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    uint32_t vt_capacity,
    uint32_t ee_capacity,
    FcdDetectStats* out_stats
);
#endif

#ifdef __cplusplus
}
#endif

#endif // FAST_COLLISION_H
