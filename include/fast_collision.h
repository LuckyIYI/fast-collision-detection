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
    FCD_BACKEND_MESHLET_KNN = 3 // Meshlet Top-K discovery + temporal re-verification (Metal only)
} FcdBackend;

typedef struct FcdConfig {
    FcdBackend backend;
    float query_radius;
    uint32_t max_vt_pairs;   // 0 = auto (vertex_count * K); query the result with fcd_get_pair_capacity
    uint32_t max_ee_pairs;   // 0 = auto (edge_count * K); K = 4, or min(16, 4 * bvh_stride) when bvh_stride > 1 (grid-hash stops at this cap)
    uint32_t hash_stride;    // ST-kNN: rebuild hash every N steps (default 2; 1 = every step; 0 = hash-free)
    uint32_t bvh_stride;     // BVH8: refit+query every N steps (default 1 = exact every step; 2 = amortized, keeps 4*N nearest per query)
    uint32_t meshlet_high_recall; // Meshlet-kNN: 0 = Tier 3 fast default, 1 = Tier 2 high-recall (>= 99.5% EE crit)
} FcdConfig;

typedef struct FcdDetectStats {
    uint32_t vt_count;
    uint32_t ee_count;
    double gpu_ms;
} FcdDetectStats;

// Fill a default configuration for the chosen backend.
void fcd_default_config(FcdBackend backend, float query_radius, FcdConfig* out_config);

// Create a GPU collision detector from triangle mesh topology + rest positions.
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

void fcd_destroy(FcdDetector* det);

// Switch backend at runtime without rebuilding mesh topology.
void fcd_set_backend(FcdDetector* det, FcdBackend backend);

// Toggle ST-kNN Tier-3 fast propagation budget (0 = standard Tier-2 budget, non-zero = fast Tier-3 budget).
void fcd_set_fast_budget(FcdDetector* det, int enabled);

// Reset temporal candidate caches (call on simulation reset / teleport).
void fcd_reset(FcdDetector* det);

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
// Returns 0 on success, non-zero for a NULL det or positions.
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

#ifdef __APPLE__
// Full Metal result capacity, including both Top-K lists on a fast swept frame.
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

#define FCD_STATUS_OK               0
#define FCD_STATUS_BUFFER_OVERFLOW  1
#define FCD_STATUS_ERROR           (-1)

typedef enum FcdCcdMode {
    FCD_CCD_MODE_ST_HULL   = 0, /* Full 2-level co-moving space-time hull mid-phase (default) */
    FCD_CCD_MODE_ROOT_GJK  = 1  /* Fast full-step [0, 1] co-moving GJK meshlet mid-phase */
} FcdCcdMode;

// Configure or query the CCD mid-phase / narrow-phase execution mode, and inspect
// the active meshlet-pair candidate count emitted by the most recent `fcd_detect_ccd` call.
void fcd_set_ccd_mode(FcdDetector* det, FcdCcdMode mode);
FcdCcdMode fcd_get_ccd_mode(const FcdDetector* det);
uint32_t fcd_ccd_last_active_pairs(const FcdDetector* det);

// Query or grow the internal CCD active meshlet-pair candidate queue capacity.
// Synchronous `fcd_detect_ccd` grows this queue automatically; zero-copy GPU encoder/stream
// callers can inspect `counters[2]` against `fcd_ccd_active_pair_capacity` and reserve more.
uint32_t fcd_ccd_active_pair_capacity(FcdDetector* det);
int32_t fcd_ccd_reserve_active_pairs(FcdDetector* det, uint32_t min_active_pairs);

// Run exact/conservative continuous collision detection (CCD) across linear trajectory [positions0, positions1].
// query_radius: >= 0 contact thickness / offset radius (< 0 uses config.query_radius)
// out_vt_v/f:   both non-NULL (writes up to vt_capacity pairs) or both NULL (count-only query)
// out_ee_0/1:   both non-NULL (writes up to ee_capacity pairs) or both NULL (count-only query)
// out_stats:    always receives the full, untruncated total vt_count and ee_count
// Returns:
//   FCD_STATUS_OK (0)              when all detected pairs fit within (vt_capacity, ee_capacity)
//   FCD_STATUS_BUFFER_OVERFLOW (1) when vt_count > vt_capacity || ee_count > ee_capacity
//                                  (reallocate to out_stats->vt_count / ee_count and retry)
//   FCD_STATUS_ERROR (-1)          on invalid arguments or GPU / allocation error.
int32_t fcd_detect_ccd(
    FcdDetector* det,
    const float* positions0,
    const float* positions1,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    uint32_t vt_capacity,
    uint32_t ee_capacity,
    FcdDetectStats* out_stats
);

#ifdef __cplusplus
}
#endif

#endif // FAST_COLLISION_H
