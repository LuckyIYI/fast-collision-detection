#ifndef FAST_COLLISION_H
#define FAST_COLLISION_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FcdDetector FcdDetector;

typedef enum FcdBackend {
    FCD_BACKEND_ST_KNN = 0, // Spatio-Temporal k-NN (Graph-JFA + lossy rotating hash sampler)
    FCD_BACKEND_BVH8   = 1, // 8-wide conservative FP16 Newton-style GPU BVH8
    FCD_BACKEND_ST_KNN_ADAPTIVE = 2 // ST-kNN with displacement-triggered extra hash refreshes
} FcdBackend;

typedef struct FcdConfig {
    FcdBackend backend;
    float query_radius;
    uint32_t max_vt_pairs;   // 0 = auto (vertex_count * 4)
    uint32_t max_ee_pairs;   // 0 = auto (edge_count * 4)
    uint32_t hash_stride;    // ST-kNN: rebuild hash every N steps (default 2; 1 = every step; 0 = hash-free)
    uint32_t bvh_stride;     // BVH8: refit+query every N steps (default 1 = exact every step; 2 = amortized, keeps 4*N nearest per query)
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
// faces:          uint32_t[face_count * 3] (v0, v1, v2)
// Returns NULL on failure (e.g., no Metal device).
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

// Reset temporal candidate caches (call on simulation reset / teleport).
void fcd_reset(FcdDetector* det);

// Query mesh edge count and edge vertex index array (uint32_t[edge_count * 2]).
uint32_t fcd_edge_count(const FcdDetector* det);
void fcd_get_edges(const FcdDetector* det, uint32_t* out_edges);

// Run broad-phase + exact distance-filtered self-collision detection for the current frame.
// positions:    float[vertex_count * 3]
// query_radius: > 0 overrides config.query_radius for this step
// out_vt_v/f:   optional output arrays of length >= max_vt_pairs (may be NULL to query counts/timing only)
// out_ee_0/1:   optional output arrays of length >= max_ee_pairs
// Returns 0 on success.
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

#ifdef __cplusplus
}
#endif

#endif // FAST_COLLISION_H
