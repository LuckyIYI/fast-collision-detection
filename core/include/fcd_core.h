#ifndef FCD_CORE_H
#define FCD_CORE_H

#include <stdint.h>

#include "fcd_params.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle to C++17 fcd::CollisionMesh + zero-copy C view for Swift & C callers. */
typedef struct FcdCoreMesh FcdCoreMesh;

typedef struct FcdCoreMeshView {
    uint32_t vertex_count;
    uint32_t face_count;
    uint32_t edge_count;
    float avg_edge_len;
    const uint32_t* edges;
    const uint32_t* vert_graph8;
    const uint32_t* vert_adj8;
    const uint32_t* face_adj4;
    const uint32_t* vert_face2;
    const uint32_t* face_edges;
    const uint32_t* edge_adj8;
    const uint32_t* comp_ids;
    const uint32_t* vert_adj_full;  /* see CollisionMesh::vertAdjFull */
    uint32_t vert_adj_full_count;
} FcdCoreMeshView;

/* ---------- Mesh Topology & BVH8 Ordering (implemented in C++17 core) ---------- */

/* If `has_explicit_edges != 0`, `explicit_edges` (length `explicit_edge_count * 2`) is used
 * verbatim (including an explicit empty list when `explicit_edge_count == 0`).
 * Otherwise unique undirected edges are extracted automatically from `faces`.
 * Returns NULL if required pointers are NULL, indices are out of bounds, or allocation fails. */
FcdCoreMesh* fcd_core_mesh_create(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* explicit_edges,
    uint32_t explicit_edge_count,
    int32_t has_explicit_edges
);

FcdCoreMeshView fcd_core_mesh_view(const FcdCoreMesh* mesh);

void fcd_core_mesh_destroy(FcdCoreMesh* mesh);

/* Build edgeAdj8 from rest geometry with a configurable high-valence search threshold.
 * out_edge_adj8: uint32_t[edge_count * 8]. */
void fcd_core_build_edge_adj8(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* edges,
    uint32_t edge_count,
    const uint32_t* face_edges,
    int32_t edges_may_repeat,
    uint32_t wide_degree,
    uint32_t* out_edge_adj8
);

/* Build component-aware spatial-median 8-way BVH8 primitive ordering.
 * centroids_xyz: float[count * 3], comp_ids: uint32_t[count], out_order: uint32_t[count]. */
void fcd_core_build_bvh8_order(
    const float* centroids_xyz,
    const uint32_t* comp_ids,
    uint32_t count,
    int32_t num_levels,
    uint32_t* out_order
);

/* Build ordered BVH8 primitive arrays directly from flat mesh buffers:
 * out_face_verts4:        uint32_t[face_count * 4] -> (v0, v1, v2, fid)
 * out_edge_verts4:        uint32_t[edge_count * 4] -> (v0, v1, eid, firstCandidateSlot)
 * out_vert_order:         uint32_t[vertex_count]
 * out_edge_leaf_ids:      optional uint32_t[8 * edge_level0_count] (padded with 0; NULL to skip)
 * out_edge_child_max_ids: optional uint32_t[8 * sum_{l>=1} edge_level_count[l]] (NULL to skip) */
void fcd_core_build_bvh8_geometry_raw(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* edges,
    uint32_t edge_count,
    const uint32_t* comp_ids,
    uint32_t face_num_levels,
    uint32_t edge_num_levels,
    uint32_t* out_face_verts4,
    uint32_t* out_edge_verts4,
    uint32_t* out_vert_order,
    uint32_t* out_edge_leaf_ids,
    uint32_t* out_edge_child_max_ids
);

/* ---------- Meshlet-kNN Host Builder (implemented in C++17 core) ---------- */

/* Opaque handle + zero-copy flat view of meshlet-knn static topology/query tables. */
typedef struct FcdCoreMeshletData FcdCoreMeshletData;

typedef struct FcdCoreMeshletView {
    uint32_t vertex_count;
    uint32_t face_count;
    uint32_t edge_count;
    uint32_t meshlet_count;
    uint32_t slot_count;                       /* max(1, meshlet_count) * 32 */
    uint32_t query_cluster_count;
    uint32_t virt_sample_count;
    uint32_t total_query_count;                /* vertex_count + virt_sample_count */
    uint32_t high_recall;
    uint32_t anchor_rv;                        /* reordered vertex nearest the rest-pose bounds centre; its current
                                                  position anchors the FP16 box frame far from the origin (#79) */

    const uint32_t* reord_to_orig_v;           /* [vertex_count] */
    const uint32_t* meshlet_reord_verts;       /* [slot_count] */
    const uint32_t* meshlet_face_count;        /* [max(1, meshlet_count)] */
    const uint32_t* meshlet_faces_local;       /* [slot_count] */
    const uint32_t* meshlet_face_reord_verts;  /* [slot_count * 4] */
    const uint32_t* meshlet_face_reord_edges;  /* [slot_count * 4] */
    const uint32_t* cluster_spans;             /* [query_cluster_count * 2] */
    const uint32_t* reord_vert_adj8;           /* [max(1, vertex_count) * 8] */
    const uint32_t* face_adj4;                 /* [slot_count * 4] */
    const uint32_t* reord_edge_info;           /* [max(1, edge_count) * 4] */
    const uint32_t* reord_edge_adj4;           /* [max(1, edge_count) * 4] */
    const uint32_t* reord_edge_adj_extra4;     /* [max(1, edge_count) * 4] when high_recall != 0, else NULL */
    const uint32_t* reord_edge_hop4;           /* [max(1, edge_count) * 4] */
    const uint32_t* reord_edge_crease4;        /* [max(1, edge_count) * 4] when high_recall != 0, else NULL */
    const uint32_t* vert_local_mask;           /* [max(1, total_query_count) * 6] */
    const uint32_t* virt_sample_info;          /* [virt_sample_count * 4] when virt_sample_count > 0, else NULL */
    /* [max(1, vertex_count) * 8] row-major 32-bit meshlet face slots (32 * m + local)
     * per reordered real vertex when build input high_recall == 1, else NULL.
     * Unused suffix is FCD_INVALID_ID. No MS_LOCAL_BIT, never compacted to 16 bits. */
    const uint32_t* reord_vert_crease8;
} FcdCoreMeshletView;

/* Pass as high_recall to group edges by rest midpoint for direct spatial queries.
 * The ordinary high-recall mode (1) keeps its vertex-based order. */
#define FCD_MESHLET_HIGH_RECALL_SPATIAL 2

/* Build meshlet-knn static tables from raw mesh arrays.
 * Returns NULL if required pointers are NULL, indices are out of range, query_radius is
 * non-finite or <= 0, virtual-sample packing limits are exceeded, or allocation fails.
 * ee_both_sides != 0 keeps edge-edge hop candidates on both sides of each edge (FCD_EE_BOTH_SIDES builds). */
FcdCoreMeshletData* fcd_core_meshlet_build(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* edges,
    uint32_t edge_count,
    const uint32_t* face_edges,
    const uint32_t* vert_adj8,
    const uint32_t* edge_adj8,
    const uint32_t* comp_ids,
    float avg_edge_len,
    float query_radius,
    int32_t high_recall,
    int32_t ee_both_sides
);

FcdCoreMeshletView fcd_core_meshlet_view(const FcdCoreMeshletData* data);

void fcd_core_meshlet_destroy(FcdCoreMeshletData* data);

/* ---------- Shared Config, Layout & Per-Step Scheduling (header-only C99) ---------- */

static inline uint32_t fcd_core_ceil_div_u32(uint32_t n, uint32_t d) {
    return (n > 0u) ? ((n - 1u) / d + 1u) : 0u;
}

static inline float fcd_core_resolve_query_radius(float query_radius) {
    return (query_radius > 0.0f) ? query_radius : FCD_DEFAULT_QUERY_RADIUS;
}

static inline uint32_t fcd_core_resolve_bvh_top_k(uint32_t bvh_stride, uint32_t explicit_top_k) {
    const uint32_t stride = (bvh_stride > 0u) ? bvh_stride : 1u;
    const uint32_t auto_k = (stride >= 4u) ? 16u : (4u * stride);
    const uint32_t k = (explicit_top_k > 0u) ? explicit_top_k : auto_k;
    return (k < 4u) ? 4u : ((k > 16u) ? 16u : k);
}

/* Size pair capacities for the largest backend (bvhTopK >= 4) so switching backends
 * via fcd_set_backend / config.backend can never overrun preallocated pair buffers. */
static inline uint32_t fcd_core_resolve_max_pairs(
    uint32_t elem_count,
    uint32_t explicit_max,
    uint32_t bvh_top_k
) {
    if (explicit_max > 0u) return explicit_max;
    const uint32_t pairs_per_query = (bvh_top_k > FCD_CAND_K) ? bvh_top_k : FCD_CAND_K;
    const uint64_t scaled64 = (uint64_t)elem_count * (uint64_t)pairs_per_query;
    const uint32_t scaled = (scaled64 > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)scaled64;
    return (scaled > 64u) ? scaled : 64u;
}

static inline uint32_t fcd_core_choose_hash_buckets(uint32_t face_count, uint32_t edge_count) {
    const uint32_t target = (face_count > edge_count) ? face_count : edge_count;
    /* The cap only bounds memory (40 B per bucket). At 65,536 buckets a 512K-vertex sheet
     * overflowed 56% of faces out of their 8-slot buckets and lost EE recall (#141). */
    uint32_t hb = 16384u;
    while (hb < target && hb < FCD_ST_MAX_HASH_BUCKETS) hb <<= 1u;
    return hb;
}

static inline float fcd_core_compute_st_inv_hash_cell(float query_radius, float avg_edge_len) {
    /* Density-aware cell size (PR #17): at least avg_edge_len for coarse-mesh 2x2x2 scans. */
    const float cell_est = query_radius * FCD_ST_HASH_CELL_R_SCALE
                         + avg_edge_len * FCD_ST_HASH_CELL_EDGE_SCALE;
    float cell = 1.0e-6f;
    if (cell_est > cell) cell = cell_est;
    if (avg_edge_len > cell) cell = avg_edge_len;
    return 1.0f / cell;
}

static inline void fcd_core_build_bvh8_layout(
    uint32_t prim_count,
    uint32_t vertex_count,
    uint32_t max_pairs,
    float query_radius,
    FcdBvh8Params* out_params,
    uint32_t* out_total_nodes
) {
    if (!out_params) return;
    for (uint32_t i = 0u; i < 8u; ++i) {
        out_params->levelOffset[i] = 0u;
        out_params->levelCount[i] = 0u;
    }
    uint32_t total = 0u;
    uint32_t cur = fcd_core_ceil_div_u32(prim_count, 8u);
    if (cur < 1u) cur = 1u;
    uint32_t lvl = 0u;
    while (1) {
        out_params->levelOffset[lvl] = total;
        out_params->levelCount[lvl] = cur;
        total += cur;
        ++lvl;
        if (cur == 1u || lvl >= 8u) break;
        cur = fcd_core_ceil_div_u32(cur, 8u);
    }
    out_params->vertexCount = vertex_count;
    out_params->primCount = prim_count;
    out_params->numLevels = lvl;
    out_params->maxPairs = max_pairs;
    out_params->queryRadius = query_radius;
    out_params->queryRadiusSq = query_radius * query_radius;
    out_params->predictScale = 0.0f;
    if (out_total_nodes) *out_total_nodes = total;
}

static inline uint32_t fcd_core_bvh8_edge_child_max_count(const FcdBvh8Params* edge_u) {
    if (!edge_u) return 0u;
    const uint32_t levels = (edge_u->numLevels < 8u) ? edge_u->numLevels : 8u;
    uint32_t internal_nodes = 0u;
    for (uint32_t l = 1u; l < levels; ++l) {
        internal_nodes += edge_u->levelCount[l];
    }
    return internal_nodes * 8u;
}

static inline void fcd_core_bvh8_scratch_counts(
    uint32_t prim_count,
    uint32_t* out_scratch_a,
    uint32_t* out_scratch_b
) {
    uint32_t a = fcd_core_ceil_div_u32(prim_count, 512u);
    if (a < 1u) a = 1u;
    uint32_t b = fcd_core_ceil_div_u32(a, 512u);
    if (b < 1u) b = 1u;
    if (out_scratch_a) *out_scratch_a = a;
    if (out_scratch_b) *out_scratch_b = b;
}

/* Returns 1 if an upper refit dispatch is required for `start_level`, 0 when done. */
static inline int32_t fcd_core_bvh8_upper_step(
    const FcdBvh8Params* face_u,
    const FcdBvh8Params* edge_u,
    uint32_t start_level,
    FcdBvh8UpperParams* out_up,
    uint32_t* out_total_tgs
) {
    if (!face_u || !edge_u || start_level == 0u || start_level >= 8u) return 0;
    const uint32_t f_levels = (face_u->numLevels < 8u) ? face_u->numLevels : 8u;
    const uint32_t e_levels = (edge_u->numLevels < 8u) ? edge_u->numLevels : 8u;
    if (start_level >= f_levels && start_level >= e_levels) return 0;
    const uint32_t f_in = (start_level < f_levels) ? face_u->levelCount[start_level - 1u] : 0u;
    const uint32_t e_in = (start_level < e_levels) ? edge_u->levelCount[start_level - 1u] : 0u;
    const uint32_t f_up_tg = fcd_core_ceil_div_u32(f_in, 512u);
    const uint32_t e_up_tg = fcd_core_ceil_div_u32(e_in, 512u);
    if (out_up) {
        out_up->startLevel = start_level;
        out_up->faceInCount = f_in;
        out_up->edgeInCount = e_in;
        out_up->faceTgCount = f_up_tg;
    }
    if (out_total_tgs) *out_total_tgs = f_up_tg + e_up_tg;
    return 1;
}

/* Returns 1 if an amortized BVH8 step at `step_counter` will be skipped (no GPU work).
 * A skipped step returns the previous pairs, which were searched with `last_radius`. A wider
 * query can admit pairs that search never considered, even on a still mesh, so it must run. */
static inline int32_t fcd_core_will_skip_bvh8_step(
    uint32_t step_counter, uint32_t bvh_stride, float last_radius, float query_radius
) {
    const uint32_t stride = (bvh_stride > 0u) ? bvh_stride : 1u;
    return ((step_counter % stride) != 0u && query_radius <= last_radius) ? 1 : 0;
}

/* Advances `*io_step_counter`, updates `*io_bvh_detect_count`, `io_face_u`, and `io_edge_u`
 * when running (including midpoint extrapolation `predictScale` for stride > 1), writes
 * pos4 ping-pong index (`0` => cur=A/prev=B, `1` => cur=B/prev=A) and corrective CFL pass
 * flag, and returns 1 if BVH8 kernels should execute or 0 if this amortized step is skipped. */
static inline int32_t fcd_core_prepare_bvh8_step(
    uint32_t* io_step_counter,
    uint32_t* io_bvh_detect_count,
    uint32_t bvh_stride,
    float last_radius,
    float query_radius,
    uint32_t max_vt_pairs,
    uint32_t max_ee_pairs,
    FcdBvh8Params* io_face_u,
    FcdBvh8Params* io_edge_u,
    uint32_t* out_bvh_ping,
    int32_t* out_run_cfl_pass
) {
    if (!io_step_counter) return 0;
    const uint32_t stride = (bvh_stride > 0u) ? bvh_stride : 1u;
    const uint32_t step = *io_step_counter;
    *io_step_counter = step + 1u;
    if (fcd_core_will_skip_bvh8_step(step, stride, last_radius, query_radius)) return 0;

    uint32_t cur_bvh = 0u;
    if (io_bvh_detect_count) {
        cur_bvh = *io_bvh_detect_count;
        *io_bvh_detect_count = cur_bvh + 1u;
    }
    const int32_t run_cfl = (stride > 1u && cur_bvh > 0u) ? 1 : 0;
    const float predict_scale = run_cfl
        ? (0.5f * (float)(stride - 1u) / (float)stride)
        : 0.0f;
    const float qR2 = query_radius * query_radius;
    if (io_face_u) {
        io_face_u->queryRadius = query_radius;
        io_face_u->queryRadiusSq = qR2;
        io_face_u->predictScale = predict_scale;
        io_face_u->maxPairs = max_vt_pairs;
    }
    if (io_edge_u) {
        io_edge_u->queryRadius = query_radius;
        io_edge_u->queryRadiusSq = qR2;
        io_edge_u->predictScale = predict_scale;
        io_edge_u->maxPairs = max_ee_pairs;
    }
    if (out_bvh_ping) *out_bvh_ping = (cur_bvh & 1u);
    if (out_run_cfl_pass) *out_run_cfl_pass = run_cfl;
    return 1;
}

/* Tier-2 high-recall amortized BVH8 scheduler (`bvh8 (s=2, high)`):
 * - On scheduled refresh steps (`(step - last_even_step) % stride == 0`), extrapolates
 *   directly to the end of the reuse window (`predictScale = (stride - 1) / stride`, i.e. 0.5
 *   for stride 2, eliminating first-order midpoint lag under smooth motion) and enables
 *   `out_run_cfl_pass = 1` so fast motion (`||dv * predictScale|| > 0.25r`) unions the current
 *   pose without disturbing the lookahead buffer.
 * - On intermediate reuse steps (`out_is_odd_cfl_step = 1`), runs an O(V) GPU prediction-error
 *   check `max_v ||p_t(v) - p_eval(v)|| > 0.25 * r` (matching the 0.5r critical-contact slack
 *   2 * delta <= r - 0.5r) and triggers an indirect/device-gated current-pose refresh only when
 *   nonlinear acceleration, reversal, or teleport violates the bound.
 * - Any backend detour (`step - last_eval_step != 1`) or query-radius growth restarts cold. */
static inline int32_t fcd_core_prepare_bvh8_high_step(
    uint32_t* io_step_counter,
    uint32_t* io_bvh_detect_count,
    uint32_t* io_last_even_step,
    uint32_t* io_last_eval_step,
    float* io_last_radius,
    uint32_t bvh_stride,
    float query_radius,
    uint32_t max_vt_pairs,
    uint32_t max_ee_pairs,
    FcdBvh8Params* io_face_u,
    FcdBvh8Params* io_edge_u,
    uint32_t* out_bvh_ping,
    int32_t* out_run_cfl_pass,
    int32_t* out_is_odd_cfl_step
) {
    if (!io_step_counter || !io_bvh_detect_count || !io_last_even_step ||
        !io_last_eval_step || !io_last_radius) return 0;
    const uint32_t stride = (bvh_stride > 0u) ? bvh_stride : 1u;
    const uint32_t step = *io_step_counter;
    *io_step_counter = step + 1u;

    if (*io_bvh_detect_count > 0u) {
        const float prev_r = *io_last_radius;
        if ((step - *io_last_eval_step) != 1u || query_radius > prev_r * 1.000001f) {
            *io_bvh_detect_count = 0u;
        }
    }

    const float qR2 = query_radius * query_radius;
    if (stride <= 1u || *io_bvh_detect_count == 0u || ((step - *io_last_even_step) % stride) == 0u) {
        const uint32_t cur_bvh = *io_bvh_detect_count;
        *io_bvh_detect_count = cur_bvh + 1u;
        const int32_t has_prev_even = (stride > 1u && cur_bvh > 0u && (step - *io_last_even_step) == stride) ? 1 : 0;
        const float predict_scale = has_prev_even
            ? ((float)(stride - 1u) / (float)stride)
            : 0.0f;
        if (io_face_u) {
            io_face_u->queryRadius = query_radius;
            io_face_u->queryRadiusSq = qR2;
            io_face_u->predictScale = predict_scale;
            io_face_u->maxPairs = max_vt_pairs;
        }
        if (io_edge_u) {
            io_edge_u->queryRadius = query_radius;
            io_edge_u->queryRadiusSq = qR2;
            io_edge_u->predictScale = predict_scale;
            io_edge_u->maxPairs = max_ee_pairs;
        }
        *io_last_even_step = step;
        *io_last_eval_step = step;
        *io_last_radius = query_radius;
        if (out_bvh_ping) *out_bvh_ping = (cur_bvh & 1u);
        if (out_run_cfl_pass) *out_run_cfl_pass = has_prev_even;
        if (out_is_odd_cfl_step) *out_is_odd_cfl_step = 0;
        return 1;
    }

    if (io_face_u) {
        io_face_u->queryRadius = query_radius;
        io_face_u->queryRadiusSq = qR2;
        io_face_u->predictScale = 0.0f;
        io_face_u->maxPairs = max_vt_pairs;
    }
    if (io_edge_u) {
        io_edge_u->queryRadius = query_radius;
        io_edge_u->queryRadiusSq = qR2;
        io_edge_u->predictScale = 0.0f;
        io_edge_u->maxPairs = max_ee_pairs;
    }
    *io_last_eval_step = step;
    *io_last_radius = query_radius;
    if (out_bvh_ping) *out_bvh_ping = 0u;
    if (out_run_cfl_pass) *out_run_cfl_pass = 0;
    if (out_is_odd_cfl_step) *out_is_odd_cfl_step = 1;
    return 1;
}

/* Advances `*io_step_counter`, fills `*out_params`, writes ping-pong buffer index
 * (`0` => read A / write B, `1` => read B / write A) into `*out_ping_index`, and writes
 * whether a GPU CFL motion check should run (`1` when off-hash with stride > 1 and step > 0)
 * into `*out_cfl_check`. */
static inline void fcd_core_prepare_st_step(
    uint32_t* io_step_counter,
    uint32_t hash_stride,
    uint32_t vertex_count,
    uint32_t face_count,
    uint32_t edge_count,
    uint32_t hash_buckets,
    float query_radius,
    float avg_edge_len,
    uint32_t max_vt_pairs,
    uint32_t max_ee_pairs,
    FcdStParams* out_params,
    uint32_t* out_ping_index,
    int32_t* out_cfl_check
) {
    if (!io_step_counter) return;
    const uint32_t cur_detect = *io_step_counter;
    *io_step_counter = cur_detect + 1u;
    const uint32_t do_hash = (hash_stride == 0u || (cur_detect % hash_stride) != 0u)
        ? 0u
        : (hash_stride > 1u ? 2u : 1u);
    const int32_t cfl_check = (do_hash == 0u && hash_stride > 1u && cur_detect > 0u) ? 1 : 0;
    if (out_params) {
        out_params->vertexCount = vertex_count;
        out_params->faceCount = face_count;
        out_params->edgeCount = edge_count;
        out_params->maxVtPairs = max_vt_pairs;
        out_params->maxEePairs = max_ee_pairs;
        out_params->hashBuckets = hash_buckets;
        out_params->hashMask = (hash_buckets > 0u) ? (hash_buckets - 1u) : 0u;
        out_params->detectCount = cur_detect;
        out_params->edgeProbePhase = cur_detect;
        out_params->queryRadius = query_radius;
        out_params->invHashCell = fcd_core_compute_st_inv_hash_cell(query_radius, avg_edge_len);
        out_params->doHash = do_hash;
    }
    if (out_ping_index) *out_ping_index = (cur_detect & 1u);
    if (out_cfl_check) *out_cfl_check = cfl_check;
}

/* A wider query can admit new pairs even when the motion check sees a still mesh.
 * Compare against the last query, including reuse steps that can evict candidates
 * on a shrink. Only promote a scheduled motion check, so stride zero stays hash-free. */
static inline void fcd_core_track_st_radius(
    float* io_last_radius, FcdStParams* io_params, int32_t* io_cfl_check
) {
    if (*io_cfl_check && io_params->queryRadius > *io_last_radius) {
        io_params->doHash = 2u;  /* Refresh the hash and save positions for the next motion check. */
        *io_cfl_check = 0;
    }
    *io_last_radius = io_params->queryRadius;
}

#ifdef __cplusplus
}
#endif

#endif /* FCD_CORE_H */
