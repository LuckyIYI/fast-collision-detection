#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "fcd_core.h"
#include "fcd_mesh.hpp"
#include "../bench/directed_vt/oracle_score.hpp"
#include "fcd_params.h"
#include "../cuda/src/meshlet_hint_priority.h"

// Capture C99 core constants before testing the standalone Metal mirror inside `fcd_gpu_common.h`.
static constexpr uint32_t CORE_INVALID_ID              = FCD_INVALID_ID;
static constexpr uint32_t CORE_CAND_STRIDE             = FCD_CAND_STRIDE;
static constexpr uint32_t CORE_CAND_K                  = FCD_CAND_K;
static constexpr uint32_t CORE_HASH_SLOTS_VT           = FCD_HASH_SLOTS_VT;
static constexpr float    CORE_LOCAL_CREASE_R2         = FCD_LOCAL_CREASE_R2;
static constexpr float    CORE_DEFAULT_QUERY_RADIUS    = FCD_DEFAULT_QUERY_RADIUS;
static constexpr float    CORE_ST_HASH_CELL_R_SCALE    = FCD_ST_HASH_CELL_R_SCALE;
static constexpr float    CORE_ST_HASH_CELL_EDGE_SCALE = FCD_ST_HASH_CELL_EDGE_SCALE;
static constexpr float    CORE_BVH8_R2H_SCALE          = FCD_BVH8_R2H_SCALE;
static constexpr float    CORE_BVH8_R2H_EPS            = FCD_BVH8_R2H_EPS;
static constexpr float    CORE_BVH8_PRED_CFL_R2_SCALE  = FCD_BVH8_PRED_CFL_R2_SCALE;
static constexpr float    CORE_BVH8_SECOND_PASS_CUR    = FCD_BVH8_SECOND_PASS_CURRENT_POSE;
static constexpr uint32_t CORE_BVH8_REFIT_SKIP_POS4    = FCD_BVH8_REFIT_SKIP_POS4;
static constexpr uint32_t CORE_BVH8_REFIT_PRESERVE_CNT = FCD_BVH8_REFIT_PRESERVE_COUNTERS;
static constexpr uint32_t CORE_BVH8_REFIT_FULL_LA      = FCD_BVH8_REFIT_FULL_LOOKAHEAD;

// Include `fcd_gpu_common.h` with `FCD_PARAMS_H` intentionally undefined inside a dedicated
// namespace so every struct field offset, struct size, and constant in the standalone Metal
// runtime string path is compile-time verified 1:1 against `core/include/fcd_params.h`.
namespace metal_mirror {
#undef FCD_PARAMS_H
#undef FCD_INVALID_ID
#undef FCD_CAND_STRIDE
#undef FCD_CAND_K
#undef FCD_HASH_SLOTS_VT
#undef FCD_LOCAL_CREASE_R2
#undef FCD_DEFAULT_QUERY_RADIUS
#undef FCD_ST_HASH_CELL_R_SCALE
#undef FCD_ST_HASH_CELL_EDGE_SCALE
#undef FCD_BVH8_R2H_SCALE
#undef FCD_BVH8_R2H_EPS
#undef FCD_BVH8_PRED_CFL_R2_SCALE
#undef FCD_BVH8_SECOND_PASS_CURRENT_POSE
#undef FCD_BVH8_REFIT_SKIP_POS4
#undef FCD_BVH8_REFIT_PRESERVE_COUNTERS
#undef FCD_BVH8_REFIT_FULL_LOOKAHEAD
#define FCD_GPU_COMMON_NO_STD_INCLUDES
#include "fcd_gpu_common.h"
#undef FCD_GPU_COMMON_NO_STD_INCLUDES

static_assert(FCD_INVALID_ID == CORE_INVALID_ID, "FCD_INVALID_ID drift");
static_assert(FCD_CAND_STRIDE == CORE_CAND_STRIDE, "FCD_CAND_STRIDE drift");
static_assert(FCD_CAND_K == CORE_CAND_K, "FCD_CAND_K drift");
static_assert(FCD_HASH_SLOTS_VT == CORE_HASH_SLOTS_VT, "FCD_HASH_SLOTS_VT drift");
static_assert(FCD_LOCAL_CREASE_R2 == CORE_LOCAL_CREASE_R2, "FCD_LOCAL_CREASE_R2 drift");
static_assert(FCD_DEFAULT_QUERY_RADIUS == CORE_DEFAULT_QUERY_RADIUS, "FCD_DEFAULT_QUERY_RADIUS drift");
static_assert(FCD_ST_HASH_CELL_R_SCALE == CORE_ST_HASH_CELL_R_SCALE, "FCD_ST_HASH_CELL_R_SCALE drift");
static_assert(FCD_ST_HASH_CELL_EDGE_SCALE == CORE_ST_HASH_CELL_EDGE_SCALE, "FCD_ST_HASH_CELL_EDGE_SCALE drift");
static_assert(FCD_BVH8_R2H_SCALE == CORE_BVH8_R2H_SCALE, "FCD_BVH8_R2H_SCALE drift");
static_assert(FCD_BVH8_R2H_EPS == CORE_BVH8_R2H_EPS, "FCD_BVH8_R2H_EPS drift");
static_assert(FCD_BVH8_PRED_CFL_R2_SCALE == CORE_BVH8_PRED_CFL_R2_SCALE, "FCD_BVH8_PRED_CFL_R2_SCALE drift");
static_assert(FCD_BVH8_SECOND_PASS_CURRENT_POSE == CORE_BVH8_SECOND_PASS_CUR, "FCD_BVH8_SECOND_PASS_CURRENT_POSE drift");
static_assert(FCD_BVH8_REFIT_SKIP_POS4 == CORE_BVH8_REFIT_SKIP_POS4, "FCD_BVH8_REFIT_SKIP_POS4 drift");
static_assert(FCD_BVH8_REFIT_PRESERVE_COUNTERS == CORE_BVH8_REFIT_PRESERVE_CNT, "FCD_BVH8_REFIT_PRESERVE_COUNTERS drift");
static_assert(FCD_BVH8_REFIT_FULL_LOOKAHEAD == CORE_BVH8_REFIT_FULL_LA, "FCD_BVH8_REFIT_FULL_LOOKAHEAD drift");

#define CHECK_LAYOUT(StructName) \
    static_assert(sizeof(::StructName) == sizeof(metal_mirror::StructName), #StructName " size drift"); \
    static_assert(alignof(::StructName) == alignof(metal_mirror::StructName), #StructName " align drift")
#define CHECK_FIELD(StructName, Field) \
    static_assert(offsetof(::StructName, Field) == offsetof(metal_mirror::StructName, Field), \
                  #StructName "." #Field " offset drift"); \
    static_assert(std::is_same_v<decltype(::StructName::Field), decltype(metal_mirror::StructName::Field)>, \
                  #StructName "." #Field " type drift")

CHECK_LAYOUT(FcdStParams);
CHECK_FIELD(FcdStParams, vertexCount);
CHECK_FIELD(FcdStParams, faceCount);
CHECK_FIELD(FcdStParams, edgeCount);
CHECK_FIELD(FcdStParams, maxVtPairs);
CHECK_FIELD(FcdStParams, maxEePairs);
CHECK_FIELD(FcdStParams, hashBuckets);
CHECK_FIELD(FcdStParams, hashMask);
CHECK_FIELD(FcdStParams, detectCount);
CHECK_FIELD(FcdStParams, edgeProbePhase);
CHECK_FIELD(FcdStParams, queryRadius);
CHECK_FIELD(FcdStParams, invHashCell);
CHECK_FIELD(FcdStParams, doHash);

CHECK_LAYOUT(FcdBvh8Params);
CHECK_FIELD(FcdBvh8Params, vertexCount);
CHECK_FIELD(FcdBvh8Params, primCount);
CHECK_FIELD(FcdBvh8Params, numLevels);
CHECK_FIELD(FcdBvh8Params, maxPairs);
CHECK_FIELD(FcdBvh8Params, queryRadius);
CHECK_FIELD(FcdBvh8Params, queryRadiusSq);
CHECK_FIELD(FcdBvh8Params, predictScale);
CHECK_FIELD(FcdBvh8Params, levelOffset);
CHECK_FIELD(FcdBvh8Params, levelCount);

CHECK_LAYOUT(FcdBvh8UpperParams);
CHECK_FIELD(FcdBvh8UpperParams, startLevel);
CHECK_FIELD(FcdBvh8UpperParams, faceInCount);
CHECK_FIELD(FcdBvh8UpperParams, edgeInCount);
CHECK_FIELD(FcdBvh8UpperParams, faceTgCount);

CHECK_LAYOUT(FcdBvhBounds);
CHECK_FIELD(FcdBvhBounds, loX);
CHECK_FIELD(FcdBvhBounds, loY);
CHECK_FIELD(FcdBvhBounds, loZ);
CHECK_FIELD(FcdBvhBounds, _pad0);
CHECK_FIELD(FcdBvhBounds, hiX);
CHECK_FIELD(FcdBvhBounds, hiY);
CHECK_FIELD(FcdBvhBounds, hiZ);
CHECK_FIELD(FcdBvhBounds, _pad1);

#undef CHECK_LAYOUT
#undef CHECK_FIELD
} // namespace metal_mirror

static int g_failures = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

#define EXPECT_NEAR(a, b, tol) do { \
    const float _va = (a), _vb = (b); \
    if (std::fabs(_va - _vb) > (tol)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s (%.9g) != %s (%.9g) within %.3g\n", \
                     __FILE__, __LINE__, #a, _va, #b, _vb, (double)(tol)); \
        ++g_failures; \
    } \
} while (0)

static void testConfigAndScheduling() {
    EXPECT_NEAR(fcd_core_resolve_query_radius(0.0f), 0.0075f, 1e-7f);
    EXPECT_NEAR(fcd_core_resolve_query_radius(-1.0f), 0.0075f, 1e-7f);
    EXPECT_NEAR(fcd_core_resolve_query_radius(0.012f), 0.012f, 1e-7f);

    EXPECT_TRUE(fcd_core_resolve_bvh_top_k(1, 0) == 4u);
    EXPECT_TRUE(fcd_core_resolve_bvh_top_k(2, 0) == 8u);
    EXPECT_TRUE(fcd_core_resolve_bvh_top_k(5, 0) == 16u);
    EXPECT_TRUE(fcd_core_resolve_bvh_top_k(0x40000001u, 0) == 16u);
    EXPECT_TRUE(fcd_core_resolve_bvh_top_k(1, 2) == 4u);
    EXPECT_TRUE(fcd_core_resolve_bvh_top_k(1, 12) == 12u);

    // PR #42: always size for max(FCD_CAND_K, bvhTopK) so backend switches cannot overrun.
    EXPECT_TRUE(fcd_core_resolve_max_pairs(10, 0, 4) == 64u);
    EXPECT_TRUE(fcd_core_resolve_max_pairs(1000, 0, 4) == 4000u);
    EXPECT_TRUE(fcd_core_resolve_max_pairs(1000, 0, 8) == 8000u);
    EXPECT_TRUE(fcd_core_resolve_max_pairs(1000, 500, 8) == 500u);
    EXPECT_TRUE(fcd_core_resolve_max_pairs(0x80000000u, 0, 8) == UINT32_MAX);

    EXPECT_TRUE(fcd_core_choose_hash_buckets(100, 150) == 16384u);
    EXPECT_TRUE(fcd_core_choose_hash_buckets(20000, 30000) == 32768u);
    EXPECT_TRUE(fcd_core_choose_hash_buckets(200000, 300000) == 524288u);
    EXPECT_TRUE(fcd_core_choose_hash_buckets(1000000, 1500000) == 2097152u);
    EXPECT_TRUE(fcd_core_choose_hash_buckets(10000000, 15000000) == FCD_ST_MAX_HASH_BUCKETS);

    // PR #17 density-aware hash cell size: max(0.75*qR + 0.65*avgEdgeLen, avgEdgeLen).
    EXPECT_NEAR(fcd_core_compute_st_inv_hash_cell(0.0075f, 0.005f),
                1.0f / (0.0075f * 0.75f + 0.005f * 0.65f), 1e-4f);
    EXPECT_NEAR(fcd_core_compute_st_inv_hash_cell(0.0075f, 0.025f), 1.0f / 0.025f, 1e-5f);
    EXPECT_TRUE(std::isfinite(fcd_core_compute_st_inv_hash_cell(0.0f, 0.0f)));

    // ST-kNN scheduling, CFL flag, edgeProbePhase, and ping-pong alternation (PR #25 / #49)
    uint32_t step = 0;
    FcdStParams st{};
    uint32_t ping = 99;
    int32_t cflCheck = -1;
    fcd_core_prepare_st_step(&step, 2, 100, 180, 270, 16384, 0.0075f, 0.01f, 400, 1080, &st, &ping, &cflCheck);
    EXPECT_TRUE(step == 1u && st.detectCount == 0u && st.edgeProbePhase == 0u && st.doHash == 2u && ping == 0u && cflCheck == 0 && st.hashMask == 16383u);
    fcd_core_prepare_st_step(&step, 2, 100, 180, 270, 16384, 0.0075f, 0.01f, 400, 1080, &st, &ping, &cflCheck);
    EXPECT_TRUE(step == 2u && st.detectCount == 1u && st.edgeProbePhase == 1u && st.doHash == 0u && ping == 1u && cflCheck == 1);
    fcd_core_prepare_st_step(&step, 1, 100, 180, 270, 16384, 0.0075f, 0.01f, 400, 1080, &st, &ping, &cflCheck);
    EXPECT_TRUE(step == 3u && st.doHash == 1u && ping == 0u && cflCheck == 0);
    fcd_core_prepare_st_step(&step, 0, 100, 180, 270, 16384, 0.0075f, 0.01f, 400, 1080, &st, &ping, &cflCheck);
    EXPECT_TRUE(step == 4u && st.doHash == 0u && ping == 1u && cflCheck == 0);

    // Radius growth can reveal new contacts on a stationary mesh. A shrink on a
    // reuse step must be remembered even when the next radius matches the last build.
    float lastRadius = 0.0f;
    step = 0;
    auto schedule = [&](uint32_t stride, float radius) {
        fcd_core_prepare_st_step(&step, stride, 100, 180, 270, 16384, radius, 0.01f, 400, 1080, &st, &ping, &cflCheck);
        fcd_core_track_st_radius(&lastRadius, &st, &cflCheck);
    };
    schedule(4, 0.007f);
    EXPECT_TRUE(st.doHash == 2u && cflCheck == 0);
    schedule(4, 0.005f);
    EXPECT_TRUE(st.doHash == 0u && cflCheck == 1);
    schedule(4, 0.007f);
    EXPECT_TRUE(st.doHash == 2u && cflCheck == 0 && st.detectCount == 2u && ping == 0u);
    schedule(4, 0.007f);
    EXPECT_TRUE(st.doHash == 0u && cflCheck == 1);
    schedule(0, 0.009f);
    EXPECT_TRUE(st.doHash == 0u && cflCheck == 0);
    schedule(1, 0.010f);
    EXPECT_TRUE(st.doHash == 1u && cflCheck == 0);

    // BVH8 amortized step skipping, ping-pong, and midpoint extrapolation (PR #25)
    uint32_t bvhStep = 0;
    uint32_t bvhDetect = 0;
    FcdBvh8Params fu{}, eu{};
    uint32_t fNodes = 0, eNodes = 0;
    fcd_core_build_bvh8_layout(1000, 500, 2000, 0.0075f, &fu, &fNodes);
    fcd_core_build_bvh8_layout(1500, 500, 3000, 0.0075f, &eu, &eNodes);
    EXPECT_TRUE(fu.numLevels == 4u && fNodes == 125u + 16u + 2u + 1u);
    EXPECT_TRUE(fcd_core_bvh8_edge_child_max_count(&eu) == (24u + 3u + 1u) * 8u);
    EXPECT_TRUE(fcd_core_will_skip_bvh8_step(0, 2, 0.01f, 0.01f) == 0);
    EXPECT_TRUE(fcd_core_will_skip_bvh8_step(1, 2, 0.01f, 0.01f) == 1);
    // A narrower query can reuse the previous pairs. A wider one has to search.
    EXPECT_TRUE(fcd_core_will_skip_bvh8_step(1, 2, 0.01f, 0.005f) == 1);
    EXPECT_TRUE(fcd_core_will_skip_bvh8_step(1, 2, 0.01f, 0.012f) == 0);

    uint32_t bvhPing = 99;
    int32_t runCfl = -1;
    // Step 0: first detection -> ping 0, predictScale == 0.0, no CFL pass yet
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(&bvhStep, &bvhDetect, 2, 0.0f, 0.01f, 2048, 3072, &fu, &eu, &bvhPing, &runCfl) == 1);
    EXPECT_TRUE(bvhStep == 1u && bvhDetect == 1u && bvhPing == 0u && runCfl == 0 && fu.maxPairs == 2048u && eu.maxPairs == 3072u);
    EXPECT_NEAR(fu.queryRadiusSq, 0.0001f, 1e-8f);
    EXPECT_NEAR(fu.predictScale, 0.0f, 1e-8f);
    // Step 1: amortized skip
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(&bvhStep, &bvhDetect, 2, 0.01f, 0.01f, 2048, 3072, &fu, &eu, &bvhPing, &runCfl) == 0);
    EXPECT_TRUE(bvhStep == 2u && bvhDetect == 1u);
    // Step 2: second detection -> ping 1, predictScale == 0.25, runCfl == 1
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(&bvhStep, &bvhDetect, 2, 0.01f, 0.01f, 2048, 3072, &fu, &eu, &bvhPing, &runCfl) == 1);
    EXPECT_TRUE(bvhStep == 3u && bvhDetect == 2u && bvhPing == 1u && runCfl == 1);
    EXPECT_NEAR(fu.predictScale, 0.25f, 1e-7f);
    EXPECT_NEAR(eu.predictScale, 0.25f, 1e-7f);
    // Step 3: off schedule, but the radius grew -> runs with the new radius
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(&bvhStep, &bvhDetect, 2, 0.01f, 0.012f, 2048, 3072, &fu, &eu, &bvhPing, &runCfl) == 1);
    EXPECT_TRUE(bvhStep == 4u && bvhDetect == 3u && fu.queryRadius == 0.012f && eu.queryRadius == 0.012f);

    FcdBvh8UpperParams up{};
    uint32_t upperTgs = 0;
    EXPECT_TRUE(fcd_core_bvh8_upper_step(&fu, &eu, 0, &up, &upperTgs) == 0);
    EXPECT_TRUE(fcd_core_bvh8_upper_step(&fu, &eu, 3, &up, &upperTgs) == 1);
    EXPECT_TRUE(up.startLevel == 3u && up.faceInCount == 2u && up.edgeInCount == 3u && up.faceTgCount == 1u && upperTgs == 2u);
    EXPECT_TRUE(fcd_core_bvh8_upper_step(&fu, &eu, 6, &up, &upperTgs) == 0);
    EXPECT_TRUE(fcd_core_bvh8_upper_step(&fu, &eu, 8, &up, &upperTgs) == 0);

    // Corrupted numLevels > 8 must not read past levelCount[8]
    FcdBvh8Params badFu = fu;
    badFu.numLevels = 12u;
    EXPECT_TRUE(fcd_core_bvh8_upper_step(&badFu, &eu, 8, &up, &upperTgs) == 0);
    EXPECT_TRUE(fcd_core_bvh8_upper_step(&badFu, &eu, 9, &up, &upperTgs) == 0);

    // Null io_step_counter safety
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(nullptr, &bvhDetect, 1, 0.01f, 0.01f, 64, 64, &fu, &eu, &bvhPing, &runCfl) == 0);
    fcd_core_prepare_st_step(nullptr, 2, 10, 10, 10, 16384, 0.01f, 0.01f, 64, 64, &st, &ping, &cflCheck);
}

static void testMeshAndBvh8Geometry() {
    // Two disjoint 2x2 quads (2 connected components, 8 verts, 4 faces, 10 edges)
    const float pos[8 * 3] = {
        0.0f, 0.0f, 0.0f,  0.1f, 0.0f, 0.0f,  0.0f, 0.0f, 0.1f,  0.1f, 0.0f, 0.1f,
        0.0f, 0.02f, 0.0f, 0.1f, 0.02f, 0.0f, 0.0f, 0.02f, 0.1f, 0.1f, 0.02f, 0.1f,
    };
    const uint32_t faces[4 * 3] = {
        0, 2, 1,  1, 2, 3,
        4, 6, 5,  5, 6, 7,
    };
    FcdCoreMesh* mesh = fcd_core_mesh_create(pos, 8, faces, 4, nullptr, 0, 0);
    EXPECT_TRUE(mesh != nullptr);
    const FcdCoreMeshView view = fcd_core_mesh_view(mesh);
    EXPECT_TRUE(view.vertex_count == 8u);
    EXPECT_TRUE(view.face_count == 4u);
    EXPECT_TRUE(view.edge_count == 10u);
    EXPECT_TRUE(view.comp_ids[0] == 0u && view.comp_ids[3] == 0u && view.comp_ids[4] == 1u && view.comp_ids[7] == 1u);
    // vertFace2: vertex 1 belongs to both face 0 and face 1; vertex 0 belongs only to face 0.
    EXPECT_TRUE(view.vert_face2 != nullptr);
    EXPECT_TRUE(view.vert_face2[0 * 2 + 0] == 0u && view.vert_face2[0 * 2 + 1] == CORE_INVALID_ID);
    EXPECT_TRUE(view.vert_face2[1 * 2 + 0] == 0u && view.vert_face2[1 * 2 + 1] == 1u);

    FcdBvh8Params eLayout{};
    fcd_core_build_bvh8_layout(view.edge_count, view.vertex_count, 64u, FCD_DEFAULT_QUERY_RADIUS, &eLayout, nullptr);
    const uint32_t leafIdCount = eLayout.levelCount[0] * 8u;
    const uint32_t childMaxCount = fcd_core_bvh8_edge_child_max_count(&eLayout);
    EXPECT_TRUE(eLayout.numLevels == 2u && leafIdCount == 16u && childMaxCount == 8u);

    std::vector<uint32_t> fv(4 * 4, 0), ev(10 * 4, 0), vo(8, 0);
    std::vector<uint32_t> leafIds(leafIdCount, 0xDEADu), childMax(childMaxCount, 0xDEADu);
    fcd_core_build_bvh8_geometry_raw(
        pos, view.vertex_count, faces, view.face_count, view.edges, view.edge_count, view.comp_ids,
        1, eLayout.numLevels, fv.data(), ev.data(), vo.data(), leafIds.data(), childMax.data()
    );

    std::vector<bool> seenF(4, false), seenE(10, false), seenV(8, false);
    for (uint32_t i = 0; i < 4; ++i) seenF[fv[i * 4 + 3]] = true;
    for (uint32_t i = 0; i < 10; ++i) seenE[ev[i * 4 + 2]] = true;
    for (uint32_t i = 0; i < 8; ++i) seenV[vo[i]] = true;
    for (bool b : seenF) EXPECT_TRUE(b);
    for (bool b : seenE) EXPECT_TRUE(b);
    for (bool b : seenV) EXPECT_TRUE(b);

    // Verify canonical edge firstCandidate slot (.w), leaf ID table (PR #46), and childMaxIDs (PR #41)
    uint32_t maxLeaf0 = 0u, maxLeaf1 = 0u;
    for (uint32_t k = 0; k < 10u; ++k) {
        const uint32_t eid = ev[k * 4 + 2];
        EXPECT_TRUE(leafIds[k] == eid);
        if (k < 8u) maxLeaf0 = std::max(maxLeaf0, eid);
        else        maxLeaf1 = std::max(maxLeaf1, eid);
        uint32_t expectedFirst = 10u;
        for (uint32_t s = 0; s < 10u; ++s) {
            if (ev[s * 4 + 2] > eid) { expectedFirst = s; break; }
        }
        EXPECT_TRUE(ev[k * 4 + 3] == expectedFirst);
    }
    for (uint32_t k = 10u; k < leafIdCount; ++k) EXPECT_TRUE(leafIds[k] == 0u);
    EXPECT_TRUE(childMax[0] == maxLeaf0 && childMax[1] == maxLeaf1);
    for (uint32_t k = 2u; k < childMaxCount; ++k) EXPECT_TRUE(childMax[k] == 0u);

    fcd_core_mesh_destroy(mesh);

    // Coincident centroids ordering (PR #29 repeated-split-key stability test)
    std::vector<float> zeroCentroids(64 * 3, 0.0f);
    std::vector<uint32_t> zeroOrder(64, 0u);
    fcd_core_build_bvh8_order(zeroCentroids.data(), nullptr, 64, 3, zeroOrder.data());
    std::vector<bool> seenZero(64, false);
    for (uint32_t id : zeroOrder) {
        EXPECT_TRUE(id < 64u);
        if (id < 64u) seenZero[id] = true;
    }
    for (bool b : seenZero) EXPECT_TRUE(b);

    // Null view safety
    const FcdCoreMeshView nullView = fcd_core_mesh_view(nullptr);
    EXPECT_TRUE(nullView.vertex_count == 0u && nullView.edge_count == 0u && nullView.edges == nullptr && nullView.vert_face2 == nullptr);
    EXPECT_NEAR(nullView.avg_edge_len, 0.01f, 1e-7f);

    // Explicit empty edge list (has_explicit_edges == 1, count == 0) must NOT auto-generate edges.
    FcdCoreMesh* emptyEdgeMesh = fcd_core_mesh_create(pos, 8, faces, 4, nullptr, 0, 1);
    EXPECT_TRUE(emptyEdgeMesh != nullptr);
    const FcdCoreMeshView emptyView = fcd_core_mesh_view(emptyEdgeMesh);
    EXPECT_TRUE(emptyView.edge_count == 0u);
    EXPECT_TRUE(emptyView.edges == nullptr);
    EXPECT_TRUE(emptyView.face_edges != nullptr);
    for (uint32_t i = 0; i < 4u * 3u; ++i) {
        EXPECT_TRUE(emptyView.face_edges[i] == CORE_INVALID_ID);
    }
    fcd_core_mesh_destroy(emptyEdgeMesh);

    // Explicit non-empty edge list
    const uint32_t customEdges[2 * 2] = { 0, 1, 1, 2 };
    FcdCoreMesh* customEdgeMesh = fcd_core_mesh_create(pos, 8, faces, 4, customEdges, 2, 1);
    EXPECT_TRUE(customEdgeMesh != nullptr);
    EXPECT_TRUE(fcd_core_mesh_view(customEdgeMesh).edge_count == 2u);
    fcd_core_mesh_destroy(customEdgeMesh);

    // Null-pointer & extreme num_levels FFI safety
    EXPECT_TRUE(fcd_core_mesh_create(nullptr, 8, faces, 4, nullptr, 0, 0) == nullptr);
    EXPECT_TRUE(fcd_core_mesh_create(pos, 8, nullptr, 4, nullptr, 0, 0) == nullptr);
    EXPECT_TRUE(fcd_core_mesh_create(pos, 8, faces, 4, nullptr, 2, 1) == nullptr);

    uint32_t bigOrder[16] = {};
    float bigCentroids[16 * 3] = {};
    for (uint32_t i = 0; i < 16; ++i) bigCentroids[i * 3] = static_cast<float>(i);
    fcd_core_build_bvh8_order(nullptr, nullptr, 16, 4, bigOrder);
    fcd_core_build_bvh8_order(bigCentroids, nullptr, 16, 100, bigOrder);
    fcd_core_build_bvh8_geometry_raw(nullptr, 8, faces, 4, nullptr, 0, nullptr, 1, 1, fv.data(), nullptr, vo.data(), nullptr, nullptr);
    fcd_core_build_bvh8_geometry_raw(pos, 8, faces, 4, nullptr, 0, nullptr, 1, 1, fv.data(), nullptr, vo.data(), nullptr, nullptr);
}

static void testGpuMathPrimitives() {
    using namespace metal_mirror;

    // Triangle distance across all Voronoi regions: branchless == branchy == bounded
    const FcdF3 a = fcd_f3(0.0f, 0.0f, 0.0f);
    const FcdF3 b = fcd_f3(1.0f, 0.0f, 0.0f);
    const FcdF3 c = fcd_f3(0.0f, 1.0f, 0.0f);
    const FcdF3 probes[] = {
        fcd_f3(0.25f, 0.25f, 0.5f),   // interior
        fcd_f3(-1.0f, -0.5f, 0.0f),   // vertex A
        fcd_f3(2.0f, -0.2f, 0.0f),    // vertex B
        fcd_f3(-0.2f, 2.0f, 0.0f),    // vertex C
        fcd_f3(0.5f, -0.5f, 0.0f),    // edge AB
        fcd_f3(-0.5f, 0.5f, 0.0f),    // edge AC
        fcd_f3(1.0f, 1.0f, 0.0f),     // edge BC
    };
    for (const FcdF3& p : probes) {
        const float dBranchy = fcd_tri_dist_sq(a, b, c, p);
        const float dBranchless = fcd_tri_dist_sq_branchless(a, b, c, p);
        const float dBounded = fcd_tri_dist_sq_bounded(a, b, c, p, 100.0f);
        EXPECT_NEAR(dBranchless, dBranchy, 1e-6f);
        EXPECT_NEAR(dBounded, dBranchy, 1e-6f);
    }
    EXPECT_NEAR(fcd_tri_dist_sq(a, b, c, fcd_f3(0.25f, 0.25f, 0.5f)), 0.25f, 1e-6f);
    EXPECT_NEAR(fcd_tri_dist_sq(a, b, c, fcd_f3(-1.0f, 0.0f, 0.0f)), 1.0f, 1e-6f);
    EXPECT_NEAR(fcd_tri_dist_sq(a, b, c, fcd_f3(0.5f, -0.5f, 0.0f)), 0.25f, 1e-6f);
    EXPECT_NEAR(fcd_tri_dist_sq_bounded(a, b, c, fcd_f3(0.25f, 0.25f, 0.5f), 0.30f), 0.25f, 1e-6f);
    EXPECT_TRUE(fcd_tri_dist_sq_bounded(a, b, c, fcd_f3(0.25f, 0.25f, 0.5f), 0.10f) > 1e10f);

    // A rejected plane must never enter Top-K, even when r*r > 1e20f.
    const float bigR2 = 0x1p70f;
    const FcdF3 outside = fcd_f3(0.25f, 0.25f, 0x1p36f);
    const FcdF3 inside = fcd_f3(0.25f, 0.25f, 0x1p34f);
    EXPECT_TRUE(fcd_tri_dist_sq_bounded(a, b, c, outside, bigR2) >= bigR2);
    EXPECT_TRUE(fcd_tri_dist_sq_bounded_branchless(a, b, c, outside, bigR2) >= bigR2);
    EXPECT_TRUE(fcd_tri_dist_sq_bounded(a, b, c, inside, bigR2) == 0x1p68f);
    EXPECT_TRUE(fcd_tri_dist_sq_bounded_branchless(a, b, c, inside, bigR2) == 0x1p68f);

    // PR #23 collapsed triangle (coincident corners reduce face to segment) in all 6 corner orders
    const FcdF3 c0 = fcd_f3(0.0f, 0.0f, 0.0f);
    const FcdF3 c1 = fcd_f3(0.02f, 0.0f, 0.0f);
    const FcdF3 cp = fcd_f3(0.008f, 0.0f, 0.001f);
    const FcdF3 perms[6][3] = {
        {c0, c0, c1}, {c0, c1, c0}, {c1, c0, c0},
        {c1, c1, c0}, {c1, c0, c1}, {c0, c1, c1},
    };
    for (const auto& tri : perms) {
        EXPECT_NEAR(fcd_tri_dist_sq(tri[0], tri[1], tri[2], cp), 1.0e-6f, 1e-8f);
        EXPECT_NEAR(fcd_tri_dist_sq_branchless(tri[0], tri[1], tri[2], cp), 1.0e-6f, 1e-8f);
        EXPECT_NEAR(fcd_tri_dist_sq_bounded(tri[0], tri[1], tri[2], cp, 1.0e-4f), 1.0e-6f, 1e-8f);
        EXPECT_NEAR(fcd_tri_dist_sq_bounded_branchless(tri[0], tri[1], tri[2], cp, 1.0e-4f), 1.0e-6f, 1e-8f);
    }

    // A fused cross product of identical diagonal vectors can be nonzero.
    // The closest point is the midpoint, with offset (0.3, -0.3, 0) mm.
    const FcdF3 diagonal = fcd_f3(0.02f, 0.02f, 0.02f);
    const FcdF3 query = fcd_f3(0.0103f, 0.0097f, 0.0100f);
    const FcdF3 collapsed[6][3] = {
        {c0, c0, diagonal}, {c0, diagonal, c0}, {diagonal, c0, c0},
        {diagonal, diagonal, c0}, {diagonal, c0, diagonal}, {c0, diagonal, diagonal},
    };
    for (const auto& tri : collapsed) {
        const float d = fcd_tri_dist_sq_bounded_branchless(tri[0], tri[1], tri[2], query, 1.0e-6f);
        EXPECT_TRUE(std::fabs(d - 1.8e-7f) < 1.0e-11f);
    }

    // Corners (nearly) on a line: the cross product is rounding noise and must not serve as the normal.
    auto segment = [](const double* q, const FcdF3& s, const FcdF3& e) {
        const double d[3] = {double(e.x) - s.x, double(e.y) - s.y, double(e.z) - s.z}, w[3] = {q[0] - s.x, q[1] - s.y, q[2] - s.z};
        const double len = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        const double t = std::fmin(1.0, std::fmax(0.0, (w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / len));
        return std::sqrt(std::pow(w[0] - t * d[0], 2) + std::pow(w[1] - t * d[1], 2) + std::pow(w[2] - t * d[2], 2));
    };
    uint32_t seed = 1u;
    auto random = [&seed]() { seed = seed * 1664525u + 1013904223u; return static_cast<float>(seed >> 8) / 8388608.0f - 1.0f; };
    for (int i = 0; i < 3000; ++i) {
        const float thin = i % 3 ? std::pow(10.0f, -5.0f - static_cast<float>(i % 7)) : 0.0f, along = 0.1f + 0.8f * std::fabs(random());
        const FcdF3 s = fcd_f3(random(), random(), random()), dir = fcd_f3(random(), random(), random());
        const FcdF3 e = s + dir, m = s + dir * along + fcd_f3(random(), random(), random()) * thin;
        const FcdF3 q = s + dir * random() + fcd_f3(random(), random(), random()) * 0.1f;
        const double qd[3] = {q.x, q.y, q.z};
        const double want = std::fmin(segment(qd, s, e), std::fmin(segment(qd, s, m), segment(qd, m, e)));
        const float length = std::sqrt(fcd_dot(dir, dir)), r2 = static_cast<float>(want * want) * 1.1f + 1.0e-6f;
        const FcdF3 corner[5] = {s, m, e, s, m};
        for (int k = 0; k < 3; ++k) {
            const FcdF3 *f = corner + k;
            EXPECT_NEAR(std::sqrt(fcd_tri_dist_sq(f[0], f[1], f[2], q)), want, 2.0e-5f * length + 1.0e-6f);
            EXPECT_NEAR(std::sqrt(fcd_tri_dist_sq_branchless(f[0], f[1], f[2], q)), want, 2.0e-5f * length + 1.0e-6f);
            EXPECT_NEAR(std::sqrt(fcd_tri_dist_sq_bounded(f[0], f[1], f[2], q, r2)), want, 2.0e-5f * length + 1.0e-6f);
            EXPECT_NEAR(std::sqrt(fcd_tri_dist_sq_bounded_branchless(f[0], f[1], f[2], q, r2)), want, 2.0e-5f * length + 1.0e-6f);
        }
    }

    // A face of about 10 nm: scaling by a power of two changes no rounding, unless a product underflows on the way.
    for (int i = 0; i < 1000; ++i) {
        const float tiny = 0x1p-27f, r2 = 16.0f;
        const FcdF3 a = fcd_f3(random(), random(), random()), b = fcd_f3(random(), random(), random());
        const FcdF3 c = fcd_f3(random(), random(), random()), q = fcd_f3(random(), random(), random());
        const FcdF3 ta = a * tiny, tb = b * tiny, tc = c * tiny, tq = q * tiny;
        const float back = 1.0f / (tiny * tiny);
        EXPECT_NEAR(fcd_tri_dist_sq(ta, tb, tc, tq) * back, fcd_tri_dist_sq(a, b, c, q), 1.0e-5f);
        EXPECT_NEAR(fcd_tri_dist_sq_branchless(ta, tb, tc, tq) * back, fcd_tri_dist_sq_branchless(a, b, c, q), 1.0e-5f);
        EXPECT_NEAR(fcd_tri_dist_sq_bounded(ta, tb, tc, tq, r2 / back) * back, fcd_tri_dist_sq_bounded(a, b, c, q, r2), 1.0e-5f);
        EXPECT_NEAR(fcd_tri_dist_sq_bounded_branchless(ta, tb, tc, tq, r2 / back) * back,
                    fcd_tri_dist_sq_bounded_branchless(a, b, c, q, r2), 1.0e-5f);
    }

    // Nearly parallel 5mm cloth edges separated by 1mm at ~0.5 deg (PR #10/#15) + large world offset (PR #40)
    const FcdF3 shift = fcd_f3(1024.0f, -512.0f, 256.0f);
    const FcdF3 p1 = fcd_f3(0.0f, 0.0f, 0.0f) + shift;
    const FcdF3 d1 = fcd_f3(0.005f, 0.0f, 0.0f);
    const float aLen2 = fcd_dot(d1, d1);
    const float ang = 0.0087266f; // ~0.5 deg
    const FcdF3 p2 = fcd_f3(0.002f, 0.001f, -0.00002f) + shift;
    const FcdF3 d2 = fcd_f3(0.005f * std::cos(ang), 0.0f, 0.005f * std::sin(ang));
    const float eLen2 = fcd_dot(d2, d2);
    const float d2St = fcd_edge_dist_sq_st(p1, d1, aLen2, 1.0f / aLen2, p2, d2, eLen2, 1.0f / eLen2);
    // True closest distance is ~0.001 (d^2 ~= 1e-6), NOT endpoints (~5e-6) and unaffected by world shift.
    EXPECT_NEAR(d2St, 1.0e-6f, 2.0e-7f);

    // Two 10 m edges cross at their midpoints in XY at 0.01 degrees, 1 mm apart in Z.
    // The Gram determinant rounds to zero in FP32, which selects an endpoint instead.
    const FcdF3 nearStart = fcd_f3(-5.0f, 0.0f, 0.0f);
    const FcdF3 nearDir = fcd_f3(10.0f, 0.0f, 0.0f);
    const FcdF3 nearA = fcd_f3(-5.0f, -0.000872665f, 0.001f);
    const FcdF3 nearB = fcd_f3( 5.0f,  0.000872665f, 0.001f);
    EXPECT_NEAR(fcd_edge_dist_sq_bvh(nearStart, nearDir, 100.0f, 0.01f, nearA, nearB), 1.0e-6f, 1.0e-9f);

    // Orthogonal crossing edges at z separation 0.003
    const FcdF3 q1a = fcd_f3(0.0f, 0.0f, 0.0f);
    const FcdF3 q1d = fcd_f3(1.0f, 0.0f, 0.0f);
    const FcdF3 q2a = fcd_f3(0.5f, -0.5f, 0.003f);
    const FcdF3 q2b = fcd_f3(0.5f, 0.5f, 0.003f);
    EXPECT_NEAR(fcd_edge_dist_sq_bvh(q1a, q1d, 1.0f, 1.0f, q2a, q2b), 9.0e-6f, 1e-8f);

    // Both edges have length 2h. The closest point on the horizontal
    // edge is its midpoint even when the vertical edge starts above it.
    EXPECT_TRUE(fcd_edge_inv_len_sq(0.0f) == 0.0f);
    for (float h : {0x1p-22f, 0x1p-20f, 1.0f}) {
        const FcdF3 start = fcd_f3(-h, 0.0f, 0.0f);
        const FcdF3 dx = fcd_f3(2*h, 0.0f, 0.0f);
        const FcdF3 dy = fcd_f3(0.0f, 2*h, 0.0f);
        const float len2 = fcd_dot(dx, dx);
        const float inv = fcd_edge_inv_len_sq(len2);
        for (float y : {-h, 0.0f, h/4, h}) {
            const FcdF3 other = fcd_f3(0.0f, y, 0.0f);
            const float expected = y > 0.0f ? y*y : 0.0f;
            const float mesh = fcd_edge_dist_sq_branchless(start, dx, len2, inv, other, dy);
            const float bvh = fcd_edge_dist_sq_bvh(start, dx, len2, inv, other, other + dy);
            EXPECT_TRUE(std::fabs(mesh - expected) <= 1.0e-6f * len2);
            EXPECT_TRUE(std::fabs(bvh - expected) <= 1.0e-6f * len2);
        }
    }

    // Fast EE cycles through every (neighbor pair, secondary slot) combination.
    for (uint32_t slots : {4u, 8u}) {
        uint32_t seen[3] = {};
        for (uint32_t step = 0; step < 3u * (slots - 1u); ++step) {
            const uint32_t slot = fcd_st_ee_secondary_slot(step, slots, true);
            EXPECT_TRUE(slot > 0u && slot < slots);
            if (slot < slots) seen[step % 3u] |= 1u << slot;
            EXPECT_TRUE(fcd_st_ee_secondary_slot(step, slots, false) == 1u + step % (slots - 1u));
        }
        for (auto mask : seen) EXPECT_TRUE(mask == (1u << slots) - 2u);
    }
    EXPECT_TRUE(fcd_st_fast_wing_seed(CORE_INVALID_ID, 5u, 9u) == 5u);
    EXPECT_TRUE(fcd_st_fast_wing_seed(8u, 5u, 9u) == 5u);
    EXPECT_TRUE(fcd_st_fast_wing_seed(5u, 5u, 9u) == 9u);
    EXPECT_TRUE(fcd_st_fast_wing_seed(5u, 5u, CORE_INVALID_ID) == 5u);
    EXPECT_TRUE(fcd_st_fast_wing_seed(5u, CORE_INVALID_ID, CORE_INVALID_ID) == CORE_INVALID_ID);

    // PR #17 reservoir slot stays in [0, slot]
    for (uint32_t s = 8u; s < 64u; ++s) {
        const uint32_t r = fcd_st_reservoir_slot(123u + s, 7u, s);
        EXPECT_TRUE(r <= s);
    }

    // Degenerate point triangle & zero-length edges
    const FcdF3 zeroPt = fcd_f3(0.0f, 0.0f, 0.0f);
    EXPECT_NEAR(fcd_tri_dist_sq(zeroPt, zeroPt, zeroPt, fcd_f3(0.0f, 0.0f, 2.0f)), 4.0f, 1e-6f);
    EXPECT_NEAR(fcd_tri_dist_sq_branchless(zeroPt, zeroPt, zeroPt, fcd_f3(0.0f, 0.0f, 2.0f)), 4.0f, 1e-6f);
    EXPECT_NEAR(fcd_tri_dist_sq_bounded(zeroPt, zeroPt, zeroPt, fcd_f3(0.0f, 0.0f, 2.0f), 10.0f), 4.0f, 1e-6f);
    EXPECT_NEAR(fcd_edge_dist_sq_st(zeroPt, zeroPt, 0.0f, 0.0f, fcd_f3(0.0f, 3.0f, 0.0f), zeroPt, 0.0f, 0.0f), 9.0f, 1e-6f);
    EXPECT_NEAR(fcd_edge_dist_sq_bvh(zeroPt, zeroPt, 0.0f, 0.0f, fcd_f3(0.0f, 3.0f, 0.0f), fcd_f3(0.0f, 3.0f, 0.0f)), 9.0f, 1e-6f);

    // Scalar-register sorted Top-4 caches (FcdStTop4 + FcdStVtTop4)
    FcdStTop4 eeTop;
    eeTop.init(1.0f);
    eeTop.insert(10, 0.5f);
    eeTop.insert(11, 0.2f);
    eeTop.insert(12, 0.4f);
    eeTop.insert(13, 0.3f);
    eeTop.insert(14, 0.1f);
    EXPECT_TRUE(!eeTop.contains(10));
    EXPECT_TRUE(eeTop.contains(14));
    EXPECT_TRUE(eeTop.id0 == 14 && eeTop.id1 == 11 && eeTop.id2 == 13 && eeTop.id3 == 12);
    EXPECT_NEAR(eeTop.d3, 0.4f, 1e-7f);

    FcdStVtTop4 vtTop;
    vtTop.init(1.0f);
    vtTop.insert(100, 0.1f, true);
    vtTop.insert(200, 0.2f, false);
    vtTop.promoteNonLocal();
    EXPECT_TRUE(vtTop.id0 == 200 && !vtTop.l0 && vtTop.id1 == 100 && vtTop.l1);

    const float bestD2[4] = { 0.1f, 0.4f, 0.2f, 0.3f };
    EXPECT_TRUE(fcd_bvh8_worst_idx_4(bestD2) == 1u);
    EXPECT_TRUE(fcd_bvh8_worst_idx_k(bestD2, 4) == 1u);
}

static void testBvhWorstDistanceSelection() {
    using namespace metal_mirror;
    auto check = [](const float* d, uint32_t k) {
        // Previous index-only reduction: retain its exact tie and NaN behavior.
        uint32_t expected = 0u;
        if (k == 4u) {
            const uint32_t w0 = d[1] > d[0] ? 1u : 0u;
            const uint32_t w1 = d[3] > d[2] ? 3u : 2u;
            expected = d[w1] > d[w0] ? w1 : w0;
        } else {
            for (uint32_t i = 1u; i < k; ++i) {
                if (d[i] > d[expected]) expected = i;
            }
        }
        float worst = -1.0f;
        const uint32_t actual = k == 4u ? fcd_bvh8_worst_idx_4(d, worst)
                                         : fcd_bvh8_worst_idx_k(d, k, worst);
        EXPECT_TRUE(actual == expected);
        EXPECT_TRUE(std::memcmp(&worst, d + expected, sizeof(float)) == 0);
    };
    const float values[] = {0.0f, -0.0f, 0.25f, 1.0f,
        std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()};
    float d[16];
    for (float a : values) for (float b : values)
        for (float c : values) for (float e : values) {
            d[0] = a; d[1] = b; d[2] = c; d[3] = e;
            check(d, 4u);
        }
    uint32_t seed = 16943u;
    for (uint32_t k : {8u, 12u, 16u}) {
        for (uint32_t sample = 0u; sample < 2048u; ++sample) {
            for (uint32_t i = 0u; i < k; ++i) {
                seed = seed * 1664525u + 1013904223u;
                d[i] = sample & 1u ? float((seed >> 16u) & 31u) * 0.125f
                                   : values[(seed >> 16u) % 6u];
            }
            check(d, k);
        }
    }
}

static void testMeshletHintPriorities() {
    using fcd::meshlet_detail::msEncodeHint;
    using fcd::meshlet_detail::msDecodeHint;
    auto check = [](uint32_t id, uint32_t step) {
        const uint32_t key = msEncodeHint(id, step);
        EXPECT_TRUE(msDecodeHint(key, step) == id);
        EXPECT_TRUE((key == UINT32_MAX) == (id == UINT32_MAX));
    };
    uint32_t seed = 0x27182818u;
    for (uint32_t i = 0u; i < 1048576u; ++i) {
        seed = seed * 1664525u + 1013904223u;
        check(seed, i);
    }
    for (uint32_t phase = 0u; phase < 32u; ++phase) {
        for (uint32_t step : {phase, UINT32_MAX - phase}) {
            for (uint32_t id : {0u, 1u, 2u, 0x7ffffffeu, 0x7fffffffu, UINT32_MAX - 1u, UINT32_MAX}) {
                check(id, step);
            }
            // Atomic minimum is independent of write order and leaves an empty
            // slot intact until a valid hint arrives.
            const uint32_t ids[] = {17u, 3u, 17u, 0u, UINT32_MAX - 1u, 91u};
            uint32_t forward = UINT32_MAX, reverse = UINT32_MAX;
            for (uint32_t id : ids) {
                const uint32_t key = msEncodeHint(id, step);
                if (key < forward) forward = key;
            }
            for (unsigned i = 6u; i > 0u; --i) {
                const uint32_t key = msEncodeHint(ids[i - 1u], step);
                if (key < reverse) reverse = key;
            }
            EXPECT_TRUE(forward == reverse);
            const uint32_t selected = msDecodeHint(forward, step);
            bool present = false;
            for (uint32_t id : ids) present |= selected == id;
            EXPECT_TRUE(present);
        }
    }
}

static void testMeshletBuild() {
    // Two disjoint 2x2 quads with long edges (0.1m >> 2 * 0.0075m) to exercise virtual samples
    const float pos[8 * 3] = {
        0.0f, 0.0f, 0.0f,  0.1f, 0.0f, 0.0f,  0.0f, 0.0f, 0.1f,  0.1f, 0.0f, 0.1f,
        0.0f, 0.02f, 0.0f, 0.1f, 0.02f, 0.0f, 0.0f, 0.02f, 0.1f, 0.1f, 0.02f, 0.1f,
    };
    const uint32_t faces[4 * 3] = {
        0, 2, 1,  1, 2, 3,
        4, 6, 5,  5, 6, 7,
    };
    FcdCoreMesh* mesh = fcd_core_mesh_create(pos, 8, faces, 4, nullptr, 0, 0);
    EXPECT_TRUE(mesh != nullptr);
    const FcdCoreMeshView mv = fcd_core_mesh_view(mesh);

    for (int32_t hr : {0, 1, FCD_MESHLET_HIGH_RECALL_SPATIAL}) {
        FcdCoreMeshletData* md = fcd_core_meshlet_build(
            pos, mv.vertex_count, faces, mv.face_count, mv.edges, mv.edge_count,
            mv.face_edges, mv.vert_adj8, mv.edge_adj8, mv.comp_ids,
            mv.avg_edge_len, 0.0075f, hr, 0
        );
        EXPECT_TRUE(md != nullptr);
        const FcdCoreMeshletView v = fcd_core_meshlet_view(md);
        EXPECT_TRUE(v.vertex_count == 8u && v.face_count == 4u && v.edge_count == 10u);
        EXPECT_TRUE(v.meshlet_count == 2u && v.slot_count == 64u);
        EXPECT_TRUE(v.virt_sample_count > 0u && v.total_query_count == v.vertex_count + v.virt_sample_count);
        EXPECT_TRUE(v.query_cluster_count > 0u && v.cluster_spans != nullptr);
        EXPECT_TRUE(v.virt_sample_info != nullptr);
        EXPECT_TRUE((v.reord_edge_adj_extra4 != nullptr) == (hr != 0));
        EXPECT_TRUE((v.reord_edge_crease4 != nullptr) == (hr != 0));
        EXPECT_TRUE(v.high_recall == (hr != 0 ? 1u : 0u));
        EXPECT_TRUE((v.reord_vert_crease8 != nullptr) == (hr == 1));

        // Every original vertex appears once in reord_to_orig_v
        std::vector<bool> seenV(8, false);
        for (uint32_t i = 0; i < v.vertex_count; ++i) {
            EXPECT_TRUE(v.reord_to_orig_v[i] < 8u);
            if (v.reord_to_orig_v[i] < 8u) seenV[v.reord_to_orig_v[i]] = true;
        }
        for (bool b : seenV) EXPECT_TRUE(b);

        // Cluster spans partition [0, total_query_count)
        uint32_t covered = 0u;
        for (uint32_t c = 0; c < v.query_cluster_count; ++c) {
            EXPECT_TRUE(v.cluster_spans[c * 2u] == covered);
            covered += v.cluster_spans[c * 2u + 1u];
        }
        EXPECT_TRUE(covered == v.total_query_count);

        fcd_core_meshlet_destroy(md);
    }

    // Error-return & NULL-safety checks
    const FcdCoreMeshletView nullView = fcd_core_meshlet_view(nullptr);
    EXPECT_TRUE(nullView.meshlet_count == 0u && nullView.reord_to_orig_v == nullptr);
    EXPECT_TRUE(nullView.reord_vert_crease8 == nullptr);
    EXPECT_TRUE(fcd_core_meshlet_build(pos, mv.vertex_count, faces, mv.face_count, mv.edges, mv.edge_count,
                                       mv.face_edges, mv.vert_adj8, mv.edge_adj8, mv.comp_ids,
                                       mv.avg_edge_len, 0.0f, 0, 0) == nullptr);
    EXPECT_TRUE(fcd_core_meshlet_build(pos, mv.vertex_count, faces, mv.face_count, mv.edges, mv.edge_count,
                                       mv.face_edges, mv.vert_adj8, mv.edge_adj8, mv.comp_ids,
                                       mv.avg_edge_len, std::numeric_limits<float>::quiet_NaN(), 0, 0) == nullptr);
    EXPECT_TRUE(fcd_core_meshlet_build(nullptr, mv.vertex_count, faces, mv.face_count, mv.edges, mv.edge_count,
                                       mv.face_edges, mv.vert_adj8, mv.edge_adj8, mv.comp_ids,
                                       mv.avg_edge_len, 0.0075f, 0, 0) == nullptr);
    const uint32_t badFaces[3] = { 0, 1, 99 };
    EXPECT_TRUE(fcd_core_meshlet_build(pos, mv.vertex_count, badFaces, 1, mv.edges, mv.edge_count,
                                       mv.face_edges, mv.vert_adj8, mv.edge_adj8, mv.comp_ids,
                                       mv.avg_edge_len, 0.0075f, 0, 0) == nullptr);

    // Empty regular-high meshes still own one sentinel row.
    for (int32_t hr : {0, 1, FCD_MESHLET_HIGH_RECALL_SPATIAL}) {
        FcdCoreMeshletData* emptyMd = fcd_core_meshlet_build(
            nullptr, 0, nullptr, 0, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0.01f, 0.0075f, hr, 0
        );
        EXPECT_TRUE(emptyMd != nullptr);
        const FcdCoreMeshletView ev = fcd_core_meshlet_view(emptyMd);
        EXPECT_TRUE(ev.meshlet_count == 0u && ev.slot_count == 32u && ev.total_query_count == 0u);
        EXPECT_TRUE((ev.reord_vert_crease8 != nullptr) == (hr == 1));
        if (ev.reord_vert_crease8) {
            for (int j = 0; j < 8; ++j) EXPECT_TRUE(ev.reord_vert_crease8[j] == CORE_INVALID_ID);
        }
        fcd_core_meshlet_destroy(emptyMd);
    }

    fcd_core_mesh_destroy(mesh);
}

// N x N sheet, rows of vertices in order or randomly renumbered (Fisher-Yates, fixed LCG).
static void makeSheet(int n, bool shuffle, std::vector<float>& pos, std::vector<uint32_t>& faces) {
    const uint32_t vCount = static_cast<uint32_t>(n * n);
    std::vector<uint32_t> id(vCount);
    for (uint32_t i = 0; i < vCount; ++i) id[i] = i;
    uint32_t state = 12345u;
    for (uint32_t i = vCount - 1; shuffle && i > 0; --i) {
        state = state * 1664525u + 1013904223u;
        std::swap(id[i], id[state % (i + 1)]);
    }
    pos.assign(static_cast<size_t>(vCount) * 3, 0.0f);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t o = static_cast<size_t>(id[static_cast<size_t>(j * n + i)]) * 3;
            pos[o] = 0.01f * static_cast<float>(i);
            pos[o + 2] = 0.01f * static_cast<float>(j);
        }
    }
    faces.clear();
    for (int j = 0; j + 1 < n; ++j) {
        for (int i = 0; i + 1 < n; ++i) {
            const uint32_t a = id[static_cast<size_t>(j * n + i)], b = id[static_cast<size_t>(j * n + i + 1)];
            const uint32_t c = id[static_cast<size_t>((j + 1) * n + i)], d = id[static_cast<size_t>((j + 1) * n + i + 1)];
            faces.insert(faces.end(), { a, c, b, b, c, d });
        }
    }
}

using CreaseRows = std::vector<std::vector<uint32_t>>;

struct CreaseTable {
    CreaseRows rows;  // Original vertex -> original face IDs, in priority order.
    uint32_t slotCount = 0;
    uint32_t maxUsedSlot = 0;
    bool reordered = false;
};

// Validate the raw rows before mapping either index space back to the caller's IDs.
static CreaseTable checkVertCrease8(const fcd::CollisionMesh& mesh) {
    auto build = [&] {
        return fcd_core_meshlet_build(
            mesh.restPositions.data(), mesh.vertexCount, mesh.faces.data(), mesh.faceCount,
            mesh.edges.data(), mesh.edgeCount, mesh.faceEdges.data(), mesh.vertAdj8.data(),
            mesh.edgeAdj8.data(), mesh.compIds.data(), mesh.avgEdgeLen, 0.0075f, 1, 0
        );
    };
    auto* first = build();
    auto* second = build();
    const auto v = fcd_core_meshlet_view(first);
    const auto w = fcd_core_meshlet_view(second);
    CreaseTable result;
    result.rows.resize(mesh.vertexCount);
    result.slotCount = v.slot_count;
    EXPECT_TRUE(v.reord_vert_crease8 && w.reord_vert_crease8);
    if (v.reord_vert_crease8 && w.reord_vert_crease8) {
        EXPECT_TRUE(std::equal(v.reord_vert_crease8, v.reord_vert_crease8 + size_t(mesh.vertexCount) * 8,
                               w.reord_vert_crease8));
        for (uint32_t rv = 0; rv < mesh.vertexCount; ++rv) {
            const uint32_t ov = v.reord_to_orig_v[rv];
            result.reordered |= ov != rv;
            auto& row = result.rows[ov];
            bool ended = false;
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t slot = v.reord_vert_crease8[size_t(rv) * 8 + j];
                if (slot == CORE_INVALID_ID) { ended = true; continue; }
                EXPECT_TRUE(!ended && slot < v.slot_count);
                if (slot >= v.slot_count) continue;
                EXPECT_TRUE(slot % 32 < v.meshlet_face_count[slot / 32]);
                const uint32_t* fv = v.meshlet_face_reord_verts + size_t(slot) * 4;
                EXPECT_TRUE(fv[3] < mesh.faceCount);
                if (fv[3] >= mesh.faceCount) continue;
                EXPECT_TRUE(fv[0] != rv && fv[1] != rv && fv[2] != rv);
                EXPECT_TRUE(mesh.compIds[ov] == mesh.compIds[mesh.faces[size_t(fv[3]) * 3]]);
                EXPECT_TRUE(std::find(row.begin(), row.end(), fv[3]) == row.end());
                result.maxUsedSlot = std::max(result.maxUsedSlot, slot);
                row.push_back(fv[3]);
            }
        }
    }
    fcd_core_meshlet_destroy(second);
    fcd_core_meshlet_destroy(first);
    return result;
}

static void testMeshletVertCrease8() {
    const float pos[] = {0,0,0, 0.005f,0,0, 0,0.005f,0, 0.005f,0.005f,0, 0,0.010f,0};
    const uint32_t faces[] = {0,1,2, 2,1,3, 2,3,4};
    const auto hinge = checkVertCrease8(fcd::CollisionMesh(pos, 4, faces, 2));
    EXPECT_TRUE((hinge.rows == CreaseRows{{1}, {}, {}, {0}}));
    const auto fan = checkVertCrease8(fcd::CollisionMesh(pos, 5, faces, 3));
    EXPECT_TRUE((fan.rows == CreaseRows{{1, 2}, {2}, {}, {0}, {1, 0}}));
    const auto noEdges = checkVertCrease8(fcd::CollisionMesh(pos, 5, faces, 3, nullptr, 0, true));
    EXPECT_TRUE(noEdges.rows == CreaseRows(5));
    // An incomplete explicit edge list can isolate both opposite corners.
    const uint32_t sharedOnly[] = {1, 2};
    const auto partial = checkVertCrease8(fcd::CollisionMesh(pos, 4, faces, 2, sharedOnly, 1, true));
    EXPECT_TRUE(partial.rows == CreaseRows(4));

    // All three triangles share edge 0-1. Face 2 is closer to the seed than face 1,
    // so opposite corner 2 must see the other two wings in slot order (2, 1).
    const float wings[] = {0,0,0, 0.005f,0,0, 0,0.005f,0, 0,-0.005f,0, 0,0.004f,0.001f};
    const uint32_t shared[] = {0,1,2, 1,0,3, 0,1,4};
    const auto nonManifold = checkVertCrease8(fcd::CollisionMesh(wings, 5, shared, 3));
    EXPECT_TRUE((nonManifold.rows == CreaseRows{{}, {}, {2, 1}, {0, 2}, {0, 1}}));
    const uint32_t repeated[] = {0,1,2, 1,0,3, 2,1,0};
    const auto sameCorner = checkVertCrease8(fcd::CollisionMesh(wings, 4, repeated, 3));
    EXPECT_TRUE((sameCorner.rows == CreaseRows{{}, {}, {1}, {0, 2}}));

    // Only the tenth neighbor connects the center to the extra triangle.
    std::vector<float> points{0, 0, 0};
    std::vector<uint32_t> tris;
    for (uint32_t i = 0; i < 10; ++i) {
        const float angle = 0.62831853f * i;
        points.insert(points.end(), {0.005f * std::cos(angle), 0.005f * std::sin(angle), 0});
        tris.insert(tris.end(), {0, i + 1, (i + 1) % 10 + 1});
    }
    points.insert(points.end(), {0.008f,0,0, 0.008f,-0.005f,0});
    tris.insert(tris.end(), {10, 11, 12});
    const fcd::CollisionMesh wide(points.data(), 13, tris.data(), 11);
    EXPECT_TRUE(std::find(wide.vertAdj8.begin(), wide.vertAdj8.begin() + 8, 10u) == wide.vertAdj8.begin() + 8);
    EXPECT_TRUE(checkVertCrease8(wide).rows[0] == std::vector<uint32_t>{10});

    // Nine wings outrank the spare face 10. Reverse the input edges so the cap
    // keeps the last eight wings in descending face ID order.
    for (uint32_t i = 1; i <= 9; ++i) tris.insert(tris.end(), {i + 1, i, 11});
    const fcd::CollisionMesh capped(points.data(), 13, tris.data(), 20);
    std::vector<uint32_t> reversed(capped.edges.rbegin(), capped.edges.rend());
    const auto reverseOrder = checkVertCrease8(fcd::CollisionMesh(
        points.data(), 13, tris.data(), 20, reversed.data(), capped.edgeCount, true));
    EXPECT_TRUE((reverseOrder.rows[0] == std::vector<uint32_t>{19, 18, 17, 16, 15, 14, 13, 12}));

    for (bool irregular : {false, true}) {
        makeSheet(12, irregular, points, tris);
        if (irregular) {
            // Flip every third diagonal in the renumbered sheet to vary the valence.
            for (size_t i = 0; i < tris.size(); i += 18) {
                const uint32_t b = tris[i + 2], d = tris[i + 5];
                tris[i + 2] = d;
                tris[i + 3] = tris[i];
                tris[i + 4] = d;
                tris[i + 5] = b;
            }
        }
        const auto sheet = checkVertCrease8(fcd::CollisionMesh(
            points.data(), static_cast<uint32_t>(points.size() / 3),
            tris.data(), static_cast<uint32_t>(tris.size() / 3)));
        EXPECT_TRUE(sheet.reordered);
        EXPECT_TRUE(std::any_of(sheet.rows.begin(), sheet.rows.end(), [](const auto& row) { return row.size() == 8; }));
    }
}

static void testMeshletWideCreaseSlots() {
    // Each disconnected hinge consumes a separate 32-slot meshlet. The last one
    // starts at slot 65536 even though all original vertex and face IDs fit in 16 bits.
    constexpr uint32_t count = 2049;
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    for (uint32_t i = 0; i < count; ++i) {
        const float x = 0.02f * i;
        pos.insert(pos.end(), {x,0,0, x+0.005f,0,0, x,0.005f,0, x+0.005f,0.005f,0});
        const uint32_t a = 4 * i;
        faces.insert(faces.end(), {a, a+1, a+2, a+2, a+1, a+3});
    }
    const fcd::CollisionMesh mesh(pos.data(), 4 * count, faces.data(), 2 * count);
    EXPECT_TRUE(mesh.vertexCount <= UINT16_MAX && mesh.faceCount <= UINT16_MAX);
    const auto table = checkVertCrease8(mesh);
    EXPECT_TRUE(table.slotCount == 32 * count && table.maxUsedSlot == 65537u);
    for (uint32_t i = 0; i < count; ++i) {
        EXPECT_TRUE(table.rows[4 * i] == std::vector<uint32_t>{2 * i + 1});
        EXPECT_TRUE(table.rows[4 * i + 1].empty() && table.rows[4 * i + 2].empty());
        EXPECT_TRUE(table.rows[4 * i + 3] == std::vector<uint32_t>{2 * i});
    }
}

// Every table of the renumbered copy, mapped back through the perms, equals the mesh's own.
static void expectStRemapMatches(const fcd::CollisionMesh& m, const fcd::StRemap& r) {
    auto isPerm = [](const std::vector<uint32_t>& p, uint32_t n) {
        std::vector<bool> seen(n, false);
        if (p.size() != n) return false;
        for (uint32_t x : p) {
            if (x >= n || seen[x]) return false;
            seen[x] = true;
        }
        return true;
    };
    EXPECT_TRUE(isPerm(r.vertPerm, m.vertexCount));
    EXPECT_TRUE(isPerm(r.facePerm, m.faceCount));
    EXPECT_TRUE(isPerm(r.edgePerm, m.edgeCount));
    auto back = [](const std::vector<uint32_t>& perm, uint32_t id) { return id == UINT32_MAX ? id : perm[id]; };
    auto sameTable = [&](const std::vector<uint32_t>& mine, const std::vector<uint32_t>& rowPerm,
                         const std::vector<uint32_t>& valPerm, const std::vector<uint32_t>& theirs, size_t stride) {
        if (mine.size() != theirs.size()) return false;
        for (size_t n = 0; n < rowPerm.size(); ++n) {
            for (size_t k = 0; k < stride; ++k) {
                if (back(valPerm, mine[n * stride + k]) != theirs[rowPerm[n] * stride + k]) return false;
            }
        }
        return true;
    };
    EXPECT_TRUE(sameTable(r.faces, r.facePerm, r.vertPerm, m.faces, 3));
    EXPECT_TRUE(sameTable(r.edges, r.edgePerm, r.vertPerm, m.edges, 2));
    EXPECT_TRUE(sameTable(r.faceEdges, r.facePerm, r.edgePerm, m.faceEdges, 3));
    EXPECT_TRUE(sameTable(r.vertFace2, r.vertPerm, r.facePerm, m.vertFace2, 2));
    EXPECT_TRUE(sameTable(r.vertGraph8, r.vertPerm, r.vertPerm, m.vertGraph8, 8));
    EXPECT_TRUE(sameTable(r.vertAdj8, r.vertPerm, r.vertPerm, m.vertAdj8, 8));
    EXPECT_TRUE(sameTable(r.faceAdj4, r.facePerm, r.facePerm, m.faceAdj4, 4));
    EXPECT_TRUE(sameTable(r.edgeAdj8, r.edgePerm, r.edgePerm, m.edgeAdj8, 8));
    // vertAdjFull: same 1-ring per vertex, overflow lists included.
    EXPECT_TRUE(r.vertAdjFull.size() == m.vertAdjFull.size());
    auto ring = [](const std::vector<uint32_t>& t, uint32_t v) {
        std::vector<uint32_t> out;
        for (size_t k = 0; k < 8; ++k) {
            const uint32_t x = t[static_cast<size_t>(v) * 8 + k];
            if (x == UINT32_MAX) continue;
            if (k == 7 && (x & 0x80000000u) != 0u) {
                const size_t off = x & 0x7fffffffu;
                for (uint32_t i = 1; i <= t[off]; ++i) out.push_back(t[off + i]);
            } else {
                out.push_back(x);
            }
        }
        return out;
    };
    bool ringsMatch = true;
    for (uint32_t n = 0; n < m.vertexCount; ++n) {
        std::vector<uint32_t> mine = ring(r.vertAdjFull, n);
        for (uint32_t& x : mine) x = r.vertPerm[x];
        ringsMatch = ringsMatch && mine == ring(m.vertAdjFull, r.vertPerm[n]);
    }
    EXPECT_TRUE(ringsMatch);
}

static void testStRemap() {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeSheet(40, false, pos, faces);
    const fcd::CollisionMesh ordered(pos.data(), 1600u, faces.data(), static_cast<uint32_t>(faces.size() / 3));
    EXPECT_TRUE(!ordered.wantsStRemap());

    makeSheet(40, true, pos, faces);
    const fcd::CollisionMesh shuffled(pos.data(), 1600u, faces.data(), static_cast<uint32_t>(faces.size() / 3));
    EXPECT_TRUE(shuffled.wantsStRemap());
    const fcd::StRemap r = shuffled.buildStRemap();
    expectStRemapMatches(shuffled, r);
    // The new order is spatially coherent: the edges join vertices close in ID again.
    double span = 0.0;
    for (size_t i = 0; i < r.edges.size(); i += 2) span += std::fabs(double(r.edges[i]) - double(r.edges[i + 1]));
    EXPECT_TRUE(span / double(r.edges.size() / 2) < 4.0 * std::sqrt(1600.0));

    makeSheet(31, true, pos, faces);   // 961 vertices: below the 1024-vertex floor
    const fcd::CollisionMesh small(pos.data(), 961u, faces.data(), static_cast<uint32_t>(faces.size() / 3));
    EXPECT_TRUE(!small.wantsStRemap());

    // A 12-triangle fan: the hub has 12 neighbors, so its vertAdjFull row spills into an overflow list.
    std::vector<float> fanPos = { 0.0f, 0.0f, 0.0f };
    std::vector<uint32_t> fanFaces;
    for (uint32_t i = 0; i < 12; ++i) {
        const float a = 6.2831853f * static_cast<float>(i) / 12.0f;
        fanPos.insert(fanPos.end(), { 0.01f * std::cos(a), 0.0f, 0.01f * std::sin(a) });
        fanFaces.insert(fanFaces.end(), { 0u, 1u + (i + 1) % 12, 1u + i });
    }
    const fcd::CollisionMesh fan(fanPos.data(), 13u, fanFaces.data(), 12u);
    EXPECT_TRUE(fan.vertAdjFull.size() > 13u * 8u);
    expectStRemapMatches(fan, fan.buildStRemap());
}

static void testDirectedVtOracleTieGroupScoring() {
    // Five faces at [1, 2, 3, 4, 4] mm with r = 10 mm (all four Top-4 slots have d < r/2 = 5 mm).
    // Reporting [0, 2, 3, 4] misses the strictly closer 2 mm face (ID 1); the two tied 4 mm faces
    // share one reference slot, so both Top-4 and Critical recall must be 3/4 (75%).
    const float r = 0.010f;
    const std::vector<std::pair<float, uint32_t>> hits = {
        { 0.001f * 0.001f, 0u },
        { 0.002f * 0.002f, 1u },
        { 0.003f * 0.003f, 2u },
        { 0.004f * 0.004f, 3u },
        { 0.004f * 0.004f, 4u },
    };
    const auto partial = fcd_directed_oracle::scoreQueryTopK(hits, { 0u, 2u, 3u, 4u }, r);
    EXPECT_TRUE(partial.totalTop4 == 4u && partial.hitTop4 == 3u);
    EXPECT_TRUE(partial.totalCrit == 4u && partial.hitCrit == 3u);

    // Replacing face 3 with its tied partner face 4 covers all 4 slots (100% Top-4 and Crit).
    const auto fullTie = fcd_directed_oracle::scoreQueryTopK(hits, { 0u, 1u, 2u, 4u }, r);
    EXPECT_TRUE(fullTie.totalTop4 == 4u && fullTie.hitTop4 == 4u);
    EXPECT_TRUE(fullTie.totalCrit == 4u && fullTie.hitCrit == 4u);

    // Duplicate reported IDs cannot credit a missing slot.
    const auto dup = fcd_directed_oracle::scoreQueryTopK(hits, { 0u, 0u, 2u, 3u }, r);
    EXPECT_TRUE(dup.totalTop4 == 4u && dup.hitTop4 == 3u);
    EXPECT_TRUE(dup.totalCrit == 4u && dup.hitCrit == 3u);
}

static void testBvh8HighRecallScheduling() {
    uint32_t step = 0u, detectCount = 0u, lastEven = 0u, lastEval = 0u, ping = 9u;
    float lastRadius = 0.0f;
    int32_t runCfl = -1, isOddCfl = -1;
    FcdBvh8Params faceU{}, edgeU{};

    // Step 0 (stride 2): cold start (predictScale == 0, ping == 0, runCfl == 0, isOddCfl == 0).
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        2u, 0.0075f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(step == 1u && detectCount == 1u && lastEven == 0u && lastEval == 0u);
    EXPECT_TRUE(ping == 0u && runCfl == 0 && isOddCfl == 0);
    EXPECT_TRUE(faceU.predictScale == 0.0f && edgeU.predictScale == 0.0f);
    EXPECT_TRUE(faceU.maxPairs == 1024u && edgeU.maxPairs == 2048u);

    // Step 1 (stride 2): intermediate odd CFL check step (detectCount stays 1, runCfl == 0, isOddCfl == 1).
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        2u, 0.0075f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(step == 2u && detectCount == 1u && lastEven == 0u && lastEval == 1u);
    EXPECT_TRUE(runCfl == 0 && isOddCfl == 1 && faceU.predictScale == 0.0f);

    // Step 2 (stride 2): scheduled full-window lookahead (predictScale == 0.5, ping == 1, runCfl == 1, isOddCfl == 0).
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        2u, 0.0075f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(step == 3u && detectCount == 2u && lastEven == 2u && lastEval == 2u);
    EXPECT_TRUE(ping == 1u && runCfl == 1 && isOddCfl == 0);
    EXPECT_TRUE(std::fabs(faceU.predictScale - 0.5f) < 1.0e-6f);
    EXPECT_TRUE(std::fabs(edgeU.predictScale - 0.5f) < 1.0e-6f);

    // Query-radius growth on an odd step forces an immediate cold reset and re-anchors phase at step 3.
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        2u, 0.010f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(step == 4u && detectCount == 1u && lastEven == 3u && lastEval == 3u);
    EXPECT_TRUE(ping == 0u && runCfl == 0 && isOddCfl == 0 && faceU.predictScale == 0.0f);

    // Step 4 is now 1 step after the re-anchored step 3, so it runs as an intermediate CFL step.
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        2u, 0.010f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(runCfl == 0 && isOddCfl == 1 && detectCount == 1u);

    // Simulate a 3-step detour through another backend (`step` jumps from 5 to 8): cold restart at step 8.
    step = 8u;
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        3u, 0.010f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(detectCount == 1u && lastEven == 8u && runCfl == 0 && isOddCfl == 0 && faceU.predictScale == 0.0f);

    // Stride 3: steps 9 and 10 are CFL reuse steps; step 11 extrapolates with predictScale = 2/3 and runCfl == 1.
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        3u, 0.010f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(runCfl == 0 && isOddCfl == 1);
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        3u, 0.010f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(runCfl == 0 && isOddCfl == 1);
    EXPECT_TRUE(fcd_core_prepare_bvh8_high_step(
        &step, &detectCount, &lastEven, &lastEval, &lastRadius,
        3u, 0.010f, 1024u, 2048u, &faceU, &edgeU, &ping, &runCfl, &isOddCfl) == 1);
    EXPECT_TRUE(runCfl == 1 && isOddCfl == 0 && detectCount == 2u && ping == 1u);
    EXPECT_TRUE(std::fabs(faceU.predictScale - (2.0f / 3.0f)) < 1.0e-6f);
}

int main() {
    testConfigAndScheduling();
    testMeshAndBvh8Geometry();
    testMeshletBuild();
    testMeshletVertCrease8();
    testMeshletWideCreaseSlots();
    testGpuMathPrimitives();
    testBvhWorstDistanceSelection();
    testMeshletHintPriorities();
    testStRemap();
    testDirectedVtOracleTieGroupScoring();
    testBvh8HighRecallScheduling();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    std::printf("All FastCollision core & GPU parity tests PASSED.\n");
    return 0;
}
