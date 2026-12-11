#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

#include "fcd_core.h"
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
    EXPECT_TRUE(fcd_core_choose_hash_buckets(200000, 300000) == 65536u);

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
    EXPECT_TRUE(fcd_core_will_skip_bvh8_step(0, 2) == 0);
    EXPECT_TRUE(fcd_core_will_skip_bvh8_step(1, 2) == 1);

    uint32_t bvhPing = 99;
    int32_t runCfl = -1;
    // Step 0: first detection -> ping 0, predictScale == 0.0, no CFL pass yet
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(&bvhStep, &bvhDetect, 2, 0.01f, 2048, 3072, &fu, &eu, &bvhPing, &runCfl) == 1);
    EXPECT_TRUE(bvhStep == 1u && bvhDetect == 1u && bvhPing == 0u && runCfl == 0 && fu.maxPairs == 2048u && eu.maxPairs == 3072u);
    EXPECT_NEAR(fu.queryRadiusSq, 0.0001f, 1e-8f);
    EXPECT_NEAR(fu.predictScale, 0.0f, 1e-8f);
    // Step 1: amortized skip
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(&bvhStep, &bvhDetect, 2, 0.01f, 2048, 3072, &fu, &eu, &bvhPing, &runCfl) == 0);
    EXPECT_TRUE(bvhStep == 2u && bvhDetect == 1u);
    // Step 2: second detection -> ping 1, predictScale == 0.25, runCfl == 1
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(&bvhStep, &bvhDetect, 2, 0.01f, 2048, 3072, &fu, &eu, &bvhPing, &runCfl) == 1);
    EXPECT_TRUE(bvhStep == 3u && bvhDetect == 2u && bvhPing == 1u && runCfl == 1);
    EXPECT_NEAR(fu.predictScale, 0.25f, 1e-7f);
    EXPECT_NEAR(eu.predictScale, 0.25f, 1e-7f);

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
    EXPECT_TRUE(fcd_core_prepare_bvh8_step(nullptr, &bvhDetect, 1, 0.01f, 64, 64, &fu, &eu, &bvhPing, &runCfl) == 0);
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

    // Orthogonal crossing edges at z separation 0.003
    const FcdF3 q1a = fcd_f3(0.0f, 0.0f, 0.0f);
    const FcdF3 q1d = fcd_f3(1.0f, 0.0f, 0.0f);
    const FcdF3 q2a = fcd_f3(0.5f, -0.5f, 0.003f);
    const FcdF3 q2b = fcd_f3(0.5f, 0.5f, 0.003f);
    EXPECT_NEAR(fcd_edge_dist_sq_bvh(q1a, q1d, 1.0f, 1.0f, q2a, q2b), 9.0e-6f, 1e-8f);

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

int main() {
    testConfigAndScheduling();
    testMeshAndBvh8Geometry();
    testGpuMathPrimitives();
    testBvhWorstDistanceSelection();
    testMeshletHintPriorities();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_failures);
        return 1;
    }
    std::printf("All FastCollision core & GPU parity tests PASSED.\n");
    return 0;
}
