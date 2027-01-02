#include <metal_stdlib>
using namespace metal;

#include "fcd_gpu_common.h"

constant uint  MS_INVALID_ID          = FCD_INVALID_ID;
constant uint  MS_LOCAL_BIT           = 0x80000000u;      // high bit tags 1-ring crease-gated entries
constant uint  MS_ID_MASK             = 0x7FFFFFFFu;
constant float MS_CREASE_R2           = FCD_LOCAL_CREASE_R2; // 2.4mm crease guard for 1-ring pairs
constant uint  MS_VT_SG_PER_TG        = 2u;                // 64 threads/TG in discovery VT
constant uint  MS_CAND_CAP            = 64u;               // per-SIMDgroup meshlet candidate queue in SRAM
constant uint  MS_VT_QCAP             = 64u;               // per-SIMDgroup compacted exact-test queue in SRAM
constant uint  MS_DISC_STRIDE         = 6u;                // full discovery every 6th step (plus CFL triggers)
constant float MS_CFL_CUM_SCALE_SQ    = 0.45f * 0.45f;     // cumulative displacement trigger (2*0.45r < r no-tunneling bound)
constant float MS_CFL_STEP_SCALE_SQ   = 0.45f * 0.45f;     // per-step displacement trigger (in r^2)
constant float MS_EE_REVGATE_SCALE_SQ = 0.58f * 0.58f;     // reverse-scatter AABB gap gate (in r^2)
#ifndef MS_HAS_VIRTUAL
#define MS_HAS_VIRTUAL 1
#endif
constant float MS_FLT_MAX             = 3.402823466e+38f;
constant float MS_HALF_MAX            = 65504.0f;          // largest finite half
constant half  MS_HALF_MAX_H          = 65504.0h;
constant float MS_FRAME_SWITCH_SQ     = 128.0f * 128.0f;   // box frame leaves world space once |anchor| >= 128r (in r^2)
#ifndef MS_SPATIAL
#define MS_SPATIAL 0
#endif
#ifndef MS_HIGH_RECALL
#define MS_HIGH_RECALL 0
#endif
#define MS_REGULAR_HIGH (MS_HIGH_RECALL && !MS_SPATIAL)
#ifndef MS_BODY_FILTER
#define MS_BODY_FILTER 0
#endif

inline bool msAcceptBody(uint a, uint b, device const uint* reordBodyIds) {
#if MS_BODY_FILTER == 0
    return true;
#elif MS_BODY_FILTER == 1
    return reordBodyIds[a] == reordBodyIds[b];
#else
    return reordBodyIds[a] != reordBodyIds[b];
#endif
}

struct MeshletParams {
    uint vertexCount;        // real vertices [0 .. vertexCount)
    uint totalQueryCount;    // real + virtual edge samples [0 .. totalQueryCount)
    uint faceCount;
    uint edgeCount;
    uint meshletCount;
    uint queryClusterCount;
    uint maxVtPairs;
    uint maxEePairs;
    float queryRadiusSq;
    uint flagSlot;
    uint stepIdx;
    uint leafTg;
    uint reuseVtTg;
    uint vtTg;
    uint eeTg;
    uint preserveCounters;
    uint anchorRv;           // vertex whose current position anchors the FP16 box frame (#79)
    uint checkRelativeMotion;
};

struct MeshletTriBox4 {
    half4 minX, minY, minZ;
    half4 maxX, maxY, maxZ;
}; // 48 bytes (4 triangles in 4-wide FP16 SoA)

struct MeshletBox32 {
    half minX[32], minY[32], minZ[32];
    half maxX[32], maxY[32], maxZ[32];
}; // 384 bytes (32 AABBs in FP16 SoA)

#if MS_COMPACT
using MeshletFace = ushort4;
#else
using MeshletFace = uint4;
#endif
#if MS_COMPACT && !MS_HAS_VIRTUAL
using MeshletEdge = uint2;
inline uint4 msEdgeInfo(MeshletEdge e) { return uint4(e.x & 65535u, e.x >> 16u, e.y, 0u); }
#else
using MeshletEdge = uint4;
inline uint4 msEdgeInfo(MeshletEdge e) { return e; }
#endif
// MS_RING_MORE: some vertex has more than 8 neighbors. The rows are then 32-bit with overflow lists
// after them (vertAdjFull in reordered IDs), whatever MS_COMPACT says.
#ifndef MS_RING_MORE
#define MS_RING_MORE 0
#endif
#if MS_RING_MORE
using MeshletRing = uint4;
#else
using MeshletRing = MeshletFace;
#endif
struct MeshletDirectNeighbors {
    MeshletRing first, second;
};

// Is `target` past slot 7 of this row?
inline bool msRingMoreHas(uint target, thread const MeshletDirectNeighbors& ring, device const MeshletDirectNeighbors* table) {
#if MS_RING_MORE
    return fcd_ring_overflow_has(target, ring.second.w, (device const uint*)table);
#else
    return false;
#endif
}

// Up to 2 local meshlets per query point with exact 32-bit incident & 1-ring face masks.
struct MeshletVertLocalMask {
    uint m0, m1;
    uint inc0, ring0;
    uint inc1, ring1;
};

static_assert(sizeof(MeshletTriBox4) == 48, "MeshletTriBox4 must be 48 bytes");
static_assert(sizeof(MeshletBox32) == 384, "MeshletBox32 must be 384 bytes");
static_assert(sizeof(MeshletVertLocalMask) == 24, "MeshletVertLocalMask must be 24 bytes");

#ifndef MS_TOP_K
#define MS_TOP_K 4
#endif

constant uint MS_CAND_STRIDE4 = (MS_TOP_K == 8) ? 2u : 1u;

#if MS_TOP_K == 8
struct Top4 {
    uint b0, b1, b2, b3, b4, b5, b6, b7;
    float d0, d1, d2, d3, d4, d5, d6, d7;
    float worst;
    uint worstIdx;
};

inline Top4 msInitTop4(float r2) {
    return { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID,
             MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID,
             r2, r2, r2, r2, r2, r2, r2, r2, r2, 0u };
}

inline void msUpdateWorst(thread Top4& t) {
    bool r0 = t.d1 > t.d0; float m0 = r0 ? t.d1 : t.d0; uint i0 = r0 ? 1u : 0u;
    bool r1 = t.d3 > t.d2; float m1 = r1 ? t.d3 : t.d2; uint i1 = r1 ? 3u : 2u;
    bool r2 = t.d5 > t.d4; float m2 = r2 ? t.d5 : t.d4; uint i2 = r2 ? 5u : 4u;
    bool r3 = t.d7 > t.d6; float m3 = r3 ? t.d7 : t.d6; uint i3 = r3 ? 7u : 6u;
    bool r01 = m1 > m0; float m01 = r01 ? m1 : m0; uint i01 = r01 ? i1 : i0;
    bool r23 = m3 > m2; float m23 = r23 ? m3 : m2; uint i23 = r23 ? i3 : i2;
    bool rAll = m23 > m01;
    t.worst = rAll ? m23 : m01;
    t.worstIdx = rAll ? i23 : i01;
}

inline uint msLane4(uint4 v, uint k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

inline bool msTop4Contains(thread const Top4& t, uint rawId) {
    return rawId == (t.b0 & MS_ID_MASK) || rawId == (t.b1 & MS_ID_MASK) ||
           rawId == (t.b2 & MS_ID_MASK) || rawId == (t.b3 & MS_ID_MASK) ||
           rawId == (t.b4 & MS_ID_MASK) || rawId == (t.b5 & MS_ID_MASK) ||
           rawId == (t.b6 & MS_ID_MASK) || rawId == (t.b7 & MS_ID_MASK);
}

inline void msTop4Insert(thread Top4& t, uint packedId, float d2) {
    uint w = t.worstIdx;
    if      (w == 0u) { t.b0 = packedId; t.d0 = d2; }
    else if (w == 1u) { t.b1 = packedId; t.d1 = d2; }
    else if (w == 2u) { t.b2 = packedId; t.d2 = d2; }
    else if (w == 3u) { t.b3 = packedId; t.d3 = d2; }
    else if (w == 4u) { t.b4 = packedId; t.d4 = d2; }
    else if (w == 5u) { t.b5 = packedId; t.d5 = d2; }
    else if (w == 6u) { t.b6 = packedId; t.d6 = d2; }
    else              { t.b7 = packedId; t.d7 = d2; }
    msUpdateWorst(t);
}

inline void msTop4PromoteBest(thread Top4& t) {
    if (t.b1 != MS_INVALID_ID && t.d1 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b1; t.d0 = t.d1; t.b1 = tb; t.d1 = td; }
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b2; t.d0 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b3; t.d0 = t.d3; t.b3 = tb; t.d3 = td; }
    if (t.b4 != MS_INVALID_ID && t.d4 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b4; t.d0 = t.d4; t.b4 = tb; t.d4 = td; }
    if (t.b5 != MS_INVALID_ID && t.d5 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b5; t.d0 = t.d5; t.b5 = tb; t.d5 = td; }
    if (t.b6 != MS_INVALID_ID && t.d6 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b6; t.d0 = t.d6; t.b6 = tb; t.d6 = td; }
    if (t.b7 != MS_INVALID_ID && t.d7 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b7; t.d0 = t.d7; t.b7 = tb; t.d7 = td; }
    msUpdateWorst(t);
}

inline void msTop4PromoteTop2(thread Top4& t) {
    msTop4PromoteBest(t);
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b2; t.d1 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b3; t.d1 = t.d3; t.b3 = tb; t.d3 = td; }
    if (t.b4 != MS_INVALID_ID && t.d4 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b4; t.d1 = t.d4; t.b4 = tb; t.d4 = td; }
    if (t.b5 != MS_INVALID_ID && t.d5 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b5; t.d1 = t.d5; t.b5 = tb; t.d5 = td; }
    if (t.b6 != MS_INVALID_ID && t.d6 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b6; t.d1 = t.d6; t.b6 = tb; t.d6 = td; }
    if (t.b7 != MS_INVALID_ID && t.d7 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b7; t.d1 = t.d7; t.b7 = tb; t.d7 = td; }
    msUpdateWorst(t);
}

inline void msTop4PromoteTop4(thread Top4& t) {
    msTop4PromoteTop2(t);
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d2) { uint tb = t.b2; float td = t.d2; t.b2 = t.b3; t.d2 = t.d3; t.b3 = tb; t.d3 = td; }
    if (t.b4 != MS_INVALID_ID && t.d4 < t.d2) { uint tb = t.b2; float td = t.d2; t.b2 = t.b4; t.d2 = t.d4; t.b4 = tb; t.d4 = td; }
    if (t.b5 != MS_INVALID_ID && t.d5 < t.d2) { uint tb = t.b2; float td = t.d2; t.b2 = t.b5; t.d2 = t.d5; t.b5 = tb; t.d5 = td; }
    if (t.b6 != MS_INVALID_ID && t.d6 < t.d2) { uint tb = t.b2; float td = t.d2; t.b2 = t.b6; t.d2 = t.d6; t.b6 = tb; t.d6 = td; }
    if (t.b7 != MS_INVALID_ID && t.d7 < t.d2) { uint tb = t.b2; float td = t.d2; t.b2 = t.b7; t.d2 = t.d7; t.b7 = tb; t.d7 = td; }
    if (t.b4 != MS_INVALID_ID && t.d4 < t.d3) { uint tb = t.b3; float td = t.d3; t.b3 = t.b4; t.d3 = t.d4; t.b4 = tb; t.d4 = td; }
    if (t.b5 != MS_INVALID_ID && t.d5 < t.d3) { uint tb = t.b3; float td = t.d3; t.b3 = t.b5; t.d3 = t.d5; t.b5 = tb; t.d5 = td; }
    if (t.b6 != MS_INVALID_ID && t.d6 < t.d3) { uint tb = t.b3; float td = t.d3; t.b3 = t.b6; t.d3 = t.d6; t.b6 = tb; t.d6 = td; }
    if (t.b7 != MS_INVALID_ID && t.d7 < t.d3) { uint tb = t.b3; float td = t.d3; t.b3 = t.b7; t.d3 = t.d7; t.b7 = tb; t.d7 = td; }
    msUpdateWorst(t);
}

inline void msPromoteDiverseSlot0(thread Top4& t, float r2) {
    msTop4PromoteTop4(t);
    if (t.b0 != MS_INVALID_ID && (t.b0 & MS_LOCAL_BIT) != 0u) {
        uint bestNl = 0u;
        float bestD = r2;
        if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) == 0u && t.d1 < bestD) { bestNl = 1u; bestD = t.d1; }
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (t.b4 != MS_INVALID_ID && (t.b4 & MS_LOCAL_BIT) == 0u && t.d4 < bestD) { bestNl = 4u; bestD = t.d4; }
        if (t.b5 != MS_INVALID_ID && (t.b5 & MS_LOCAL_BIT) == 0u && t.d5 < bestD) { bestNl = 5u; bestD = t.d5; }
        if (t.b6 != MS_INVALID_ID && (t.b6 & MS_LOCAL_BIT) == 0u && t.d6 < bestD) { bestNl = 6u; bestD = t.d6; }
        if (t.b7 != MS_INVALID_ID && (t.b7 & MS_LOCAL_BIT) == 0u && t.d7 < bestD) { bestNl = 7u; bestD = t.d7; }
        if      (bestNl == 1u) { uint tb = t.b0; t.b0 = t.b1; t.b1 = tb; float td = t.d0; t.d0 = t.d1; t.d1 = td; }
        else if (bestNl == 2u) { uint tb = t.b0; t.b0 = t.b2; t.b2 = tb; float td = t.d0; t.d0 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint tb = t.b0; t.b0 = t.b3; t.b3 = tb; float td = t.d0; t.d0 = t.d3; t.d3 = td; }
        else if (bestNl == 4u) { uint tb = t.b0; t.b0 = t.b4; t.b4 = tb; float td = t.d0; t.d0 = t.d4; t.d4 = td; }
        else if (bestNl == 5u) { uint tb = t.b0; t.b0 = t.b5; t.b5 = tb; float td = t.d0; t.d0 = t.d5; t.d5 = td; }
        else if (bestNl == 6u) { uint tb = t.b0; t.b0 = t.b6; t.b6 = tb; float td = t.d0; t.d0 = t.d6; t.d6 = td; }
        else if (bestNl == 7u) { uint tb = t.b0; t.b0 = t.b7; t.b7 = tb; float td = t.d0; t.d0 = t.d7; t.d7 = td; }
    }
}

inline void msEmitSimdPairs8(
    uint lane, uint cnt, uint a, uint4 lo, uint4 hi,
    uint maxPairs, device atomic_uint* counter, device uint* outA, device uint* outB
) {
    uint sgTotal = simd_sum(cnt);
    if (sgTotal == 0u) return;
    uint sgBase = 0u;
    if (lane == 0u) sgBase = atomic_fetch_add_explicit(counter, sgTotal, memory_order_relaxed);
    sgBase = simd_broadcast_first(sgBase);
    uint dst = sgBase + simd_prefix_exclusive_sum(cnt);
    uint maxW = (dst < maxPairs) ? min(cnt, maxPairs - dst) : 0u;
    if (maxW > 0u) { outA[dst]      = a; outB[dst]      = lo.x; }
    if (maxW > 1u) { outA[dst + 1u] = a; outB[dst + 1u] = lo.y; }
    if (maxW > 2u) { outA[dst + 2u] = a; outB[dst + 2u] = lo.z; }
    if (maxW > 3u) { outA[dst + 3u] = a; outB[dst + 3u] = lo.w; }
    if (maxW > 4u) {
        outA[dst + 4u] = a; outB[dst + 4u] = hi.x;
        if (maxW > 5u) { outA[dst + 5u] = a; outB[dst + 5u] = hi.y; }
        if (maxW > 6u) { outA[dst + 6u] = a; outB[dst + 6u] = hi.z; }
        if (maxW > 7u) { outA[dst + 7u] = a; outB[dst + 7u] = hi.w; }
    }
}
#else
struct Top4 {
    uint b0, b1, b2, b3;
    float d0, d1, d2, d3;
    float worst;
};

inline Top4 msInitTop4(float r2) {
    return { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, r2, r2, r2, r2, r2 };
}

inline uint msLane4(uint4 v, uint k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

inline bool msTop4Contains(thread const Top4& t, uint rawId) {
    return rawId == (t.b0 & MS_ID_MASK) || rawId == (t.b1 & MS_ID_MASK) ||
           rawId == (t.b2 & MS_ID_MASK) || rawId == (t.b3 & MS_ID_MASK);
}

inline void msTop4Insert(thread Top4& t, uint packedId, float d2) {
    if (t.d0 >= t.d1 && t.d0 >= t.d2 && t.d0 >= t.d3)      { t.b0 = packedId; t.d0 = d2; }
    else if (t.d1 >= t.d2 && t.d1 >= t.d3)                 { t.b1 = packedId; t.d1 = d2; }
    else if (t.d2 >= t.d3)                                 { t.b2 = packedId; t.d2 = d2; }
    else                                                   { t.b3 = packedId; t.d3 = d2; }
    t.worst = max(max(t.d0, t.d1), max(t.d2, t.d3));
}

inline void msTop4PromoteBest(thread Top4& t) {
    if (t.b1 != MS_INVALID_ID && t.d1 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b1; t.d0 = t.d1; t.b1 = tb; t.d1 = td; }
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b2; t.d0 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d0) { uint tb = t.b0; float td = t.d0; t.b0 = t.b3; t.d0 = t.d3; t.b3 = tb; t.d3 = td; }
}

inline void msTop4PromoteTop2(thread Top4& t) {
    msTop4PromoteBest(t);
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b2; t.d1 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d1) { uint tb = t.b1; float td = t.d1; t.b1 = t.b3; t.d1 = t.d3; t.b3 = tb; t.d3 = td; }
}

// Promote closest non-local entry into slot 0 (falling back to closest overall) so
// neighbor propagation carries non-local contacts across reuse steps.
inline void msPromoteDiverseSlot0(thread Top4& t, float r2) {
    msTop4PromoteBest(t);
    if (t.b0 != MS_INVALID_ID && (t.b0 & MS_LOCAL_BIT) != 0u) {
        uint bestNl = 0u;
        float bestD = r2;
        if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) == 0u && t.d1 < bestD) { bestNl = 1u; bestD = t.d1; }
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 1u)      { uint tb = t.b0; t.b0 = t.b1; t.b1 = tb; float td = t.d0; t.d0 = t.d1; t.d1 = td; }
        else if (bestNl == 2u) { uint tb = t.b0; t.b0 = t.b2; t.b2 = tb; float td = t.d0; t.d0 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint tb = t.b0; t.b0 = t.b3; t.b3 = tb; float td = t.d0; t.d0 = t.d3; t.d3 = td; }
    }
}
#endif

inline void msEmitSimdPairs(
    uint lane, uint cnt, uint a0, uint b0, uint a1, uint b1, uint a2, uint b2, uint a3, uint b3,
    uint maxPairs, device atomic_uint* counter, device uint* outA, device uint* outB
) {
    uint sgTotal = simd_sum(cnt);
    if (sgTotal == 0u) return;
    uint sgBase = 0u;
    if (lane == 0u) sgBase = atomic_fetch_add_explicit(counter, sgTotal, memory_order_relaxed);
    sgBase = simd_broadcast_first(sgBase);
    uint dst = sgBase + simd_prefix_exclusive_sum(cnt);
    if (cnt > 0u && dst < maxPairs)      { outA[dst]      = a0; outB[dst]      = b0; }
    if (cnt > 1u && dst + 1u < maxPairs) { outA[dst + 1u] = a1; outB[dst + 1u] = b1; }
    if (cnt > 2u && dst + 2u < maxPairs) { outA[dst + 2u] = a2; outB[dst + 2u] = b2; }
    if (cnt > 3u && dst + 3u < maxPairs) { outA[dst + 3u] = a3; outB[dst + 3u] = b3; }
}

inline float3 msReadV3(device const float* arr, uint idx) {
    uint o = idx * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline half3 msRoundDownHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v - max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) > v);
}

inline half3 msRoundUpHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v + max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) < v);
}

inline half4 msShuffle4(half v, ushort base) {
    return half4(v, simd_shuffle(v, base + 1), simd_shuffle(v, base + 2), simd_shuffle(v, base + 3));
}

// Lower / upper offset from the box frame (xyz = origin, w = margin), saturated to the finite FP16 range
// (saturation never lengthens a distance). Away from the world origin the FP32 subtraction can round the
// wrong way by half an ulp (Metal has no directed rounding), so the offset is pushed outward by w = 2^-22 of
// its size (2 to 4 ulps) before msRoundDown/UpHalf3. At the world origin w = 0, p - 0 is exact and the boxes
// are bit-identical to before.
inline float3 msToFrameLo(float3 p, float4 frame) {
    float3 d = p - frame.xyz;
    return clamp(fma(-abs(d), float3(frame.w), d), float3(-MS_HALF_MAX), float3(MS_HALF_MAX));
}

inline float3 msToFrameHi(float3 p, float4 frame) {
    float3 d = p - frame.xyz;
    return clamp(fma(abs(d), float3(frame.w), d), float3(-MS_HALF_MAX), float3(MS_HALF_MAX));
}

// Empty boxes (no finite vertex) are inverted at the FP16 limits, so every gap to them overflows.
inline void msStoreBox32(device MeshletBox32* boxes, uint idx, float3 lo, float3 hi, float4 frame) {
    uint blk = idx >> 5u, sl = idx & 31u;
    bool empty = any(lo > hi);
    half3 loH = empty ? half3(MS_HALF_MAX_H) : msRoundDownHalf3(msToFrameLo(lo, frame));
    half3 hiH = empty ? half3(-MS_HALF_MAX_H) : msRoundUpHalf3(msToFrameHi(hi, frame));
    boxes[blk].minX[sl] = loH.x; boxes[blk].minY[sl] = loH.y; boxes[blk].minZ[sl] = loH.z;
    boxes[blk].maxX[sl] = hiH.x; boxes[blk].maxY[sl] = hiH.y; boxes[blk].maxZ[sl] = hiH.z;
}

#if MS_RING_MORE
// Neighbor in slot 7: an overflowing row keeps its eighth neighbor at the head of its list.
inline uint msRingSlot7(uint nb, device const MeshletDirectNeighbors* table) {
    if (nb == MS_INVALID_ID || (nb & 0x80000000u) == 0u) return nb;
    return ((device const uint*)table)[(nb & 0x7fffffffu) + 1u];
}
#endif

inline bool msIsDirectNeighbor(uint target, thread const MeshletDirectNeighbors& ring, device const MeshletDirectNeighbors* table) {
    return any(ring.first == MeshletRing(target)) || any(ring.second == MeshletRing(target)) || msRingMoreHas(target, ring, table);
}

inline bool msIsLocalFace(
    bool isVirt, uint ra, uint rb, uint rc,
    MeshletDirectNeighbors adj0, uint u1,
    device const MeshletDirectNeighbors* reordVertAdj8
) {
    if (!isVirt) {
        return msIsDirectNeighbor(ra, adj0, reordVertAdj8) || msIsDirectNeighbor(rb, adj0, reordVertAdj8) || msIsDirectNeighbor(rc, adj0, reordVertAdj8);
    }
    MeshletDirectNeighbors adj1 = reordVertAdj8[u1];
    uint cnt = uint(msIsDirectNeighbor(ra, adj0, reordVertAdj8) || msIsDirectNeighbor(ra, adj1, reordVertAdj8))
             + uint(msIsDirectNeighbor(rb, adj0, reordVertAdj8) || msIsDirectNeighbor(rb, adj1, reordVertAdj8))
             + uint(msIsDirectNeighbor(rc, adj0, reordVertAdj8) || msIsDirectNeighbor(rc, adj1, reordVertAdj8));
    return cnt >= 2u;
}

// True if any component is NaN or Inf. Apply it to loaded values: fast math may assume
// that computed values are finite.
inline bool msNonFinite3(float3 a) { return any((as_type<uint3>(a) & 0x7f800000u) == 0x7f800000u); }

// FP32 frame of this step's FP16 boxes (#79): xyz = origin, w = margin for msToFrameLo/Hi. Far from
// the world origin, world-space FP16 spacing outgrows the query radius (62.5 mm at 64 m) and overflows
// past 65,504 m, so boxes and queries are stored relative to the current position of a central vertex
// once it lies 128r or more from the world origin (where world-space FP16 spacing reaches r/16 to r/8).
// Closer in, the frame stays at the world origin with no margin, exactly as before. ms_build_boxes and
// ms_query_vt read the same pos4 entry of the same step, so the boxes and the queries always share the
// frame, and steps that skip the rebuild read no boxes.
inline float4 msFrame(constant MeshletParams& u, device const float4* pos4) {
    float3 a = pos4[min(u.anchorRv, max(u.vertexCount, 1u) - 1u)].xyz;
    bool far = !msNonFinite3(a) && any(a * a >= MS_FRAME_SWITCH_SQ * u.queryRadiusSq);
    return far ? float4(a, 0x1p-22f) : float4(0.0f);
}

inline float3 msGatherQueryPos(
    uint rv, uint vertexCount, device const float* pos,
    device const uint* reordToOrigV, device const uint4* virtSampleInfo
) {
    if (rv < vertexCount) {
        uint ov = reordToOrigV[rv];
        return (ov < vertexCount) ? msReadV3(pos, ov) : float3(0.0f);
    }
    uint4 vs = virtSampleInfo[rv - vertexCount];
    uint ov0 = (vs.x < vertexCount) ? reordToOrigV[vs.x] : 0u;
    uint ov1 = (vs.y < vertexCount) ? reordToOrigV[vs.y] : 0u;
    float3 p0 = (ov0 < vertexCount) ? msReadV3(pos, ov0) : float3(0.0f);
    float3 p1 = (ov1 < vertexCount) ? msReadV3(pos, ov1) : float3(0.0f);
    return mix(p0, p1, as_type<float>(vs.z));
}

// ============================================================================
// Kernel 1: Gather reordered + virtual positions & evaluate CFL trigger
// ============================================================================
inline void msSetDiscIndirect(device uint4* indirectArgs, uint base, constant MeshletParams& u) {
    indirectArgs[base + 0u] = uint4(u.leafTg, 1u, 1u, 0u);
    indirectArgs[base + 1u] = uint4(0u, 1u, 1u, 0u);
    indirectArgs[base + 2u] = uint4(u.vtTg, 1u, 1u, 0u);
    indirectArgs[base + 3u] = uint4(0u, 1u, 1u, 0u);
    indirectArgs[base + 4u] = uint4(u.eeTg, 1u, 1u, 0u);
}

kernel void ms_gather_pos_cfl(
    constant MeshletParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* reordToOrigV [[buffer(2)]],
    device float4* pos4Out [[buffer(3)]],
    device const float4* prevPos4 [[buffer(4)]],
    device atomic_uint* doDiscFlag [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device const uint4* virtSampleInfo [[buffer(7)]],
    device uint4* indirectArgs [[buffer(8)]],
#if MS_REGULAR_HIGH
    device float4* partials [[buffer(9)]],
    constant uint& radiusChanged [[buffer(10)]],
#endif
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint curBase = u.flagSlot * 5u;
    if (tgId == 0u && lid == 0u) {
        if (u.preserveCounters == 0u) {
            atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        }
        uint nextSlot = u.flagSlot ^ 1u;
        atomic_store_explicit(&doDiscFlag[nextSlot], 0u, memory_order_relaxed);
        atomic_store_explicit(&doDiscFlag[2u + nextSlot], 0u, memory_order_relaxed);
        uint nextBase = nextSlot * 5u;
        indirectArgs[nextBase + 0u] = uint4(0u, 1u, 1u, 0u);
        indirectArgs[nextBase + 1u] = uint4(u.reuseVtTg, 1u, 1u, 0u);
        indirectArgs[nextBase + 2u] = uint4(0u, 1u, 1u, 0u);
        indirectArgs[nextBase + 3u] = uint4(u.eeTg, 1u, 1u, 0u);
        indirectArgs[nextBase + 4u] = uint4(0u, 1u, 1u, 0u);
        bool forceDisc = false;
#if MS_REGULAR_HIGH
        forceDisc = radiusChanged != 0u;
#endif
        if (u.stepIdx == 0u) {
            forceDisc = true;
            atomic_store_explicit(&doDiscFlag[2u + u.flagSlot], 0u, memory_order_relaxed);
            atomic_store_explicit(&doDiscFlag[4], 0u, memory_order_relaxed);
        } else {
            uint s = atomic_load_explicit(&doDiscFlag[4], memory_order_relaxed) + 1u;
            atomic_store_explicit(&doDiscFlag[4], s, memory_order_relaxed);
            if (s >= MS_DISC_STRIDE) forceDisc = true;
        }
        if (forceDisc && atomic_exchange_explicit(&doDiscFlag[u.flagSlot], 1u, memory_order_relaxed) == 0u) {
            msSetDiscIndirect(indirectArgs, curBase, u);
        }
    }

    uint rv = tgId * 256u + lid;
    bool fast = false;
#if MS_REGULAR_HIGH
    // Neutral values for padding and virtual samples. Zero would give a
    // rigid translation a spurious nonzero relative displacement.
    float3 lo(MS_FLT_MAX);
    float4 hi(-MS_FLT_MAX);
#endif
    if (rv < u.totalQueryCount) {
        float3 p = msGatherQueryPos(rv, u.vertexCount, pos, reordToOrigV, virtSampleInfo);
        if (u.stepIdx != 0u && rv < u.vertexCount) {
            float3 prevStep = pos4Out[rv].xyz;
            float3 prevDisc = prevPos4[rv].xyz;
            float3 dpStep = p - prevStep;
            float3 dpCum  = p - prevDisc;
            // If all displacements relative to one common anchor stay below
            // r/8, any two points can close by at most r/4 since discovery.
            // Keep the existing absolute motion and non-finite checks as well.
            bool relative = false;
#if !MS_REGULAR_HIGH
            if (u.checkRelativeMotion != 0u) {
                uint av = min(u.anchorRv, u.vertexCount - 1u);
                float3 anchor = msGatherQueryPos(av, u.vertexCount, pos, reordToOrigV, virtSampleInfo);
                float3 delta = dpCum - (anchor - prevPos4[av].xyz);
                relative = dot(delta, delta) >= u.queryRadiusSq * (0.125f * 0.125f);
            }
#endif
            // A non-finite position, in this frame or stored from an earlier one, also counts as fast.
            // The test reads exponent bits of loaded values, as fast math may treat computed ones as finite.
            fast = relative || (dot(dpStep, dpStep) > u.queryRadiusSq * MS_CFL_STEP_SCALE_SQ) ||
                   (dot(dpCum, dpCum)   > u.queryRadiusSq * MS_CFL_CUM_SCALE_SQ) ||
                   msNonFinite3(p) || msNonFinite3(prevStep) || msNonFinite3(prevDisc);
#if MS_REGULAR_HIGH
            lo = dpStep;
            hi = float4(dpStep, dot(dpStep, dpStep));
#endif
        }
        pos4Out[rv] = float4(p, 0.0f);
    }
    if (simd_any(fast) && lane == 0u) {
        if (atomic_exchange_explicit(&doDiscFlag[u.flagSlot], 1u, memory_order_relaxed) == 0u) {
            msSetDiscIndirect(indirectArgs, curBase, u);
        }
    }
#if MS_REGULAR_HIGH
    threadgroup float3 groupLo[8];
    threadgroup float4 groupHi[8];
    if (u.stepIdx != 0u && tgId * 256u < u.vertexCount) {
        lo = simd_min(lo);
        hi = simd_max(hi);
        uint sg = lid >> 5u;
        if (lane == 0u) {
            groupLo[sg] = lo;
            groupHi[sg] = hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            lo = simd_min(lane < 8u ? groupLo[lane] : float3(MS_FLT_MAX));
            hi = simd_max(lane < 8u ? groupHi[lane] : float4(-MS_FLT_MAX));
            if (lane == 0u) {
                partials[2u * tgId] = float4(lo, 0.0f);
                partials[2u * tgId + 1u] = hi;
            }
        }
    }
#endif
}

#if MS_REGULAR_HIGH
// One SIMD group after the gather barrier. Mode 1 (full) wins over 2
// (VT-only), which wins over the reuse layout prepared by the last gather.
kernel void ms_finalize_vt_budget(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* partials [[buffer(1)]],
    device atomic_uint* flags [[buffer(2)]],
    device uint4* indirectArgs [[buffer(3)]],
    constant float& queryRadius [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&flags[u.flagSlot], memory_order_relaxed) == 1u || u.vertexCount == 0u) {
        if (lane == 0u) atomic_store_explicit(&flags[5], 0u, memory_order_relaxed);
        return;
    }
    float3 lo(MS_FLT_MAX);
    float4 hi(-MS_FLT_MAX);
    for (uint g = lane; g < (u.vertexCount + 255u) / 256u; g += 32u) {
        lo = min(lo, partials[2u * g].xyz);
        hi = max(hi, partials[2u * g + 1u]);
    }
    lo = simd_min(lo);
    hi = simd_max(hi);
    if (lane == 0u) {
        // Both the enclosing sphere diameter and the displacement box
        // diagonal bound relative travel. Add lengths so reversals don't cancel.
        float3 span = hi.xyz - lo;
        float travel = min(2.0f * sqrt(hi.w), sqrt(dot(span, span)));
        float budget = as_type<float>(atomic_load_explicit(&flags[5], memory_order_relaxed)) + travel;
        if (!(budget <= 0.45f * queryRadius)) {
            atomic_store_explicit(&flags[u.flagSlot], 2u, memory_order_relaxed);
            // Keep the two EE grids in their reuse layout.
            uint base = u.flagSlot * 5u;
            indirectArgs[base] = uint4(u.leafTg, 1u, 1u, 0u);
            indirectArgs[base + 1u] = uint4(0u, 1u, 1u, 0u);
            indirectArgs[base + 2u] = uint4(u.vtTg, 1u, 1u, 0u);
            budget = 0.0f;
        }
        atomic_store_explicit(&flags[5], as_type<uint>(budget), memory_order_relaxed);
    }
}
#endif

// ============================================================================
// Kernel 2: Build TriBox4 + MeshletBox32 + SuperBox32 (discovery steps only)
// ============================================================================
kernel void ms_build_boxes(
    constant MeshletParams& u [[buffer(0)]],
    device const uint* meshletReordVerts [[buffer(1)]],
    device const float4* pos4 [[buffer(2)]],
    device MeshletBox32* superBoxes [[buffer(3)]],
    device const uint* meshletFaceCount [[buffer(4)]],
    device const uint* meshletFacesLocal [[buffer(5)]],
    device MeshletTriBox4* triBoxesOut [[buffer(6)]],
    device MeshletBox32* meshletBoxes32 [[buffer(7)]],
    device atomic_uint* doDiscFlag [[buffer(8)]],
    uint blk [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
    if (blk >= ((u.meshletCount + 31u) >> 5u)) return;

    threadgroup float sVx[8][32], sVy[8][32], sVz[8][32];
    threadgroup packed_float3 sLo[8], sHi[8];
    float4 frame = msFrame(u, pos4);
    // Simdgroups without a live meshlet (partial last block) keep an empty box and drop out of the reduction.
    float3 sgLo(MS_FLT_MAX), sgHi(-MS_FLT_MAX);

    for (uint it = 0u; it < 4u; it++) {
        uint m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            uint rv = meshletReordVerts[m * 32u + lane];
            float3 p = (rv < u.vertexCount) ? pos4[rv].xyz : float3(0.0f);
            sVx[sgId][lane] = p.x; sVy[sgId][lane] = p.y; sVz[sgId][lane] = p.z;
            bool pFinite = (rv < u.vertexCount) && !msNonFinite3(p);
            bool anyFinite = simd_any(pFinite);
            float3 lo = simd_min(pFinite ? p : float3(MS_FLT_MAX));
            float3 hi = simd_max(pFinite ? p : float3(-MS_FLT_MAX));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint fCnt = meshletFaceCount[m];
            half3 tLo = half3(MS_HALF_MAX_H), tHi = half3(-MS_HALF_MAX_H);  // empty lane: never passes
            if (lane < fCnt) {
                uint fp = meshletFacesLocal[m * 32u + lane];
                uint ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                float3 a = float3(sVx[sgId][ia], sVy[sgId][ia], sVz[sgId][ia]);
                float3 b = float3(sVx[sgId][ib], sVy[sgId][ib], sVz[sgId][ib]);
                float3 c = float3(sVx[sgId][ic], sVy[sgId][ic], sVz[sgId][ic]);
                if (!msNonFinite3(a) && !msNonFinite3(b) && !msNonFinite3(c)) {
                    tLo = msRoundDownHalf3(msToFrameLo(min(a, min(b, c)), frame));
                    tHi = msRoundUpHalf3(msToFrameHi(max(a, max(b, c)), frame));
                }
            }
            ushort baseL = ushort(lane & ~3u);
            MeshletTriBox4 tb = {
                msShuffle4(tLo.x, baseL), msShuffle4(tLo.y, baseL), msShuffle4(tLo.z, baseL),
                msShuffle4(tHi.x, baseL), msShuffle4(tHi.y, baseL), msShuffle4(tHi.z, baseL)
            };
            if ((lane & 3u) == 0u) triBoxesOut[m * 8u + (lane >> 2u)] = tb;
            if (lane == 0u) {
                // lo > hi when no vertex is finite: an empty box that stays out of the reduction.
                msStoreBox32(meshletBoxes32, m, lo, hi, frame);
                if (anyFinite) {
                    sgLo = min(sgLo, lo);
                    sgHi = max(sgHi, hi);
                }
            }
        }
    }
    if (lane == 0u) { sLo[sgId] = sgLo; sHi[sgId] = sgHi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float3 outLo = float3(sLo[0]), outHi = float3(sHi[0]);
        for (uint i = 1u; i < 8u; i++) {
            outLo = min(outLo, float3(sLo[i]));
            outHi = max(outHi, float3(sHi[i]));
        }
        msStoreBox32(superBoxes, blk, outLo, outHi, frame);
    }
}

// ============================================================================
// VT Discovery & Reuse Helpers
// ============================================================================
#if MS_TOP_K == 4
// Each of the four previous winners sees the initial radius: at most three
// others can precede it. Pack accepted entries to the left in original order,
// just as inserting into the first maximum would do on an empty Top4.
inline Top4 msPackOwn(uint4 ids, float4 ds, float r2) {
    bool4 keep = ds < select(float4(r2), float4(min(r2, MS_CREASE_R2)), (ids & MS_LOCAL_BIT) != 0u);
    if (!keep.w) { ids.w = MS_INVALID_ID; ds.w = r2; }
    if (!keep.z) { ids.zw = uint2(ids.w, MS_INVALID_ID); ds.zw = float2(ds.w, r2); }
    if (!keep.y) { ids.yzw = uint3(ids.zw, MS_INVALID_ID); ds.yzw = float3(ds.zw, r2); }
    if (!keep.x) { ids = uint4(ids.yzw, MS_INVALID_ID); ds = float4(ds.yzw, r2); }
    return { ids.x, ids.y, ids.z, ids.w, ds.x, ds.y, ds.z, ds.w,
             max(max(ds.x, ds.y), max(ds.z, ds.w)) };
}

inline Top4 msOwnFaces(uint4 own, float3 p, float r2, uint maxSlot,
                        device const MeshletFace* faces, device const float4* pos4, bool reuse) {
    float4 ds = float4(r2);
    // Cached face slots were already checked for incidence and tagged for
    // locality. Neither changes with the pose. Discovery retags at the end.
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint slot = own[k] & MS_ID_MASK;
        if (slot < maxSlot) {
            uint4 f = uint4(faces[slot]);
            float bound = (reuse && (own[k] & MS_LOCAL_BIT)) ? min(r2, MS_CREASE_R2) : r2;
            ds[k] = fcd_tri_dist_sq_bounded_branchless(pos4[f.x].xyz, pos4[f.y].xyz, pos4[f.z].xyz, p, bound);
        }
    }
    Top4 t = msPackOwn(own, ds, r2);
    if (!reuse) {
        if (t.b0 != MS_INVALID_ID) t.b0 &= MS_ID_MASK;
        if (t.b1 != MS_INVALID_ID) t.b1 &= MS_ID_MASK;
        if (t.b2 != MS_INVALID_ID) t.b2 &= MS_ID_MASK;
        if (t.b3 != MS_INVALID_ID) t.b3 &= MS_ID_MASK;
    }
    return t;
}
#endif

inline void msTestVtFace(
    bool isVirt, bool reuse, uint u0, uint u1, float3 myP,
    thread bool& adjLoaded, thread MeshletDirectNeighbors& myAdj0,
    device const MeshletDirectNeighbors* reordVertAdj8,
    uint slot, uint maxSlot, uint faceCount,
    device const MeshletFace* meshletFaceReordVerts,
    device const float4* pos4,
    device const uint* reordBodyIds,
    thread Top4& top
) {
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    uint4 fv = uint4(meshletFaceReordVerts[slot]);
    if (fv.w >= faceCount) return;
    uint ra = fv.x, rb = fv.y, rc = fv.z;
    if (!msAcceptBody(u0, ra, reordBodyIds)) return;
#if MS_BODY_FILTER != 2
    if (u0 == ra || u0 == rb || u0 == rc) return;
    if (isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
#endif
    float3 pa = pos4[ra].xyz, pb = pos4[rb].xyz, pc = pos4[rc].xyz;
    if (reuse) {
        if (fcd_point_box_dist_sq(myP, min(pa, min(pb, pc)), max(pa, max(pb, pc))) >= top.worst) return;
    }
    float td2 = fcd_tri_dist_sq_bounded_branchless(pa, pb, pc, myP, top.worst);
    if (td2 < top.worst) {
        bool isLoc = false;
#if MS_BODY_FILTER != 2
        if (reuse || td2 >= MS_CREASE_R2) {
            if (!adjLoaded) { myAdj0 = reordVertAdj8[u0]; adjLoaded = true; }
            isLoc = msIsLocalFace(isVirt, ra, rb, rc, myAdj0, u1, reordVertAdj8);
            if (isLoc && td2 >= MS_CREASE_R2) return;
        }
#endif
        msTop4Insert(top, reuse ? (slot | (isLoc ? MS_LOCAL_BIT : 0u)) : slot, td2);
    }
}

inline half4 msTriBoxDistSq4(MeshletTriBox4 tb, half3 lo, half3 hi) {
    half4 gx = max(max(tb.minX - hi.x, lo.x - tb.maxX), half4(0.0h));
    half4 gy = max(max(tb.minY - hi.y, lo.y - tb.maxY), half4(0.0h));
    half4 gz = max(max(tb.minZ - hi.z, lo.z - tb.maxZ), half4(0.0h));
    return fma(gx, gx, fma(gy, gy, gz * gz));
}

inline uint msMask4(half4 d, half thresh) {
    return uint(d.x <= thresh) | (uint(d.y <= thresh) << 1u)
         | (uint(d.z <= thresh) << 2u) | (uint(d.w <= thresh) << 3u);
}

// Discovery VT queues the faces that pass the TriBox4 cull, in candidate order, as (slot, owner
// lane) items so that each flush tests 32 faces at once, one per lane, instead of every lane
// looping over its own faces. Owners then insert their hits in queue order.
// qMeta: bits 0-4 owner lane, bit 5 maybe-local, bit 6 virtual sample.
struct MsVtQueueScratch {
    uint qSlot[MS_VT_QCAP];
    uchar qMeta[MS_VT_QCAP];
    uint resSlot[32];
    float resD2[32];
    atomic_uint ownerMask[32];
};

inline void msFlushVtQueue(
    uint flushEnd, uint lane, float3 myP, uint myU0, uint myU1, bool anyVirt,
    threadgroup MsVtQueueScratch* qs,
    device const MeshletFace* meshletFaceReordVerts,
    device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    device const uint* reordBodyIds,
    thread Top4& top, thread half& worstD2H
) {
    for (uint base = 0u; base < flushEnd; base += 32u) {
        uint idx = base + lane;
        bool laneValid = (idx < flushEnd);
        uint slot = laneValid ? qs->qSlot[idx] : 0u;
        uint meta = laneValid ? uint(qs->qMeta[idx]) : 0u;
        uint targetQ = meta & 31u;
#if MS_BODY_FILTER != 2
        bool itemMaybeLoc = (meta & 32u) != 0u;
        bool itemVirt = anyVirt && ((meta & 64u) != 0u);
#endif

        float3 p_t = float3(
            simd_shuffle(myP.x, targetQ),
            simd_shuffle(myP.y, targetQ),
            simd_shuffle(myP.z, targetQ)
        );
        float curWorst = simd_shuffle(top.worst, targetQ);
        uint targetU0 = simd_shuffle(myU0, targetQ);
#if MS_BODY_FILTER != 2
        uint targetU1 = anyVirt ? simd_shuffle(myU1, targetQ) : targetU0;
#endif

        bool hit = false;
        float td2 = 1.0e20f;
        if (laneValid && curWorst > 0.0f) {
            uint4 fv = uint4(meshletFaceReordVerts[slot]);
            uint ra = fv.x, rb = fv.y, rc = fv.z;
            bool skip = !msAcceptBody(targetU0, ra, reordBodyIds);
#if MS_BODY_FILTER != 2
            if (itemMaybeLoc) {
                skip = skip || (targetU0 == ra || targetU0 == rb || targetU0 == rc) ||
                       (itemVirt && (targetU1 == ra || targetU1 == rb || targetU1 == rc));
            }
#endif
            if (!skip) {
                td2 = fcd_tri_dist_sq_bounded_branchless(pos4[ra].xyz, pos4[rb].xyz, pos4[rc].xyz, p_t, curWorst);
                hit = td2 < curWorst;
#if MS_BODY_FILTER != 2
                if (hit && itemMaybeLoc && td2 >= MS_CREASE_R2 &&
                    msIsLocalFace(itemVirt, ra, rb, rc, reordVertAdj8[targetU0], targetU1, reordVertAdj8)) {
                    hit = false;
                }
#endif
            }
        }

        uint hitMask = uint(simd_vote::vote_t(simd_ballot(hit)));
        if (hitMask != 0u) {
            qs->resSlot[lane] = slot;
            qs->resD2[lane] = td2;
            if (hit) {
                atomic_fetch_or_explicit(&qs->ownerMask[targetQ], 1u << lane, memory_order_relaxed);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint myHits = atomic_load_explicit(&qs->ownerMask[lane], memory_order_relaxed);
            if (myHits != 0u) {
                atomic_store_explicit(&qs->ownerMask[lane], 0u, memory_order_relaxed);
                while (myHits != 0u) {
                    uint src = ctz(myHits);
                    myHits &= (myHits - 1u);
                    float hD2 = qs->resD2[src];
                    if (hD2 < top.worst) msTop4Insert(top, qs->resSlot[src], hD2);
                }
                worstD2H = half(top.worst * 1.005f + 1.0e-6f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline void msEnqueueVtFaces(
    uint passMask, uint fBaseSlot, bool maybeLocal,
    uint lane, uint prefixMask, bool isVirt, bool anyVirt, uint myU0, uint myU1, float3 myP,
    threadgroup MsVtQueueScratch* qs, thread uint& qLen,
    device const MeshletFace* meshletFaceReordVerts,
    device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    device const uint* reordBodyIds,
    thread Top4& top, thread half& worstD2H
) {
    uchar meta = uchar(lane | (uint(maybeLocal) << 5u) | (uint(isVirt) << 6u));
    while (true) {
        uint hasMask = uint(simd_vote::vote_t(simd_ballot(passMask != 0u)));
        if (hasMask == 0u) break;
        uint n = popcount(hasMask);
        if (qLen + n > MS_VT_QCAP) {
            uint flushEnd = qLen & ~31u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            msFlushVtQueue(flushEnd, lane, myP, myU0, myU1, anyVirt, qs,
                           meshletFaceReordVerts, pos4, reordVertAdj8, reordBodyIds, top, worstD2H);
            uint rem = qLen - flushEnd;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < rem) {
                qs->qSlot[lane] = qs->qSlot[flushEnd + lane];
                qs->qMeta[lane] = qs->qMeta[flushEnd + lane];
            }
            qLen = rem;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (top.worst == 0.0f) passMask = 0u;
            hasMask = uint(simd_vote::vote_t(simd_ballot(passMask != 0u)));
            if (hasMask == 0u) break;
            n = popcount(hasMask);
        }
        uint rank = popcount(hasMask & prefixMask);
        if (passMask != 0u) {
            uint fi = ctz(passMask);
            passMask &= (passMask - 1u);
            uint dst = qLen + rank;
            qs->qSlot[dst] = fBaseSlot + fi;
            qs->qMeta[dst] = meta;
        }
        qLen += n;
    }
}

// Rank the live queries, then split each query's eight TriBox4 rows
// among 32 / Owners lanes. Only mask generation moves to other lanes.
// A queue flush does not overlap this phase, so resSlot is free here.
template<uint Owners>
inline uint2 msSparseTriMasks(
    uint hits, uint lane, uint prefixMask, bool laneHit, half3 myLo, half3 myHi,
    half worst, half crease, threadgroup MsVtQueueScratch* qs,
    device const MeshletTriBox4* boxes
) {
    uint rank = popcount(hits & prefixMask);
    if (laneHit) qs->resSlot[rank] = lane;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint owner = qs->resSlot[min(lane % Owners, popcount(hits) - 1u)];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    half3 lo = simd_shuffle(myLo, owner), hi = simd_shuffle(myHi, owner);
    half bound = simd_shuffle(worst, owner);
    constexpr uint rows = Owners / 4u;
    uint2 masks = uint2(0u);
    #pragma unroll
    for (uint k = 0u; k < rows; ++k) {
        uint g = (lane / Owners) * rows + k;
        half4 d = msTriBoxDistSq4(boxes[g], lo, hi);
        masks |= uint2(msMask4(d, bound), msMask4(d, crease)) << (4u * g);
    }
    #pragma unroll
    for (uint step = Owners; step < 32u; step *= 2u) {
        masks |= simd_shuffle_xor(masks, step);
    }
    return simd_shuffle(masks, rank);
}

inline void msTestMeshletVt(
    uint m, half3 mLoH, half3 mHiH,
    uint lane, uint prefixMask, bool active, bool isVirt, bool anyVirt,
    uint myU0, uint myU1, float3 myP, half3 myLoH, half3 myHiH,
    thread const MeshletVertLocalMask& myLoc, half creaseH,
    threadgroup MsVtQueueScratch* qs, thread uint& qLen,
    device const MeshletTriBox4* triBoxes,
    device const MeshletFace* meshletFaceReordVerts,
    device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    device const uint* reordBodyIds,
    thread Top4& top, thread half& worstD2H
) {
    half3 pg = max(max(mLoH - myHiH, myLoH - mHiH), half3(0.0h));
    bool laneHit = active && (top.worst > 0.0f) && (fma(pg.x, pg.x, fma(pg.y, pg.y, pg.z * pg.z)) <= worstD2H);
    uint hits = uint(simd_vote::vote_t(simd_ballot(laneHit)));
    if (hits == 0u) return;

    uint tbBase = m * 8u, fBaseSlot = m * 32u, passMask = 0u;
    bool allLocCovered = (myLoc.m0 == MS_INVALID_ID) || ((myLoc.m0 & MS_LOCAL_BIT) != 0u);
    uint locM0 = (myLoc.m0 != MS_INVALID_ID) ? (myLoc.m0 & MS_ID_MASK) : MS_INVALID_ID;
    uint locM1 = (myLoc.m1 != MS_INVALID_ID) ? (myLoc.m1 & MS_ID_MASK) : MS_INVALID_ID;
    bool isLoc0 = (m == locM0), isLoc1 = (m == locM1);
    bool anyLoc = simd_any(laneHit && (isLoc0 || isLoc1));
    if (popcount(hits) <= 16u) {
        uint2 masks = (popcount(hits) <= 8u)
            ? msSparseTriMasks<8u>(hits, lane, prefixMask, laneHit, myLoH, myHiH, worstD2H, creaseH, qs, triBoxes + tbBase)
            : msSparseTriMasks<16u>(hits, lane, prefixMask, laneHit, myLoH, myHiH, worstD2H, creaseH, qs, triBoxes + tbBase);
        passMask = laneHit ? masks.x : 0u;
        if (isLoc0)      passMask &= ~(myLoc.inc0 | (myLoc.ring0 & ~masks.y));
        else if (isLoc1) passMask &= ~(myLoc.inc1 | (myLoc.ring1 & ~masks.y));
    } else if (laneHit) {
        if (anyLoc) {
            uint creaseMask = 0u;
            // Full unroll keeps the TriBox4 mask register-resident.
            #pragma unroll
            for (uint g = 0u; g < 8u; g++) {
                half4 td2h = msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH);
                uint shift = g << 2u;
                passMask   |= (msMask4(td2h, worstD2H) << shift);
                creaseMask |= (msMask4(td2h, creaseH)  << shift);
            }
            if (isLoc0)      { passMask &= ~myLoc.inc0; passMask &= ~(myLoc.ring0 & ~creaseMask); }
            else if (isLoc1) { passMask &= ~myLoc.inc1; passMask &= ~(myLoc.ring1 & ~creaseMask); }
        } else {
            #pragma unroll
            for (uint g = 0u; g < 8u; g++) {
                half4 td2h = msTriBoxDistSq4(triBoxes[tbBase + g], myLoH, myHiH);
                passMask |= (msMask4(td2h, worstD2H) << (g << 2u));
            }
        }
    }
    if (laneHit) {
        if ((top.b0 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b0 & 31u));
        if ((top.b1 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b1 & 31u));
        if ((top.b2 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b2 & 31u));
        if ((top.b3 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b3 & 31u));
#if MS_TOP_K == 8
        if ((top.b4 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b4 & 31u));
        if ((top.b5 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b5 & 31u));
        if ((top.b6 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b6 & 31u));
        if ((top.b7 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b7 & 31u));
#endif
    }
    if (!simd_any(passMask != 0u)) return;

    // The local masks list 8 neighbors, so with MS_RING_MORE a face outside them can still be local.
    bool maybeLocal = MS_RING_MORE || isLoc0 || isLoc1 || !allLocCovered;
    msEnqueueVtFaces(passMask, fBaseSlot, maybeLocal, lane, prefixMask, isVirt, anyVirt,
                        myU0, myU1, myP, qs, qLen, meshletFaceReordVerts, pos4, reordVertAdj8, reordBodyIds, top, worstD2H);
}

inline void msFlushCandList(
    threadgroup const uint* sCand, uint head, uint tail,
    uint lane, uint prefixMask, bool active, bool isVirt, bool anyVirt,
    uint myU0, uint myU1, float3 myP, half3 myLoH, half3 myHiH,
    thread const MeshletVertLocalMask& myLoc, half creaseH,
    threadgroup MsVtQueueScratch* qs,
    device const MeshletBox32* meshletBoxes32, device const MeshletTriBox4* triBoxes,
    device const MeshletFace* meshletFaceReordVerts, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    device const uint* reordBodyIds,
    thread Top4& top, thread half& worstD2H
) {
#if MS_TOP_K == 4
    // Keep one query per lane. The shared list is stable until the caller's
    // next barrier. Visit the near prefix, then the far suffix, in list order.
    if (!active) return;
    uint count = head + (MS_CAND_CAP - tail);
    for (uint first = 0u; first < count; first += 32u) {
        uint candidates = 0u;
        uint end = min(first + 32u, count);
        for (uint i = first; i < end; ++i) {
            uint m = sCand[i < head ? i : tail + (i - head)];
            uint blk = m >> 5u, sl = m & 31u;
            half3 lo = half3(meshletBoxes32[blk].minX[sl], meshletBoxes32[blk].minY[sl], meshletBoxes32[blk].minZ[sl]);
            half3 hi = half3(meshletBoxes32[blk].maxX[sl], meshletBoxes32[blk].maxY[sl], meshletBoxes32[blk].maxZ[sl]);
            half3 d = max(max(lo - myHiH, myLoH - hi), half3(0.0h));
            if (fma(d.x, d.x, fma(d.y, d.y, d.z * d.z)) <= worstD2H) candidates |= 1u << (i - first);
        }
        // Build at most eight face masks before doing exact tests. The bound
        // only decreases during a batch, so delayed pruning can add work only.
        while (candidates != 0u) {
            uint words[8] = {}, bases[8] = {};
            uint pending = 0u;
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < 8u && candidates != 0u; ++k) {
                uint i = first + ctz(candidates);
                candidates &= candidates - 1u;
                uint m = sCand[i < head ? i : tail + (i - head)];
                bool firstLocal = (myLoc.m0 & MS_ID_MASK) == m;
                bool secondLocal = (myLoc.m1 & MS_ID_MASK) == m;
                uint ring = firstLocal ? myLoc.ring0 : (secondLocal ? myLoc.ring1 : 0u);
                uint faces = 0u;
                #pragma unroll
                for (uint g = 0u; g < 8u; ++g) {
                    half4 d = msTriBoxDistSq4(triBoxes[m * 8u + g], myLoH, myHiH);
                    bool4 local = (uint4(1u, 2u, 4u, 8u) & (ring >> (g * 4u))) != 0u;
                    half4 limit = select(half4(worstD2H), half4(min(worstD2H, creaseH)), local);
                    ushort4 bits = select(ushort4(0), ushort4(1, 2, 4, 8), d <= limit);
                    faces |= uint(bits.x | bits.y | bits.z | bits.w) << (4u * g);
                }
                if (firstLocal) faces &= ~myLoc.inc0;
                else if (secondLocal) faces &= ~myLoc.inc1;

                // Previously verified slots must not displace another winner.
                uint4 ids(top.b0, top.b1, top.b2, top.b3);
                uint4 skip = select(uint4(0u), uint4(1u) << (ids & 31u), (ids >> 5u) == m);
                faces &= ~(skip.x | skip.y | skip.z | skip.w);
                words[k] = faces;
                bases[k] = m * 32u;
                if (faces != 0u) pending |= 1u << k;
            }
            while (pending != 0u) {
                uint k = ctz(pending), word = words[k];
                uint slot = bases[k] + ctz(word);
                words[k] = word & (word - 1u);
                if (words[k] == 0u) pending &= pending - 1u;

                uint4 f = uint4(meshletFaceReordVerts[slot]);
                if (!msAcceptBody(myU0, f.x, reordBodyIds)) continue;
#if MS_BODY_FILTER != 2
                if (any(f.xyz == myU0) || (isVirt && any(f.xyz == myU1))) continue;
#endif
                float d = fcd_tri_dist_sq_bounded_branchless(pos4[f.x].xyz, pos4[f.y].xyz, pos4[f.z].xyz, myP, top.worst);
                if (!(d < top.worst)) continue;
#if MS_BODY_FILTER != 2
                if (d >= MS_CREASE_R2 && msIsLocalFace(isVirt, f.x, f.y, f.z, reordVertAdj8[myU0], myU1, reordVertAdj8)) continue;
#endif
                msTop4Insert(top, slot, d);
            }
            worstD2H = half(top.worst * 1.005f + 1.0e-6f);
        }
    }
#else
    uint qLen = 0u;
    for (uint pass = 0u; pass < 2u; pass++) {
        uint lo = (pass == 0u) ? 0u : tail;
        uint hi = (pass == 0u) ? head : MS_CAND_CAP;
        for (uint i = lo; i < hi; i++) {
            uint m = sCand[i], blk = m >> 5u, sl = m & 31u;
            half3 mLoH = half3(meshletBoxes32[blk].minX[sl], meshletBoxes32[blk].minY[sl], meshletBoxes32[blk].minZ[sl]);
            half3 mHiH = half3(meshletBoxes32[blk].maxX[sl], meshletBoxes32[blk].maxY[sl], meshletBoxes32[blk].maxZ[sl]);
            msTestMeshletVt(m, mLoH, mHiH, lane, prefixMask, active, isVirt, anyVirt, myU0, myU1, myP, myLoH, myHiH, myLoc, creaseH,
                            qs, qLen, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, reordBodyIds, top, worstD2H);
        }
        if (qLen > 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            msFlushVtQueue(qLen, lane, myP, myU0, myU1, anyVirt, qs,
                           meshletFaceReordVerts, pos4, reordVertAdj8, reordBodyIds, top, worstD2H);
            qLen = 0u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

inline void msTagLocalSlot(
    thread uint& b, float d, uint maxSlot, bool isVirt, uint myU1,
    thread const MeshletDirectNeighbors& adj0,
    device const MeshletFace* meshletFaceReordVerts,
    device const MeshletDirectNeighbors* reordVertAdj8
) {
    if (b < maxSlot && d < MS_CREASE_R2) {
        uint4 fv = uint4(meshletFaceReordVerts[b]);
        if (msIsLocalFace(isVirt, fv.x, fv.y, fv.z, adj0, myU1, reordVertAdj8)) b |= MS_LOCAL_BIT;
    }
}

inline void msEmitVtTop4(
    bool doEmit, uint origV, uint lane, uint maxSlot, uint faceCount, uint maxVtPairs,
    thread const Top4& top, device const MeshletFace* meshletFaceReordVerts,
    device atomic_uint* pairCounts, device uint* vtPairV, device uint* vtPairF
) {
#if MS_TOP_K == 8
    uint4 lo = uint4(MS_INVALID_ID), hi = uint4(MS_INVALID_ID);
    uint cnt = 0u;
    if (doEmit) {
        uint ids[8] = {
            (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b4 != MS_INVALID_ID) ? (top.b4 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b5 != MS_INVALID_ID) ? (top.b5 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b6 != MS_INVALID_ID) ? (top.b6 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b7 != MS_INVALID_ID) ? (top.b7 & MS_ID_MASK) : MS_INVALID_ID
        };
        #pragma unroll
        for (uint k = 0u; k < 8u; k++) {
            uint f = (ids[k] < maxSlot) ? meshletFaceReordVerts[ids[k]].w : MS_INVALID_ID;
            if (f < faceCount) {
                if (cnt < 4u) lo[cnt] = f;
                else          hi[cnt - 4u] = f;
                cnt++;
            }
        }
    }
    msEmitSimdPairs8(lane, cnt, origV, lo, hi, maxVtPairs, &pairCounts[0], vtPairV, vtPairF);
#else
    uint e0 = MS_INVALID_ID, e1 = MS_INVALID_ID, e2 = MS_INVALID_ID, e3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        uint ids[4] = {
            (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
        };
        #pragma unroll
        for (uint k = 0u; k < 4u; k++) {
            uint f = (ids[k] < maxSlot) ? meshletFaceReordVerts[ids[k]].w : MS_INVALID_ID;
            if (f < faceCount) {
                if (cnt == 0u) e0 = f; else if (cnt == 1u) e1 = f; else if (cnt == 2u) e2 = f; else e3 = f;
                cnt++;
            }
        }
    }
    msEmitSimdPairs(lane, cnt, origV, e0, origV, e1, origV, e2, origV, e3,
                    maxVtPairs, &pairCounts[0], vtPairV, vtPairF);
#endif
}

// ============================================================================
// Kernel 3: Cooperative SuperBox32 + MeshletBox32 + TriBox4 Discovery VT
// ============================================================================
kernel void ms_query_vt(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint2* clusterSpan [[buffer(2)]],
    device const uint* reordToOrigV [[buffer(3)]],
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(4)]],
    device const uint4* vtTop4In [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* vtPairV [[buffer(7)]],
    device uint* vtPairF [[buffer(8)]],
    device const MeshletTriBox4* triBoxes [[buffer(9)]],
    device const MeshletFace* meshletFaceReordVerts [[buffer(10)]],
    device const MeshletVertLocalMask* vertLocalMask [[buffer(11)]],
    device const MeshletBox32* meshletBoxes32 [[buffer(12)]],
    device const MeshletBox32* superBoxes [[buffer(13)]],
    device uint4* vtTop4Out [[buffer(14)]],
    device float4* prevPos4 [[buffer(15)]],
    device const uint4* faceAdj4 [[buffer(16)]],
    device atomic_uint* doDiscFlag [[buffer(17)]],
    device const uint4* virtSampleInfo [[buffer(18)]],
#if MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(19)]],
#endif
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mode = atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed);
    if (mode == 0u) return;
    bool full = !MS_REGULAR_HIGH || mode == 1u;
#if MS_BODY_FILTER == 0
    device const uint* reordBodyIds = nullptr;
#endif
    if (full && tgId == 0u && sgId == 0u && lane == 0u) {
        atomic_store_explicit(&doDiscFlag[4], 0u, memory_order_relaxed);
    }
    uint q = tgId * MS_VT_SG_PER_TG + sgId;
    if (q >= u.queryClusterCount || u.vertexCount == 0u || u.totalQueryCount == 0u) return;

    threadgroup uint sWork[MS_VT_SG_PER_TG][MS_CAND_CAP];
    threadgroup MsVtQueueScratch sQueue[MS_VT_SG_PER_TG];
#if MS_TOP_K == 8
    atomic_store_explicit(&sQueue[sgId].ownerMask[lane], 0u, memory_order_relaxed);
#endif
    uint prefixMask = (1u << lane) - 1u;

    uint2 span = clusterSpan[q];
    uint vStart = span.x, vCnt = min(span.y, 32u);
    bool slotActive = (lane < vCnt) && (vStart + lane < u.totalQueryCount);
    uint myRv = slotActive ? (vStart + lane) : min(vStart, u.totalQueryCount - 1u);
    bool isVirt = MS_HAS_VIRTUAL && (myRv >= u.vertexCount);
    uint myU0 = myRv, myU1 = myRv;
    if (isVirt) {
        uint4 vs = virtSampleInfo[myRv - u.vertexCount];
        myU0 = min(vs.x, u.vertexCount - 1u);
        myU1 = min(vs.y, u.vertexCount - 1u);
    }

    float3 myP = pos4[myRv].xyz;
    // Record prevPos4 before filtering non-finite lanes so #101 detects NaN/Inf on the next frame.
    if (full && slotActive && !isVirt) prevPos4[myRv] = float4(myP, 0.0f);
    bool active = slotActive && !msNonFinite3(myP);
    if (!simd_any(active)) {
        if (slotActive) {
            vtTop4Out[myRv * MS_CAND_STRIDE4] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
            vtTop4Out[myRv * 2u + 1u] = uint4(MS_INVALID_ID);
#endif
        }
        return;
    }

    // FP16 query bounds in the frame ms_build_boxes used for this step's boxes.
    float4 frame = msFrame(u, pos4);
    float3 safeP = active ? myP : frame.xyz;
    half3 myLoH = msRoundDownHalf3(msToFrameLo(safeP, frame));
    half3 myHiH = msRoundUpHalf3(msToFrameHi(safeP, frame));
    MeshletVertLocalMask myLoc = vertLocalMask[myRv];
    half3 qLoH = msRoundDownHalf3(msToFrameLo(simd_min(active ? myP : float3(MS_FLT_MAX)), frame));
    half3 qHiH = msRoundUpHalf3(msToFrameHi(simd_max(active ? myP : float3(-MS_FLT_MAX)), frame));

    float r2 = u.queryRadiusSq;
    uint maxSlot = u.meshletCount * 32u;
    Top4 top = msInitTop4(r2);

    // Warm-start top-4 from previous frame + lane neighbors + adjacent faces
    uint prevX = MS_INVALID_ID;
    {
        bool adjLoaded = false;
        MeshletDirectNeighbors myAdj0;
        if (active) {
            uint4 prev = vtTop4In[myRv * MS_CAND_STRIDE4];
            prevX = prev.x & MS_ID_MASK;
            if (prevX < maxSlot) {
#if MS_TOP_K == 4
                top = msOwnFaces(prev, myP, r2, maxSlot, meshletFaceReordVerts, pos4, false);
#else
                #pragma unroll
                for (uint k = 0u; k < 4u; k++) {
                    msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(prev, k) & MS_ID_MASK, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
                }
                uint4 prevHi = vtTop4In[myRv * 2u + 1u];
                if (any(prevHi != uint4(MS_INVALID_ID))) {
                    #pragma unroll
                    for (uint k = 0u; k < 4u; k++) {
                        msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                     msLane4(prevHi, k) & MS_ID_MASK, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
                    }
                }
#endif
            }
        }
        uint nbr1 = simd_shuffle_xor(prevX, 1), nbr4 = simd_shuffle_xor(prevX, 4);
        if (active && top.worst > 0.25f * r2) {
            msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr1, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
            msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr4, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
        }
        if (active) {
            msTop4PromoteTop2(top);
            uint s0 = top.b0, s1 = top.b1;
            if (s0 < maxSlot) {
                uint4 fa = faceAdj4[s0];
                #pragma unroll
                for (uint k = 0u; k < 3u; k++) {
                    msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(fa, k), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
                }
            }
            if (s1 < maxSlot) {
                uint4 fa = faceAdj4[s1];
                #pragma unroll
                for (uint k = 0u; k < 3u; k++) {
                    msTestVtFace(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(fa, k), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
                }
            }
        }
    }

    // FP16 culls only: relative + absolute slack keeps them conservative even when r^2 is subnormal in half.
    half worstD2H = half(top.worst * 1.005f + 1.0e-6f);
    half creaseH  = half(MS_CREASE_R2 * 1.005f + 1.0e-6f);

    // 2-level SuperBox32 + MeshletBox32 FP16 broadphase
    bool anyVirt = simd_any(active && isVirt);
    uint head = 0u, tail = MS_CAND_CAP;
    half sgMaxWorstH = half(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);

    uint numBlk = (u.meshletCount + 31u) >> 5u;
    uint numSuperBlk = (numBlk + 31u) >> 5u;
    for (uint sb = 0u; sb < numSuperBlk; sb++) {
        uint s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < numBlk) {
            half3 sLo = half3(superBoxes[sb].minX[lane], superBoxes[sb].minY[lane], superBoxes[sb].minZ[lane]);
            half3 sHi = half3(superBoxes[sb].maxX[lane], superBoxes[sb].maxY[lane], superBoxes[sb].maxZ[lane]);
            half3 sg = max(max(sLo - qHiH, qLoH - sHi), half3(0.0h));
            sHit = (fma(sg.x, sg.x, fma(sg.y, sg.y, sg.z * sg.z)) <= sgMaxWorstH);
        }
        uint sMask = uint(simd_vote::vote_t(simd_ballot(sHit)));
        while (sMask != 0u) {
            uint blk = (sb << 5u) + ctz(sMask);
            sMask &= (sMask - 1u);
            uint m = (blk << 5u) + lane;
            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                half3 mLo = half3(meshletBoxes32[blk].minX[lane], meshletBoxes32[blk].minY[lane], meshletBoxes32[blk].minZ[lane]);
                half3 mHi = half3(meshletBoxes32[blk].maxX[lane], meshletBoxes32[blk].maxY[lane], meshletBoxes32[blk].maxZ[lane]);
                half3 g = max(max(mLo - qHiH, qLoH - mHi), half3(0.0h));
                half cd2 = fma(g.x, g.x, fma(g.y, g.y, g.z * g.z));
                hitZero = (cd2 == 0.0h);
                hitFar  = (cd2 > 0.0h) && (cd2 <= sgMaxWorstH);
            }
            uint zeroMask = uint(simd_vote::vote_t(simd_ballot(hitZero)));
            uint farMask = uint(simd_vote::vote_t(simd_ballot(hitFar)));
            uint nZ = popcount(zeroMask), nF = popcount(farMask);
            if (nZ + nF > 0u) {
                if (head + nZ + (MS_CAND_CAP - tail) + nF > MS_CAND_CAP) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    msFlushCandList(sWork[sgId], head, tail, lane, prefixMask, active, isVirt, anyVirt,
                                    myU0, myU1, myP, myLoH, myHiH, myLoc, creaseH, &sQueue[sgId],
                                    meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, reordBodyIds, top, worstD2H);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    head = 0u; tail = MS_CAND_CAP;
                    sgMaxWorstH = half(simd_max(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
                }
                // The discovery ballots also give each lane its stable offset.
                if (nZ > 0u) {
                    uint offZ = MS_REGULAR_HIGH ? popcount(zeroMask & prefixMask) : simd_prefix_exclusive_sum(uint(hitZero));
                    if (hitZero) sWork[sgId][head + offZ] = m;
                    head += nZ;
                }
                if (nF > 0u) {
                    uint offF = MS_REGULAR_HIGH ? popcount(farMask & prefixMask) : simd_prefix_exclusive_sum(uint(hitFar));
                    if (hitFar) sWork[sgId][tail - 1u - offF] = m;
                    tail -= nF;
                }
            }
        }
    }
    if (head > 0u || tail < MS_CAND_CAP) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        msFlushCandList(sWork[sgId], head, tail, lane, prefixMask, active, isVirt, anyVirt,
                        myU0, myU1, myP, myLoH, myHiH, myLoc, creaseH, &sQueue[sgId],
                        meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, reordBodyIds, top, worstD2H);
    }

    uint origV = 0u;
    if (active) {
#if MS_TOP_K == 8
        if (top.d0 < MS_CREASE_R2 || top.d1 < MS_CREASE_R2 || top.d2 < MS_CREASE_R2 || top.d3 < MS_CREASE_R2 ||
            top.d4 < MS_CREASE_R2 || top.d5 < MS_CREASE_R2 || top.d6 < MS_CREASE_R2 || top.d7 < MS_CREASE_R2) {
            MeshletDirectNeighbors adj0 = reordVertAdj8[myU0];
            msTagLocalSlot(top.b0, top.d0, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b1, top.d1, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b2, top.d2, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b3, top.d3, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b4, top.d4, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b5, top.d5, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b6, top.d6, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b7, top.d7, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv * 2u] = uint4(top.b0, top.b1, top.b2, top.b3);
        vtTop4Out[myRv * 2u + 1u] = uint4(top.b4, top.b5, top.b6, top.b7);
#else
        if (top.d0 < MS_CREASE_R2 || top.d1 < MS_CREASE_R2 || top.d2 < MS_CREASE_R2 || top.d3 < MS_CREASE_R2) {
            MeshletDirectNeighbors adj0 = reordVertAdj8[myU0];
            msTagLocalSlot(top.b0, top.d0, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b1, top.d1, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b2, top.d2, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b3, top.d3, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv] = uint4(top.b0, top.b1, top.b2, top.b3);
#endif
        if (!isVirt) origV = reordToOrigV[myRv];
    } else if (slotActive) {
        vtTop4Out[myRv * MS_CAND_STRIDE4] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
        vtTop4Out[myRv * 2u + 1u] = uint4(MS_INVALID_ID);
#endif
    }

    msEmitVtTop4(active && !isVirt, origV, lane, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 4: Local-Propagation Reuse VT (clean CFL steps only)
// ============================================================================
inline void msReverifyOwnFace(
    uint packedSlot, uint u0, uint u1, bool isVirt, float3 myP,
    uint maxSlot, uint faceCount,
    device const MeshletFace* meshletFaceReordVerts, device const float4* pos4,
    device const uint* reordBodyIds,
    thread Top4& top
) {
    if (packedSlot == MS_INVALID_ID) return;
    uint slot = packedSlot & MS_ID_MASK;
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    float thresh = ((packedSlot & MS_LOCAL_BIT) != 0u) ? min(top.worst, MS_CREASE_R2) : top.worst;
    uint4 fv = uint4(meshletFaceReordVerts[slot]);
    if (fv.w >= faceCount) return;
    uint ra = fv.x, rb = fv.y, rc = fv.z;
    if (!msAcceptBody(u0, ra, reordBodyIds)) return;
#if MS_BODY_FILTER != 2
    if (u0 == ra || u0 == rb || u0 == rc) return;
    if (isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
#endif
    float td2 = fcd_tri_dist_sq_bounded_branchless(pos4[ra].xyz, pos4[rb].xyz, pos4[rc].xyz, myP, thresh);
    if (td2 < thresh) msTop4Insert(top, packedSlot, td2);
}

kernel void ms_reuse_vt(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const uint* reordToOrigV [[buffer(2)]],
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(3)]],
    device const uint4* vtTop4In [[buffer(4)]],
    device uint4* vtTop4Out [[buffer(5)]],
    device const MeshletFace* meshletFaceReordVerts [[buffer(6)]],
    device const uint4* faceAdj4 [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* vtPairV [[buffer(9)]],
    device uint* vtPairF [[buffer(10)]],
    device atomic_uint* doDiscFlag [[buffer(11)]],
    device const uint4* virtSampleInfo [[buffer(12)]],
#if MS_REGULAR_HIGH && MS_BODY_FILTER != 2
    device const uint* creaseSoA [[buffer(13)]],
#if MS_BODY_FILTER == 1
    device const uint* reordBodyIds [[buffer(14)]],
#endif
#elif MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(13)]],
#endif
    uint rv [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) != 0u) return;
#if MS_BODY_FILTER == 0
    device const uint* reordBodyIds = nullptr;
#endif
    if (u.vertexCount == 0u || u.totalQueryCount == 0u) return;

    uint maxSlot = u.meshletCount * 32u;
    bool active = (rv < u.totalQueryCount);
    bool isVirt = MS_HAS_VIRTUAL && (rv >= u.vertexCount);
    uint4 own = active ? vtTop4In[rv * MS_CAND_STRIDE4] : uint4(MS_INVALID_ID);
    uint own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    uint simdN1 = simd_shuffle_xor(own0Id, 1);
    uint simdN2 = simd_shuffle_xor(own0Id, 2);
    uint simdN4 = simd_shuffle_xor(own0Id, 4);

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint origV = 0u;

    if (active) {
        uint u0 = rv, u1 = rv, wingSv = MS_INVALID_ID, startK = 0u;
        MeshletDirectNeighbors myAdj;
        bool adjLoaded = false;
        bool hasSeed = (own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN4 < maxSlot);
        if (!isVirt) {
            myAdj = reordVertAdj8[rv];
            adjLoaded = true;
            if (!hasSeed) {
                for (uint tk = 0u; tk < 8u; tk++) {
                    uint nb = (tk < 4u) ? msLane4(uint4(myAdj.first), tk) : msLane4(uint4(myAdj.second), tk - 4u);
#if MS_RING_MORE
                    if (tk == 7u) nb = msRingSlot7(nb, reordVertAdj8);
#endif
                    if (nb >= u.vertexCount) break;
                    if ((vtTop4In[nb * MS_CAND_STRIDE4].x & MS_ID_MASK) < maxSlot) { hasSeed = true; startK = 2u + tk; break; }
                }
            }
        } else {
            uint4 vs = virtSampleInfo[rv - u.vertexCount];
            u0 = min(vs.x, u.vertexCount - 1u);
            u1 = min(vs.y, u.vertexCount - 1u);
            wingSv = vs.w;
            if (!hasSeed) {
                hasSeed = (simdN2 < maxSlot) ||
                          ((vtTop4In[u0 * MS_CAND_STRIDE4].x & MS_ID_MASK) < maxSlot) ||
                          ((vtTop4In[u1 * MS_CAND_STRIDE4].x & MS_ID_MASK) < maxSlot) ||
                          (wingSv < u.totalQueryCount && (vtTop4In[wingSv * MS_CAND_STRIDE4].x & MS_ID_MASK) < maxSlot);
            }
        }

        bool probeCrease = false;
#if MS_REGULAR_HIGH && MS_BODY_FILTER != 2
        // A cold row can only have gained a crease since the last VT
        // discovery if some relative travel has accumulated.
        probeCrease = !isVirt && (hasSeed || as_type<float>(atomic_load_explicit(&doDiscFlag[5], memory_order_relaxed)) > 0.0f)
                      && creaseSoA[rv] < maxSlot;
#endif
        if (!hasSeed && !probeCrease) {
            vtTop4Out[rv * MS_CAND_STRIDE4] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
            vtTop4Out[rv * 2u + 1u] = uint4(MS_INVALID_ID);
#endif
        } else {
            float3 myP = pos4[rv].xyz;

            // 1) Own previous top-K
            if (own0Id < maxSlot) {
#if MS_TOP_K == 4
                top = msOwnFaces(own, myP, u.queryRadiusSq, maxSlot, meshletFaceReordVerts, pos4, true);
#else
                #pragma unroll
                for (uint k = 0u; k < 4u; k++) {
                    msReverifyOwnFace(msLane4(own, k), u0, u1, isVirt, myP, maxSlot, u.faceCount,
                                      meshletFaceReordVerts, pos4, reordBodyIds, top);
                }
                uint4 ownHi = vtTop4In[rv * 2u + 1u];
                if (any(ownHi != uint4(MS_INVALID_ID))) {
                    #pragma unroll
                    for (uint k = 0u; k < 4u; k++) {
                        msReverifyOwnFace(msLane4(ownHi, k), u0, u1, isVirt, myP, maxSlot, u.faceCount,
                                          meshletFaceReordVerts, pos4, reordBodyIds, top);
                    }
                }
#endif
            }

            // 2) Spatial + topological neighbor seed propagation
            uint lastNs = MS_INVALID_ID, lastNs2 = MS_INVALID_ID;
            uint kLim = isVirt ? (MS_REGULAR_HIGH ? 12u : 8u) : (hasSeed ? 10u : 0u);
            for (uint k = startK; k < kLim && top.worst > 0.0f; k++) {
                uint ns = MS_INVALID_ID;
                if (!isVirt) {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN4;
                    else {
                        uint tk = k - 2u;
                        uint nb = (tk < 4u) ? msLane4(uint4(myAdj.first), tk) : msLane4(uint4(myAdj.second), tk - 4u);
#if MS_RING_MORE
                        if (tk == 7u) nb = msRingSlot7(nb, reordVertAdj8);
#endif
                        if (nb >= u.vertexCount) break;
                        ns = vtTop4In[nb * MS_CAND_STRIDE4].x & MS_ID_MASK;
                    }
                } else {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN2;
                    else if (k == 2u) ns = simdN4;
#if MS_REGULAR_HIGH
                    else if (k < 11u) {
                        // Interleave both endpoints' first four physical slots.
                        uint endpoint = (k & 1u) ? u0 : u1;
                        ns = vtTop4In[endpoint * MS_CAND_STRIDE4][(k - 3u) >> 1u] & MS_ID_MASK;
                    }
#else
                    else if (k == 3u) ns = vtTop4In[u0 * MS_CAND_STRIDE4].x & MS_ID_MASK;
                    else if (k == 4u) ns = vtTop4In[u0 * MS_CAND_STRIDE4].y & MS_ID_MASK;
                    else if (k == 5u) ns = vtTop4In[u1 * MS_CAND_STRIDE4].x & MS_ID_MASK;
                    else if (k == 6u) ns = vtTop4In[u1 * MS_CAND_STRIDE4].y & MS_ID_MASK;
#endif
                    else ns = (wingSv < u.totalQueryCount) ? (vtTop4In[wingSv * MS_CAND_STRIDE4].x & MS_ID_MASK) : MS_INVALID_ID;
                }
                if (ns < maxSlot && ns != lastNs && ns != lastNs2) {
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 ns, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
                    lastNs2 = lastNs;
                    lastNs = ns;
                }
            }

#if MS_REGULAR_HIGH && MS_BODY_FILTER != 2
            // The discovery boxes are stale here. Test the current triangle
            // before snapshotting survivors, including when history was empty.
            if (probeCrease) {
                for (uint j = 0u; j < 8u && top.worst > 0.0f; ++j) {
                    uint cs = creaseSoA[j * u.vertexCount + rv];
                    if (cs >= maxSlot) break;
                    if (msTop4Contains(top, cs)) continue;
                    uint4 fv = uint4(meshletFaceReordVerts[cs]);
                    if (fv.w >= u.faceCount || any(fv.xyz == rv) || !msAcceptBody(rv, fv.x, reordBodyIds)) continue;
                    float3 a = pos4[fv.x].xyz, b = pos4[fv.y].xyz, c = pos4[fv.z].xyz;
                    float lim = min(top.worst, MS_CREASE_R2);
                    if (fcd_point_box_dist_sq(myP, min(a, min(b, c)), max(a, max(b, c))) >= lim) continue;
                    float d2 = fcd_tri_dist_sq_bounded_branchless(a, b, c, myP, lim);
                    if (d2 < lim) msTop4Insert(top, cs | MS_LOCAL_BIT, d2);
                }
            }
#endif
            // 3) 1-ring edge-adjacent face expansion around surviving seeds (+ 2-hop slot 3 on closest)
#if MS_TOP_K == 8
            msTop4PromoteTop4(top);
#else
            msTop4PromoteBest(top);
#endif
            uint4 surv = uint4(
                (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
            );
#if MS_TOP_K == 8
            uint4 survHi = (surv.w < maxSlot) ? uint4(
                (top.b4 != MS_INVALID_ID && (top.b4 & MS_LOCAL_BIT) == 0u) ? (top.b4 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b5 != MS_INVALID_ID && (top.b5 & MS_LOCAL_BIT) == 0u) ? (top.b5 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b6 != MS_INVALID_ID && (top.b6 & MS_LOCAL_BIT) == 0u) ? (top.b6 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b7 != MS_INVALID_ID && (top.b7 & MS_LOCAL_BIT) == 0u) ? (top.b7 & MS_ID_MASK) : MS_INVALID_ID
            ) : uint4(MS_INVALID_ID);
#endif
            for (uint j = 0u; j < 4u && top.worst > 0.0f; j++) {
                uint s = msLane4(surv, j);
                if (s >= maxSlot) continue;
                uint4 fa = faceAdj4[s];
                uint mLim = (j == 0u) ? 4u : 3u;
                for (uint m = 0u; m < mLim; m++) {
                    uint nf = msLane4(fa, m);
                    if (nf >= maxSlot) break;
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 nf, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
                }
            }
#if MS_TOP_K == 8
            if (surv.w < maxSlot && top.worst > 0.0f) {
                for (uint j = 0u; j < 4u && top.worst > 0.0f; j++) {
                    uint s = msLane4(survHi, j);
                    if (s >= maxSlot) continue;
                    uint4 fa = faceAdj4[s];
                    for (uint m = 0u; m < 3u; m++) {
                        uint nf = msLane4(fa, m);
                        if (nf >= maxSlot) break;
                        msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                     nf, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, reordBodyIds, top);
                    }
                }
            }
#endif

            msPromoteDiverseSlot0(top, u.queryRadiusSq);
            vtTop4Out[rv * MS_CAND_STRIDE4] = uint4(top.b0, top.b1, top.b2, top.b3);
#if MS_TOP_K == 8
            vtTop4Out[rv * 2u + 1u] = uint4(top.b4, top.b5, top.b6, top.b7);
#endif
            if (!isVirt) { origV = reordToOrigV[rv]; doEmit = true; }
        }
    }

    msEmitVtTop4(doEmit, origV, lane, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// EE Discovery & Reuse Helpers
// ============================================================================
struct QueryEdge {
    uint re, origE, u0, u1;
    float3 p0, d1, loP, hiP;
    float aLenSq, invA;
};

inline QueryEdge msLoadQueryEdge(uint re, uint origE, uint u0, uint u1, device const float4* pos4) {
    float3 p0 = pos4[u0].xyz, p1 = pos4[u1].xyz, d1 = p1 - p0;
    float aLenSq = dot(d1, d1);
    return { re, origE, u0, u1, p0, d1, min(p0, p1), max(p0, p1), aLenSq, fcd_edge_inv_len_sq(aLenSq) };
}

inline float msPointSegSq(float3 point, float3 start, float3 end) {
    float3 edge = end - start;
    float3 fromStart = point - start;
    float3 fromEnd = point - end;
    if (fcd_dot(edge, fromStart) <= 0.0f) return fcd_dot(fromStart, fromStart);
    if (fcd_dot(edge, fromEnd) >= 0.0f) return fcd_dot(fromEnd, fromEnd);
    float3 area = fcd_cross(edge, fromStart);
    return fcd_dot(area, area) / fcd_dot(edge, edge);
}

// In a tight fold the squared gap can be much smaller than the rounding
// error from reconstructing the two closest points in world coordinates.
inline float msNearEdgeDistSq(float3 a, float3 b, float3 c, float3 d) {
    float3 u = b - a, v = d - c, gap = c - a;
    float3 normal = fcd_cross(u, v);
    float denom = fcd_dot(normal, normal);
    // Anchor each line at the endpoint closer to its projected closest point.
    if (fcd_dot(fcd_cross(gap, v), normal) > 0.5f * denom) {
        float3 tmp = a; a = b; b = tmp;
    }
    if (fcd_dot(fcd_cross(gap, u), normal) > 0.5f * denom) {
        float3 tmp = c; c = d; d = tmp;
    }
    u = b - a; v = d - c; gap = c - a;
    normal = fcd_cross(u, v);
    denom = fcd_dot(normal, normal);
    float s = fcd_dot(fcd_cross(gap, v), normal), t = fcd_dot(fcd_cross(gap, u), normal);
    if (denom > 1.0e-12f * fcd_dot(u, u) * fcd_dot(v, v) &&
        s >= 0.0f && s <= denom && t >= 0.0f && t <= denom) {
        float height = fcd_dot(gap, normal);
        return height * height / denom;
    }
    const float acd = msPointSegSq(a, c, d);
    const float bcd = msPointSegSq(b, c, d);
    const float cab = msPointSegSq(c, a, b);
    const float dab = msPointSegSq(d, a, b);
    const float first = acd < bcd ? acd : bcd;
    const float second = cab < dab ? cab : dab;
    return first < second ? first : second;
}

inline float msRankDistSq(thread const QueryEdge& qe, device const float4* pos4, float3 q0, float3 q1) {
    float3 d2 = q1 - q0;
    float gap = fcd_edge_dist_sq_branchless(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, d2);
#if MS_SPATIAL
    // Re-evaluate very tight rankings using the original endpoints.
    if (gap <= 1.0e-5f * max(qe.aLenSq, dot(d2,d2))) {
        return msNearEdgeDistSq(qe.p0, pos4[qe.u1].xyz, q0, q1);
    }
#endif
    return gap;
}

inline uint4 msConsumeRev(uint readRev, uint re, device uint4* eeRevIn, thread bool& hasRev) {
    if (readRev == 0u) { hasRev = false; return uint4(MS_INVALID_ID); }
    uint4 rev = eeRevIn[re];
    hasRev = any(rev != uint4(MS_INVALID_ID));
    if (hasRev) eeRevIn[re] = uint4(MS_INVALID_ID);
    return rev;
}

#if MS_REGULAR_HIGH
inline uint4 msDecodeRev(uint4 rev, uint edgeCount, device const uint* origToReordE) {
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        rev[j] = rev[j] < edgeCount ? origToReordE[rev[j]] : MS_INVALID_ID;
    }
    return rev;
}
#endif

inline uint msReverseBase(uint re, uint origE, uint step) {
#if MS_REGULAR_HIGH
    return (origE + step) & 3u;
#else
    return ((re * 2654435761u) + step) & 3u;
#endif
}

inline bool msHasVirtSeed(uint vCnt, uint vBase, uint totalQueryCount, uint maxSlot, device const uint4* vtTop4Slot) {
    uint lim = min(vCnt, 32u);
    for (uint vi = 0u; vi < lim; vi++) {
        uint sv = vBase + vi;
        if (sv < totalQueryCount && (vtTop4Slot[sv * MS_CAND_STRIDE4].x & MS_ID_MASK) < maxSlot) return true;
    }
    return false;
}

inline void msReverifyOwnEdges(
    uint4 own, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4, device const uint* reordBodyIds, thread Top4& top
) {
    if (own.x == MS_INVALID_ID) return;
#if MS_TOP_K == 4
    float4 ds = float4(top.worst);
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint oe = own[k] & MS_ID_MASK;
        if (oe < edgeCount) {
            uint4 e = msEdgeInfo(reordEdgeInfo[oe]);
            float3 q0 = pos4[e.x].xyz;
            float3 q1 = pos4[e.y].xyz;
#if MS_SPATIAL
            // Cached edges bypass the refitted boxes, which reject invalid endpoints.
            if (msNonFinite3(q0) || msNonFinite3(q1)) continue;
#endif
            ds[k] = msRankDistSq(qe, pos4, q0, q1);
        }
    }
    top = msPackOwn(own, ds, top.worst);
#else
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        uint packed = msLane4(own, k);
        if (packed == MS_INVALID_ID) continue;
        uint oe = packed & MS_ID_MASK;
        if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) continue;
        float thresh = ((packed & MS_LOCAL_BIT) != 0u) ? min(top.worst, MS_CREASE_R2) : top.worst;
        uint4 oInfo = msEdgeInfo(reordEdgeInfo[oe]);
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        if (!msAcceptBody(qe.u0, oInfo.x, reordBodyIds)) continue;
#if MS_SPATIAL
        float3 q0 = pos4[oInfo.x].xyz;
        float3 q1 = pos4[oInfo.y].xyz;
        // Cached edges bypass the refitted boxes, which reject invalid endpoints.
        if (msNonFinite3(q0) || msNonFinite3(q1)) continue;
        float dist2 = msRankDistSq(qe, pos4, q0, q1);
#else
        float3 q0 = pos4[oInfo.x].xyz;
        float dist2 = msRankDistSq(qe, pos4, q0, pos4[oInfo.y].xyz);
#endif
        if (dist2 < thresh) msTop4Insert(top, packed, dist2);
    }
#endif
}

template<bool DO_REV_SCATTER>
inline void msTestEeCandT(
    thread const QueryEdge& qe, uint oe, uint edgeCount, uint vertexCount,
    float revGateSq, uint revSlot,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device atomic_uint* eeRevOut,
    device const uint* reordBodyIds,
    thread Top4& top
) {
    // The shared-endpoint check below also excludes the query edge itself.
    if (oe >= edgeCount || msTop4Contains(top, oe)) return;
    if (!DO_REV_SCATTER && top.worst == 0.0f) return;
    uint4 oInfo = msEdgeInfo(reordEdgeInfo[oe]);
    bool isHi = (oInfo.z > qe.origE);
    if (!isHi && !DO_REV_SCATTER) return;
    uint v0 = oInfo.x, v1 = oInfo.y;
    if (!msAcceptBody(qe.u0, v0, reordBodyIds)) return;
#if MS_BODY_FILTER != 2
    if (qe.u0 == v0 || qe.u0 == v1 || qe.u1 == v0 || qe.u1 == v1) return;
#endif

    float3 q0 = pos4[v0].xyz, q1 = pos4[v1].xyz;
    float gap2 = fcd_box_dist_sq(qe.loP, qe.hiP, min(q0, q1), max(q0, q1));
    if (DO_REV_SCATTER && !isHi) {
        if (gap2 < revGateSq) {
#if MS_REGULAR_HIGH
            // The winner must be independent of meshlet order and lane scheduling.
            atomic_fetch_min_explicit(&eeRevOut[oe * 4u + (revSlot & 3u)], qe.origE, memory_order_relaxed);
#elif MS_SPATIAL
            // Multiple queries can target the same reverse hint. The slot
            // starts at MS_INVALID_ID, so the lowest index always wins.
            atomic_fetch_min_explicit(&eeRevOut[oe * 4u + (revSlot & 3u)], qe.re, memory_order_relaxed);
#else
            atomic_store_explicit(&eeRevOut[oe * 4u + (revSlot & 3u)], qe.re, memory_order_relaxed);
#endif
        }
        return;
    }
    if (gap2 >= top.worst) return;

    float dist2 = msRankDistSq(qe, pos4, q0, q1);
    if (dist2 >= top.worst) return;

    bool isLoc = false;
#if MS_BODY_FILTER != 2
    // Either endpoint can witness locality. Reduce both 8-entry rings
    // together so that neither load depends on the first comparison.
    MeshletDirectNeighbors a0 = reordVertAdj8[qe.u0], a1 = reordVertAdj8[qe.u1];
    MeshletRing x(v0), y(v1);
    isLoc = any((a0.first == x) | (a0.first == y) | (a0.second == x) | (a0.second == y) |
                (a1.first == x) | (a1.first == y) | (a1.second == x) | (a1.second == y))
         || msRingMoreHas(v0, a0, reordVertAdj8) || msRingMoreHas(v1, a0, reordVertAdj8)
         || msRingMoreHas(v0, a1, reordVertAdj8) || msRingMoreHas(v1, a1, reordVertAdj8);
    if (isLoc && dist2 >= MS_CREASE_R2) return;
#endif
    msTop4Insert(top, oe | (isLoc ? MS_LOCAL_BIT : 0u), dist2);
}

inline void msTestEeCand(
    thread const QueryEdge& qe, uint oe, uint edgeCount, uint vertexCount,
    float revGateSq, uint revSlot, bool doRevScatter,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device atomic_uint* eeRevOut,
    device const uint* reordBodyIds,
    thread Top4& top
) {
    if (doRevScatter) {
        msTestEeCandT<true>(qe, oe, edgeCount, vertexCount, revGateSq, revSlot,
                            reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
    } else {
        msTestEeCandT<false>(qe, oe, edgeCount, vertexCount, 0.0f, 0u,
                             reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
    }
}

inline void msTestEeQuad(
    uint4 q, uint count, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    float revGateSq, uint revSlot, bool doRevScatter,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device atomic_uint* eeRevOut,
    device const uint* reordBodyIds,
    thread Top4& top
) {
    #pragma unroll
    for (uint k = 0u; k < 4u; k++) {
        if (k < count) {
            msTestEeCand(qe, msLane4(q, k), edgeCount, vertexCount, revGateSq, revSlot + k, doRevScatter,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
        }
    }
}

#if MS_REGULAR_HIGH
// Full discovery, VT-only refresh and reuse all use the same VT slots and
// priority. A virtual sample may send the same face to a different hint slot.
inline void msSeedRegularEe(
    constant MeshletParams& u, thread const QueryEdge& qe, uint revSlot,
    uint4 vt0, uint4 vt1, uint vBase, uint totalQ, uint maxSlot,
    device const uint4* vtTop4Slot, device const uint4* meshletFaceReordEdges4,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device atomic_uint* eeRevOut,
    device const uint* reordBodyIds, thread Top4& top
) {
#if MS_TOP_K == 8
    uint4 vt0Hi = vt0.w < maxSlot ? vtTop4Slot[qe.u0 * 2u + 1u] & MS_ID_MASK : uint4(MS_INVALID_ID);
#endif
    for (uint qi = 0u; qi < totalQ; ++qi) {
        uint qv = qi == 0u ? qe.u0 : (qi == 1u ? qe.u1 : vBase + qi - 2u);
        if (qv >= u.totalQueryCount) break;
        uint4 vts = qi == 0u ? vt0 : (qi == 1u ? vt1 : vtTop4Slot[qv * MS_CAND_STRIDE4] & MS_ID_MASK);
        uint halves = vts.w < maxSlot ? MS_CAND_STRIDE4 : 1u;
        for (uint hi = 0u; hi < halves; ++hi) {
#if MS_TOP_K == 8
            if (hi != 0u) vts = qi == 0u ? vt0Hi : vtTop4Slot[qv * 2u + 1u] & MS_ID_MASK;
#endif
            #pragma unroll
            for (uint fj = 0u; fj < 4u; ++fj) {
                uint slot = vts[fj];
                if (slot >= maxSlot) continue;
#if MS_TOP_K == 8
                if (qi == 1u && (any(vt0 == slot) || any(vt0Hi == slot))) continue;
#else
                if (qi == 1u && any(vt0 == slot)) continue;
#endif
                bool doScat = fj <= 1u;
                uint4 fe = meshletFaceReordEdges4[slot];
                if (fe.w <= qe.origE && !doScat) continue;
                uint rs = revSlot + qi + fj + 2u * hi;
                msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, u.queryRadiusSq, rs, doScat,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
            }
        }
    }
}
#endif

inline void msTestEeCreaseQuad(
    uint4 q, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4, device const uint* reordBodyIds, thread Top4& top
) {
#if MS_BODY_FILTER == 2
    return;
#endif
    float thresh = min(top.worst, MS_CREASE_R2);
    if (thresh <= 0.0f) return;
    for (uint k = 0u; k < 4u; k++) {
        uint oe = msLane4(q, k);
        if (oe >= edgeCount) break;
        if (oe == qe.re || msTop4Contains(top, oe)) continue;
        uint4 oInfo = msEdgeInfo(reordEdgeInfo[oe]);
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        if (!msAcceptBody(qe.u0, oInfo.x, reordBodyIds)) continue;
        if (oInfo.x == qe.u0 || oInfo.x == qe.u1 || oInfo.y == qe.u0 || oInfo.y == qe.u1) continue;
        float3 q0 = pos4[oInfo.x].xyz, q1 = pos4[oInfo.y].xyz;
        if (fcd_box_dist_sq(qe.loP, qe.hiP, min(q0, q1), max(q0, q1)) >= thresh) continue;
        float dist2 = msRankDistSq(qe, pos4, q0, q1);
        if (dist2 < thresh) {
            msTop4Insert(top, oe | MS_LOCAL_BIT, dist2);
            thresh = min(top.worst, MS_CREASE_R2);
        }
    }
}

// During reuse, check a rotating neighbor's leading VT face.
// Check its edges normally, without sending additional reverse hints.
inline void msPullVtLeaders(
    constant MeshletParams& u, thread const QueryEdge& qe, uint u0, uint u1,
    uint origE, uint maxSlot, uint vt0x, uint vt1x,
    device const uint4* vtTop4Slot, device const uint4* meshletFaceReordEdges4,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device const uint* reordBodyIds,
    thread Top4& top
) {
    uint slot = u.stepIdx & 7u;
    for (uint i = 0u; i < 2u; ++i) {
        MeshletDirectNeighbors adj = reordVertAdj8[i == 0u ? u0 : u1];
        uint nb = (slot < 4u) ? msLane4(uint4(adj.first), slot) : msLane4(uint4(adj.second), slot - 4u);
#if MS_RING_MORE
        if (slot == 7u) nb = msRingSlot7(nb, reordVertAdj8);
#endif
        if (nb >= u.vertexCount || nb == u0 || nb == u1) continue;
        uint f = vtTop4Slot[nb * MS_CAND_STRIDE4].x & MS_ID_MASK;
        if (f >= maxSlot || f == vt0x || f == vt1x) continue;
        uint4 fe = meshletFaceReordEdges4[f];
        if (fe.w <= origE) continue;
        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
    }
}

template<uint COUNT, bool USE_EXTRA>
inline void msPullEdgeNeighborsT(
    uint re, uint stepIdx, thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const uint4* reordEdgeAdj4, device const uint4* reordEdgeAdjExtra4,
    device const uint4* eeTop4In, device const MeshletEdge* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8, device const uint* reordBodyIds, thread Top4& top
) {
    uint secSlot = 1u + (stepIdx % 3u);
    uint4 a0 = reordEdgeAdj4[re];
    uint4 a1 = (USE_EXTRA && ((stepIdx & 1u) != 0u || COUNT > 4u)) ? reordEdgeAdjExtra4[re] : uint4(MS_INVALID_ID);
    uint rot = ((stepIdx >> 1u) & 1u) << 1u;
    uint lastCand = MS_INVALID_ID;
    #pragma unroll
    for (uint k = 0u; k < COUNT; k++) {
        if (top.worst == 0.0f) break;
        uint ne;
        if (!USE_EXTRA) {
            ne = msLane4(a0, k);
        } else if (COUNT == 4u) {
            if ((stepIdx & 1u) == 0u) {
                ne = msLane4(a0, k);
            } else if (k < 2u) {
                ne = msLane4(a0, rot + k);
            } else {
                uint cand = msLane4(a1, (rot + (k - 2u)) & 3u);
                ne = (cand < edgeCount) ? cand : msLane4(a0, (rot ^ 2u) + (k - 2u));
            }
        } else {
            ne = (k < 4u) ? msLane4(a0, k) : msLane4(a1, (((stepIdx & 1u) << 1u) + (k - 4u)) & 3u);
        }
        if (ne >= edgeCount) continue;
        uint4 nOwn = eeTop4In[ne * MS_CAND_STRIDE4];
        if (nOwn.x == MS_INVALID_ID) continue;
        uint c0 = nOwn.x & MS_ID_MASK;
        if (c0 != lastCand) {
            msTestEeCandT<false>(qe, c0, edgeCount, vertexCount, 0.0f, 0u,
                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
            lastCand = c0;
        }
        uint rawSec = msLane4(nOwn, secSlot);
        if (rawSec == MS_INVALID_ID) rawSec = nOwn.y;
        if (rawSec != MS_INVALID_ID) {
            uint c1 = rawSec & MS_ID_MASK;
            if (c1 != lastCand) {
                msTestEeCandT<false>(qe, c1, edgeCount, vertexCount, 0.0f, 0u,
                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
                lastCand = c1;
            }
        }
    }
}

inline void msExpandEdgeWings(
    uint wingLim, uint stepIdx, float revGateSq, uint revSlot, bool expandSec, bool scatP0, bool scatAll,
    thread const QueryEdge& qe, uint edgeCount, uint vertexCount,
    device const uint4* reordEdgeAdj4, device const uint4* reordEdgeAdjExtra4,
    device const MeshletEdge* reordEdgeInfo, device const float4* pos4,
    device const MeshletDirectNeighbors* reordVertAdj8,
    device atomic_uint* eeRevOut, device const uint* reordBodyIds, thread Top4& top
) {
    uint4 pids = uint4(
        (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
    );
    if (wingLim == 2u) {
        // Split expansion (PR #63): always expand closest entry + one rotating other live Top-4 entry.
        uint rot = 1u + (stepIdx % 3u);
        uint p0 = pids.x;
        uint p1 = msLane4(pids, rot);
        if (p1 >= edgeCount) p1 = pids.y;
        if (p0 < edgeCount) {
            msTestEeQuad(reordEdgeAdj4[p0], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot, scatP0,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
            if (expandSec) {
                uint4 s0 = reordEdgeAdjExtra4[p0];
                uint off = (stepIdx & 1u) << 1u;
                msTestEeCand(qe, msLane4(s0, off), edgeCount, vertexCount, revGateSq, revSlot + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
                msTestEeCand(qe, msLane4(s0, off + 1u), edgeCount, vertexCount, revGateSq, revSlot + 3u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
            }
        }
        if (p1 < edgeCount && p1 != p0) {
            msTestEeQuad(reordEdgeAdj4[p1], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + 1u, scatAll,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
        }
        return;
    }
    for (uint pi = 0u; pi < wingLim; pi++) {
        uint pid = msLane4(pids, pi);
        if (pid < edgeCount) {
            bool doScat = (pi == 0u) ? scatP0 : scatAll;
            msTestEeQuad(reordEdgeAdj4[pid], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi, doScat,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
            if (expandSec) {
                msTestEeQuad(reordEdgeAdjExtra4[pid], 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
            }
        }
    }
}

inline void msEmitEeTop4(
    bool doEmit, uint origE, uint lane, uint maxEePairs, thread const Top4& top,
    device const MeshletEdge* reordEdgeInfo, device atomic_uint* pairCounts,
    device uint* eePair0, device uint* eePair1
) {
#if MS_TOP_K == 8
    uint4 lo = uint4(MS_INVALID_ID), hi = uint4(MS_INVALID_ID);
    uint cnt = 0u;
    if (doEmit) {
        uint ids[8] = { top.b0, top.b1, top.b2, top.b3, top.b4, top.b5, top.b6, top.b7 };
        #pragma unroll
        for (uint k = 0u; k < 8u; k++) {
            if (ids[k] != MS_INVALID_ID) {
                uint o = msEdgeInfo(reordEdgeInfo[ids[k] & MS_ID_MASK]).z;
                if (o > origE) {
                    if (cnt < 4u) lo[cnt] = o;
                    else          hi[cnt - 4u] = o;
                    cnt++;
                }
            }
        }
    }
    msEmitSimdPairs8(lane, cnt, origE, lo, hi, maxEePairs, &pairCounts[1], eePair0, eePair1);
#else
    uint eB0 = MS_INVALID_ID, eB1 = MS_INVALID_ID, eB2 = MS_INVALID_ID, eB3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        uint ids[4] = { top.b0, top.b1, top.b2, top.b3 };
        #pragma unroll
        for (uint k = 0u; k < 4u; k++) {
            if (ids[k] != MS_INVALID_ID) {
                uint o = msEdgeInfo(reordEdgeInfo[ids[k] & MS_ID_MASK]).z;
                if (o > origE) {
                    if (cnt == 0u) eB0 = o; else if (cnt == 1u) eB1 = o; else if (cnt == 2u) eB2 = o; else eB3 = o;
                    cnt++;
                }
            }
        }
    }
    msEmitSimdPairs(lane, cnt, origE, eB0, origE, eB1, origE, eB2, origE, eB3,
                    maxEePairs, &pairCounts[1], eePair0, eePair1);
#endif
}

// ============================================================================
// Kernel 5: Discovery EE (runs on discovery & CFL-triggered steps)
// ============================================================================
kernel void ms_query_ee(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const MeshletEdge* reordEdgeInfo [[buffer(2)]],
    device const uint4* vtTop4Slot [[buffer(3)]],
    device const uint4* meshletFaceReordEdges4 [[buffer(4)]], // (e0, e1, e2, maxOrigE)
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* eePair0 [[buffer(7)]],
    device uint* eePair1 [[buffer(8)]],
    device const uint4* eeTop4In [[buffer(9)]],
    device uint4* eeTop4Out [[buffer(10)]],
    device uint4* eeRevIn [[buffer(11)]],
    device atomic_uint* eeRevOut [[buffer(12)]],
    device const uint4* reordEdgeAdj4 [[buffer(13)]],
#if MS_HIGH_RECALL
    device const uint4* reordEdgeAdjExtra4 [[buffer(14)]],
    device atomic_uint* doDiscFlag [[buffer(15)]],
    device const uint4* reordEdgeHop4 [[buffer(16)]],
    device const uint4* reordEdgeCrease4 [[buffer(17)]],
#if MS_REGULAR_HIGH
    device const uint* origToReordE [[buffer(18)]],
#if MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(19)]],
#endif
#elif MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(18)]],
#endif
#else
    device atomic_uint* doDiscFlag [[buffer(14)]],
    device const uint4* reordEdgeHop4 [[buffer(15)]],
#if MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(16)]],
#endif
#endif
    uint re [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
#if MS_REGULAR_HIGH
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) != 1u) return;
#else
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 0u) return;
#endif
#if MS_BODY_FILTER == 0
    device const uint* reordBodyIds = nullptr;
#endif
#if MS_HIGH_RECALL
    uint readRev = 1u;
#else
    if (re == 0u) atomic_store_explicit(&doDiscFlag[2u + (u.flagSlot ^ 1u)], 1u, memory_order_relaxed);
    uint readRev = atomic_load_explicit(&doDiscFlag[2u + u.flagSlot], memory_order_relaxed);
#endif

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint origE = 0u;

    if (re < u.edgeCount) {
        uint4 eInfo = msEdgeInfo(reordEdgeInfo[re]);
        uint u0 = eInfo.x, u1 = eInfo.y, vCnt = MS_HAS_VIRTUAL ? (eInfo.w & 0xFFu) : 0u;
        origE = eInfo.z;
        uint vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            uint maxSlot = u.meshletCount * 32u;
            uint4 vt0 = vtTop4Slot[u0 * MS_CAND_STRIDE4] & MS_ID_MASK, vt1 = vtTop4Slot[u1 * MS_CAND_STRIDE4] & MS_ID_MASK;
            uint4 own = eeTop4In[re * MS_CAND_STRIDE4];
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);
#if MS_REGULAR_HIGH
            if (hasRev) rev = msDecodeRev(rev, u.edgeCount, origToReordE);
#endif
            bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);

            if (vt0.x >= maxSlot && vt1.x >= maxSlot && own.x == MS_INVALID_ID && !hasRev && !hasVirt) {
                eeTop4Out[re * MS_CAND_STRIDE4] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
                eeTop4Out[re * 2u + 1u] = uint4(MS_INVALID_ID);
#endif
            } else {
                QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                float r2 = u.queryRadiusSq;
#if MS_HIGH_RECALL
                float revGateSq = r2;
#else
                float revGateSq = r2 * MS_EE_REVGATE_SCALE_SQ;
#endif
                uint revSlot = msReverseBase(re, origE, u.stepIdx);

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, reordBodyIds, top);
#if MS_TOP_K == 8
                uint4 ownHi = eeTop4In[re * 2u + 1u];
                if (any(ownHi != uint4(MS_INVALID_ID))) {
                    msReverifyOwnEdges(ownHi, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, reordBodyIds, top);
                }
#endif
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
#if MS_HIGH_RECALL
                msPullEdgeNeighborsT<6u, true>(re, u.stepIdx, qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, reordBodyIds, top);
#endif

                // VT faces from endpoints (u0, u1) + interior virtual samples
                uint totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
#if MS_REGULAR_HIGH
                msSeedRegularEe(u, qe, revSlot, vt0, vt1, vBase, totalQ, maxSlot,
                                vtTop4Slot, meshletFaceReordEdges4, reordEdgeInfo, pos4,
                                reordVertAdj8, eeRevOut, reordBodyIds, top);
#else
                uint prevF = MS_INVALID_ID;
#if MS_TOP_K == 8
                uint4 vt0Hi = (vt0.w < maxSlot) ? (vtTop4Slot[u0 * 2u + 1u] & MS_ID_MASK) : uint4(MS_INVALID_ID);
                for (uint qi = 0u; qi < totalQ; qi++) {
                    uint qv = (qi == 0u) ? u0 : ((qi == 1u) ? u1 : (vBase + (qi - 2u)));
                    if (qi >= 2u && qv >= u.totalQueryCount) break;
                    uint4 vts = (qi == 0u) ? vt0 : ((qi == 1u) ? vt1 : (vtTop4Slot[qv * 2u] & MS_ID_MASK));
                    uint halves = (vts.w < maxSlot) ? 2u : 1u;
                    for (uint hi = 0u; hi < halves; hi++) {
                        uint4 curVts = (hi == 0u) ? vts : ((qi == 0u) ? vt0Hi : (vtTop4Slot[qv * 2u + 1u] & MS_ID_MASK));
                        #pragma unroll
                        for (uint fj = 0u; fj < 4u; fj++) {
                            uint fSlot = msLane4(curVts, fj);
                            if (fSlot >= maxSlot) continue;
                            if (qi == 1u && (any(vt0 == fSlot) || any(vt0Hi == fSlot))) continue;
                            if (qi >= 2u && (fSlot == prevF || fSlot == vt0.x || fSlot == vt1.x)) continue;
                            prevF = fSlot;
                            bool doScat = (fj <= 1u);
                            uint4 fe4 = meshletFaceReordEdges4[fSlot];
                            if (fe4.w <= origE && !doScat) continue;
                            uint rs = revSlot + ((qi + fj + hi * 2u) & 3u);
                            msTestEeQuad(fe4, 3u, qe, u.edgeCount, u.vertexCount, revGateSq, rs, doScat, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
                        }
                    }
                }
#else
                for (uint qi = 0u; qi < totalQ; qi++) {
                    uint4 vts = (qi == 0u) ? vt0 : ((qi == 1u) ? vt1 : uint4(MS_INVALID_ID));
                    if (qi >= 2u) {
                        uint sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        vts = vtTop4Slot[sv * MS_CAND_STRIDE4] & MS_ID_MASK;
                    }
                    #pragma unroll
                    for (uint fj = 0u; fj < 4u; fj++) {
                        uint fSlot = msLane4(vts, fj);
                        if (fSlot >= maxSlot) continue;
                        if (qi == 1u && any(vt0 == fSlot)) continue;
                        if (qi >= 2u && (fSlot == prevF || fSlot == vt0.x || fSlot == vt1.x)) continue;
                        prevF = fSlot;
                        bool doScat = (fj <= 1u);
                        uint4 fe4 = meshletFaceReordEdges4[fSlot];
                        if (fe4.w <= origE && !doScat) continue;
                        uint rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe4, 3u, qe, u.edgeCount, u.vertexCount, revGateSq, rs, doScat, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
                    }
                }
#endif

#endif // MS_REGULAR_HIGH
#if MS_HIGH_RECALL
                uint4 crease4 = reordEdgeCrease4[re];
                if (crease4.x < u.edgeCount) {
                    msTestEeCreaseQuad(crease4, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, reordBodyIds, top);
                }
#endif

                // Topological 2-ring fallback when slots remain open
                if (top.worst == r2) {
                    uint4 hop4 = reordEdgeHop4[re];
                    if (hop4.x < u.edgeCount) {
                        msTestEeQuad(hop4, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
                    }
                }

                msTop4PromoteTop2(top);
                uint wingLim = (vCnt > 0u) ? 4u : 2u;
#if MS_HIGH_RECALL
                msExpandEdgeWings(wingLim, u.stepIdx, revGateSq, revSlot, true, true, true,
                                  qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                  reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
#else
                msExpandEdgeWings(wingLim, u.stepIdx, 0.0f, 0u, false, false, false,
                                  qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, nullptr,
                                  reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
#endif
                msTop4PromoteBest(top);
                eeTop4Out[re * MS_CAND_STRIDE4] = uint4(top.b0, top.b1, top.b2, top.b3);
#if MS_TOP_K == 8
                eeTop4Out[re * 2u + 1u] = uint4(top.b4, top.b5, top.b6, top.b7);
#endif
                doEmit = true;
            }
        } else {
            eeTop4Out[re * MS_CAND_STRIDE4] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
            eeTop4Out[re * 2u + 1u] = uint4(MS_INVALID_ID);
#endif
        }
    }

    msEmitEeTop4(doEmit, origE, lane, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Kernel 6: Amortized Reuse EE (clean CFL steps only)
// ============================================================================
kernel void ms_reuse_ee(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const MeshletEdge* reordEdgeInfo [[buffer(2)]],
    device const uint4* vtTop4Slot [[buffer(3)]],
    device const uint4* meshletFaceReordEdges4 [[buffer(4)]],
    device const MeshletDirectNeighbors* reordVertAdj8 [[buffer(5)]],
    device atomic_uint* pairCounts [[buffer(6)]],
    device uint* eePair0 [[buffer(7)]],
    device uint* eePair1 [[buffer(8)]],
    device const uint4* eeTop4In [[buffer(9)]],
    device uint4* eeTop4Out [[buffer(10)]],
    device uint4* eeRevIn [[buffer(11)]],
#if MS_HIGH_RECALL
    device atomic_uint* eeRevOut [[buffer(12)]],
    device const uint4* reordEdgeAdj4 [[buffer(13)]],
    device const uint4* reordEdgeAdjExtra4 [[buffer(14)]],
    device atomic_uint* doDiscFlag [[buffer(15)]],
#if MS_REGULAR_HIGH
    device const uint* origToReordE [[buffer(16)]],
#if MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(17)]],
#endif
#elif MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(16)]],
#endif
#else
    device const uint4* reordEdgeAdj4 [[buffer(12)]],
    device atomic_uint* doDiscFlag [[buffer(13)]],
#if MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(14)]],
#endif
#endif
    uint re [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
#if MS_REGULAR_HIGH
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) == 1u) return;
#else
    if (atomic_load_explicit(&doDiscFlag[u.flagSlot], memory_order_relaxed) != 0u) return;
#endif
#if MS_BODY_FILTER == 0
    device const uint* reordBodyIds = nullptr;
#endif
#if MS_HIGH_RECALL
    uint readRev = 1u;
#else
    uint readRev = atomic_load_explicit(&doDiscFlag[2u + u.flagSlot], memory_order_relaxed);
#endif

    bool active = (re < u.edgeCount);
    uint4 own = active ? eeTop4In[re * MS_CAND_STRIDE4] : uint4(MS_INVALID_ID);
    uint own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    uint simdN1 = simd_shuffle_xor(own0Id, 1);

    Top4 top = msInitTop4(u.queryRadiusSq);
    bool doEmit = false;
    uint origE = 0u;

    if (active) {
        uint4 eInfo = msEdgeInfo(reordEdgeInfo[re]);
        uint u0 = eInfo.x, u1 = eInfo.y, vCnt = MS_HAS_VIRTUAL ? (eInfo.w & 0xFFu) : 0u;
        origE = eInfo.z;
        uint vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev);
            uint maxSlot = u.meshletCount * 32u;
            uint4 vt0 = vtTop4Slot[u0 * MS_CAND_STRIDE4] & MS_ID_MASK;
            uint4 vt1 = vtTop4Slot[u1 * MS_CAND_STRIDE4] & MS_ID_MASK;
            uint vt0x = vt0.x, vt1x = vt1.x;
            bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);
#if MS_HIGH_RECALL
            bool evenStep = ((u.stepIdx & 1u) == 0u);
#endif

#if MS_REGULAR_HIGH
            if (hasRev) rev = msDecodeRev(rev, u.edgeCount, origToReordE);
            // Faces with only smaller original edge IDs still supply reverse hints.
            bool skip = own.x == MS_INVALID_ID && !hasRev && simdN1 >= u.edgeCount &&
                        vt0x >= maxSlot && vt1x >= maxSlot && !hasVirt;
#else
            uint4 fe0 = (vt0x < maxSlot) ? meshletFaceReordEdges4[vt0x] : uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            uint4 fe1 = (vt1x < maxSlot && vt1x != vt0x) ? meshletFaceReordEdges4[vt1x] : uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, 0u);
            bool fe0Ok = (fe0.w > origE), fe1Ok = (fe1.w > origE);
            bool skip = own.x == MS_INVALID_ID && !hasRev && simdN1 >= u.edgeCount && !fe0Ok && !fe1Ok && !hasVirt;
#if MS_TOP_K == 8
            uint4 vt0Hi = (vt0.w < maxSlot) ? (vtTop4Slot[u0 * 2u + 1u] & MS_ID_MASK) : uint4(MS_INVALID_ID);
            uint4 vt1Hi = (vt1.w < maxSlot) ? (vtTop4Slot[u1 * 2u + 1u] & MS_ID_MASK) : uint4(MS_INVALID_ID);
#endif
            if (skip && (vt0x < maxSlot || vt1x < maxSlot)) {
                skip = (vt0.y >= maxSlot || meshletFaceReordEdges4[vt0.y].w <= origE)
                    && (vt1.y >= maxSlot || meshletFaceReordEdges4[vt1.y].w <= origE)
                    && (vt0.z >= maxSlot || meshletFaceReordEdges4[vt0.z].w <= origE)
                    && (vt0.w >= maxSlot || meshletFaceReordEdges4[vt0.w].w <= origE)
                    && (vt1.z >= maxSlot || meshletFaceReordEdges4[vt1.z].w <= origE)
                    && (vt1.w >= maxSlot || meshletFaceReordEdges4[vt1.w].w <= origE);
#if MS_TOP_K == 8
                if (skip && vt0.w < maxSlot) {
                    skip = (vt0Hi.x >= maxSlot || meshletFaceReordEdges4[vt0Hi.x].w <= origE)
                        && (vt0Hi.y >= maxSlot || meshletFaceReordEdges4[vt0Hi.y].w <= origE)
                        && (vt0Hi.z >= maxSlot || meshletFaceReordEdges4[vt0Hi.z].w <= origE)
                        && (vt0Hi.w >= maxSlot || meshletFaceReordEdges4[vt0Hi.w].w <= origE);
                }
                if (skip && vt1.w < maxSlot) {
                    skip = (vt1Hi.x >= maxSlot || meshletFaceReordEdges4[vt1Hi.x].w <= origE)
                        && (vt1Hi.y >= maxSlot || meshletFaceReordEdges4[vt1Hi.y].w <= origE)
                        && (vt1Hi.z >= maxSlot || meshletFaceReordEdges4[vt1Hi.z].w <= origE)
                        && (vt1Hi.w >= maxSlot || meshletFaceReordEdges4[vt1Hi.w].w <= origE);
                }
#endif
            }
#endif
            if (skip) {
                eeTop4Out[re * MS_CAND_STRIDE4] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
                eeTop4Out[re * 2u + 1u] = uint4(MS_INVALID_ID);
#endif
            } else {
                QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4);
                float r2 = u.queryRadiusSq;
#if MS_HIGH_RECALL
                uint revSlot = msReverseBase(re, origE, u.stepIdx);
#endif

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, reordBodyIds, top);
#if MS_TOP_K == 8
                uint4 ownHi = eeTop4In[re * 2u + 1u];
                if (any(ownHi != uint4(MS_INVALID_ID))) {
                    msReverifyOwnEdges(ownHi, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, reordBodyIds, top);
                }
#endif
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);

                uint totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
#if MS_REGULAR_HIGH
                msSeedRegularEe(u, qe, revSlot, vt0, vt1, vBase, totalQ, maxSlot,
                                vtTop4Slot, meshletFaceReordEdges4, reordEdgeInfo, pos4,
                                reordVertAdj8, eeRevOut, reordBodyIds, top);
#else
                uint prevF = MS_INVALID_ID;
#if MS_TOP_K == 8
                for (uint qi = 0u; qi < totalQ; qi++) {
                    uint qv = (qi == 0u) ? u0 : ((qi == 1u) ? u1 : (vBase + (qi - 2u)));
                    if (qi >= 2u && qv >= u.totalQueryCount) break;
                    uint4 vts = (qi == 0u) ? vt0 : ((qi == 1u) ? vt1 : (vtTop4Slot[qv * 2u] & MS_ID_MASK));
                    uint halves = (vts.w < maxSlot) ? 2u : 1u;
                    for (uint hi = 0u; hi < halves; hi++) {
                        uint4 curVts = (hi == 0u) ? vts : ((qi == 0u) ? vt0Hi : ((qi == 1u) ? vt1Hi : (vtTop4Slot[qv * 2u + 1u] & MS_ID_MASK)));
                        #pragma unroll
                        for (uint fj = 0u; fj < 4u; fj++) {
                            uint fSlot = curVts[fj];
                            if (fSlot >= maxSlot) continue;
                            if (fSlot == prevF || (qi >= 1u && fSlot == vt0x) || (qi >= 2u && fSlot == vt1x)) continue;
#if !MS_HIGH_RECALL
                            if (qi == 1u && (any(vt0 == fSlot) || any(vt0Hi == fSlot))) continue;
#endif
                            prevF = fSlot;
#if MS_HIGH_RECALL
                            bool doScat = (fj == 0u) || (fj == 1u && evenStep);
                            uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : meshletFaceReordEdges4[fSlot]);
                            if (fe.w <= origE && !doScat) continue;
                            uint rs = revSlot + ((qi + fj + hi * 2u) & 3u);
                            msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, r2, rs, doScat,
                                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
#else
                            uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : meshletFaceReordEdges4[fSlot]);
                            if (fe.w <= origE) continue;
                            msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
#endif
                        }
                    }
                }
#else
                for (uint qi = 0u; qi < totalQ; qi++) {
                    uint4 vts;
                    if (qi == 0u)      vts = vt0;
                    else if (qi == 1u) vts = vt1;
                    else {
                        uint sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        vts = vtTop4Slot[sv * MS_CAND_STRIDE4] & MS_ID_MASK;
                    }
#if MS_HIGH_RECALL
                    uint fLim = (qi < 2u) ? 4u : 2u;
                    for (uint fj = 0u; fj < fLim; fj++) {
                        uint fSlot = msLane4(vts, fj);
#else
                    #pragma unroll
                    for (uint fj = 0u; fj < 4u; fj++) {
                        uint fSlot = vts[fj];
#endif
                        if (fSlot >= maxSlot) continue;
                        if (fSlot == prevF || (qi >= 1u && fSlot == vt0x) || (qi >= 2u && fSlot == vt1x)) continue;
                        prevF = fSlot;
#if MS_HIGH_RECALL
                        bool doScat = (fj == 0u) || (fj == 1u && evenStep);
                        uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : meshletFaceReordEdges4[fSlot]);
                        if (fe.w <= origE && !doScat) continue;
#else
                        uint4 fe = (fSlot == vt0x) ? fe0 : ((fSlot == vt1x) ? fe1 : meshletFaceReordEdges4[fSlot]);
                        if (fe.w <= origE) continue;
#endif
                        if (qi == 1u && fj == 0u && fe0Ok) {
                            if (fe.x == fe0.x || fe.x == fe0.y || fe.x == fe0.z) fe.x = MS_INVALID_ID;
                            if (fe.y == fe0.x || fe.y == fe0.y || fe.y == fe0.z) fe.y = MS_INVALID_ID;
                            if (fe.z == fe0.x || fe.z == fe0.y || fe.z == fe0.z) fe.z = MS_INVALID_ID;
                        }
#if MS_HIGH_RECALL
                        uint rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, r2, rs, doScat,
                                     reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
#else
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                     reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
#endif
                    }
                }
#endif

#endif // MS_REGULAR_HIGH
                // Topological neighbor propagation (ST-kNN Graph-JFA)
#if MS_HIGH_RECALL
                msPullEdgeNeighborsT<4u, true>(re, u.stepIdx, qe, u.edgeCount, u.vertexCount,
                                               reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, reordBodyIds, top);
#else
                msPullEdgeNeighborsT<4u, false>(re, u.stepIdx, qe, u.edgeCount, u.vertexCount,
                                                reordEdgeAdj4, nullptr, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, reordBodyIds, top);
#endif

#if MS_SPATIAL
                msPullVtLeaders(u, qe, u0, u1, origE, maxSlot, vt0x, vt1x,
                                vtTop4Slot, meshletFaceReordEdges4, reordEdgeInfo, pos4,
                                reordVertAdj8, reordBodyIds, top);
#endif
#if MS_SPATIAL && MS_TOP_K == 8
                msTop4PromoteTop4(top);
#else
                msTop4PromoteTop2(top);
#endif
                if (simdN1 < u.edgeCount && (vCnt > 0u || top.worst == r2 || top.d0 < 0.72f * r2)) {
                    msTestEeCandT<false>(qe, simdN1, u.edgeCount, u.vertexCount, 0.0f, 0u,
                                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
                }
#if MS_HIGH_RECALL
                if (top.b0 != MS_INVALID_ID) {
                    msExpandEdgeWings((MS_SPATIAL || vCnt > 0u) ? 4u : 2u, u.stepIdx, r2, revSlot,
                                      false, evenStep, false,
                                      qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                      reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, reordBodyIds, top);
                }
#else
                if (vCnt > 0u || top.d0 < 0.72f * r2) {
                    msExpandEdgeWings(vCnt > 0u ? 4u : 2u, u.stepIdx, 0.0f, 0u,
                                      false, false, false,
                                      qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, nullptr,
                                      reordEdgeInfo, pos4, reordVertAdj8, nullptr, reordBodyIds, top);
                }
#endif

#if MS_SPATIAL && MS_TOP_K == 8
                msTop4PromoteTop4(top);
#else
                msTop4PromoteBest(top);
#endif
                eeTop4Out[re * MS_CAND_STRIDE4] = uint4(top.b0, top.b1, top.b2, top.b3);
#if MS_TOP_K == 8
                eeTop4Out[re * 2u + 1u] = uint4(top.b4, top.b5, top.b6, top.b7);
#endif
                doEmit = true;
            }
        } else {
            eeTop4Out[re * MS_CAND_STRIDE4] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
            eeTop4Out[re * 2u + 1u] = uint4(MS_INVALID_ID);
#endif
        }
    }

    msEmitEeTop4(doEmit, origE, lane, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

#if MS_SPATIAL
// The four ID bounds are original edge IDs at the bottom and maxima one
// level up. Zero is safe padding because the owner must have a smaller ID.
struct MeshletEdgeQuad {
    MeshletTriBox4 bounds;
    uint4 maxID;
};
static_assert(sizeof(MeshletEdgeQuad) == 64, "MeshletEdgeQuad must be 64 bytes");

inline MeshletEdgeQuad msEdgeQuad(half3 lo, half3 hi, uint id, uint lane) {
    ushort base = ushort(lane & ~3u);
    MeshletTriBox4 bounds = {
        msShuffle4(lo.x, base), msShuffle4(lo.y, base), msShuffle4(lo.z, base),
        msShuffle4(hi.x, base), msShuffle4(hi.y, base), msShuffle4(hi.z, base)
    };
    uint4 ids(id, simd_shuffle(id, base + 1), simd_shuffle(id, base + 2), simd_shuffle(id, base + 3));
    return {bounds, ids};
}

// A block entry carries the maximum original ID of its 256 edges.
// Keep the stride in sync with the private buffer allocated by MeshletKnn.
struct MeshletEdgeBlock32 {
    half minX[32], minY[32], minZ[32];
    half maxX[32], maxY[32], maxZ[32];
    uint maxID[32];
};
static_assert(sizeof(MeshletEdgeBlock32) == 512, "MeshletEdgeBlock32 must be 512 bytes");

// One 256-thread group builds a complete block. Reduce the outward-rounded
// edge bounds directly so the leaf and block enclose even the FP16 padding.
kernel void ms_fit_edges(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const MeshletEdge* edges [[buffer(2)]],
    device MeshletEdgeQuad* boxes [[buffer(3)]],
    device MeshletEdgeQuad* leaves [[buffer(4)]],
    device MeshletEdgeBlock32* blocks [[buffer(5)]],
    uint re [[thread_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half3 leafLo[16], leafHi[16];
    threadgroup uint leafMax[16];
    float4 frame = msFrame(u, pos4);
    half3 lo(MS_HALF_MAX_H), hi(-MS_HALF_MAX_H);
    uint id = 0u;
    if (re < u.edgeCount) {
        uint4 edge = msEdgeInfo(edges[re]);
        float3 a = pos4[edge.x].xyz, b = pos4[edge.y].xyz;
        if (!msNonFinite3(a) && !msNonFinite3(b)) {
            lo = msRoundDownHalf3(msToFrameLo(min(a, b), frame));
            hi = msRoundUpHalf3(msToFrameHi(max(a, b), frame));
            id = edge.z;
        }
    }
    MeshletEdgeQuad box = msEdgeQuad(lo, hi, id, lane);
    if ((lane & 3u) == 0u) boxes[re >> 2u] = box;
    #pragma unroll
    for (uint d = 1u; d < 16u; d <<= 1u) {
        lo = min(lo, simd_shuffle_xor(lo, d));
        hi = max(hi, simd_shuffle_xor(hi, d));
        id = max(id, simd_shuffle_xor(id, d));
    }
    if ((lane & 15u) == 0u) {
        uint k = (re >> 4u) & 15u;
        leafLo[k] = lo;
        leafHi[k] = hi;
        leafMax[k] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint k = lane & 15u, block = re >> 8u;
        lo = leafLo[k];
        hi = leafHi[k];
        MeshletEdgeQuad leaf = msEdgeQuad(lo, hi, leafMax[k], lane);
        if (lane < 16u && (lane & 3u) == 0u) leaves[block * 4u + (lane >> 2u)] = leaf;
        lo = simd_min(lo);
        hi = simd_max(hi);
        uint maxID = simd_max(leafMax[k]);
        if (lane == 0u) {
            uint b = block >> 5u, i = block & 31u;
            blocks[b].maxID[i] = maxID;
            blocks[b].minX[i] = lo.x; blocks[b].minY[i] = lo.y; blocks[b].minZ[i] = lo.z;
            blocks[b].maxX[i] = hi.x; blocks[b].maxY[i] = hi.y; blocks[b].maxZ[i] = hi.z;
        }
    }
}

inline uint msEdgeMask16(device const MeshletEdgeQuad* nodes, half3 lo, half3 hi, float worst, uint owner) {
    // Same conservative distance slack as the triangle hierarchy.
    half limit = half(worst * 1.005f + 1.0e-6f);
    uint mask = 0u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        MeshletEdgeQuad q = nodes[i];
        half4 d = msTriBoxDistSq4(q.bounds, lo, hi);
        uint4 bits = select(uint4(0u), uint4(1u, 2u, 4u, 8u), (d <= limit) & (q.maxID > owner));
        mask |= (bits.x | bits.y | bits.z | bits.w) << (4u * i);
    }
    return mask;
}

kernel void ms_direct_edges(
    constant MeshletParams& u [[buffer(0)]],
    device const float4* pos4 [[buffer(1)]],
    device const MeshletEdge* edges [[buffer(2)]],
    device const MeshletEdgeBlock32* blocks [[buffer(3)]],
    device const uint4* prior [[buffer(4)]],
    device const MeshletDirectNeighbors* adj [[buffer(5)]],
    device uint4* winners [[buffer(6)]],
    device const MeshletEdgeQuad* leaves [[buffer(7)]],
    device const MeshletEdgeQuad* boxes [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* eePair0 [[buffer(10)]],
    device uint* eePair1 [[buffer(11)]],
    device uint4* revIn [[buffer(12)]],
#if MS_BODY_FILTER != 0
    device const uint* reordBodyIds [[buffer(13)]],
#endif
    uint re [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (u.edgeCount == 0u || u.vertexCount == 0u) return;
#if MS_BODY_FILTER == 0
    device const uint* reordBodyIds = nullptr;
#endif
    // Keep the partial last SIMD group in all ballots.
    uint4 info = msEdgeInfo(edges[min(re, u.edgeCount - 1u)]);
    QueryEdge qe = msLoadQueryEdge(re, info.z, info.x, info.y, pos4);
    bool active = re < u.edgeCount && !msNonFinite3(qe.p0) && !msNonFinite3(pos4[qe.u1].xyz);
    if (re < u.edgeCount) {
        revIn[re] = uint4(MS_INVALID_ID);
#if MS_TOP_K == 8
        if (!active) {
            winners[re * 2u] = uint4(MS_INVALID_ID);
            winners[re * 2u + 1u] = uint4(MS_INVALID_ID);
        }
#else
        if (!active) winners[re] = uint4(MS_INVALID_ID);
#endif
    }
    if (!simd_any(active)) return;

    // Recompute distances at this pose before pruning. Ownership, topology
    // and body membership of a cached pair are fixed for the detector.
    Top4 top = msInitTop4(u.queryRadiusSq);
#if MS_TOP_K == 8
    uint4 oldLo = active ? prior[re * 2u] : uint4(MS_INVALID_ID);
    uint4 oldHi = (active && (oldLo.w & MS_ID_MASK) < u.edgeCount) ? prior[re * 2u + 1u] : uint4(MS_INVALID_ID);
    msReverifyOwnEdges(oldLo, qe, u.edgeCount, u.vertexCount, edges, pos4, reordBodyIds, top);
    msReverifyOwnEdges(oldHi, qe, u.edgeCount, u.vertexCount, edges, pos4, reordBodyIds, top);
    uint4 checkedLo = oldLo & MS_ID_MASK;
    uint4 checkedBitsLo = uint4(1u) << (checkedLo & 15u);
    uint4 checkedLeavesLo = checkedLo >> 4u;
    uint4 checkedHi = oldHi & MS_ID_MASK;
    uint4 checkedBitsHi = uint4(1u) << (checkedHi & 15u);
    uint4 checkedLeavesHi = checkedHi >> 4u;
#else
    uint4 old = active ? prior[re] : uint4(MS_INVALID_ID);
    msReverifyOwnEdges(old, qe, u.edgeCount, u.vertexCount, edges, pos4, reordBodyIds, top);
    uint4 checked = old & MS_ID_MASK;
    uint4 checkedBits = uint4(1u) << (checked & 15u);
    uint4 checkedLeaves = checked >> 4u;
#endif

    float4 frame = msFrame(u, pos4);
    half3 lo = msRoundDownHalf3(msToFrameLo(active ? qe.loP : frame.xyz, frame));
    half3 hi = msRoundUpHalf3(msToFrameHi(active ? qe.hiP : frame.xyz, frame));
    half3 qlo = simd_min(active ? lo : half3(MS_HALF_MAX_H));
    half3 qhi = simd_max(active ? hi : half3(-MS_HALF_MAX_H));
    // A whole SIMD group can reject a block when it is too far from the
    // union of the queries, or all of its original IDs are too small.
    uint minOwner = simd_min(info.z);
    half groupLimit = half(simd_max(top.worst) * 1.005f + 1.0e-6f);
    uint count = (u.edgeCount + 255u) >> 8u;
    // Preserve ascending candidate order for equal distances.
    for (uint b = 0u; b < (count + 31u) / 32u; ++b) {
        half3 sl(0.0h), sh(0.0h);
        uint maxID = 0u;
        bool live = false;
        if (b * 32u + lane < count) {
            sl = half3(blocks[b].minX[lane], blocks[b].minY[lane], blocks[b].minZ[lane]);
            sh = half3(blocks[b].maxX[lane], blocks[b].maxY[lane], blocks[b].maxZ[lane]);
            maxID = blocks[b].maxID[lane];
            half3 gap = max(max(sl - qhi, qlo - sh), half3(0.0h));
            live = maxID > minOwner && dot(gap, gap) <= groupLimit;
        }

        // Broadcast each surviving block once. Give each query its own
        // mask before fetching any leaves. All lanes participate, including
        // the padding lanes that may hold bounds for a real block.
        uint shared = uint(simd_vote::vote_t(simd_ballot(live)));
        uint pending = 0u;
        half limit = half(top.worst * 1.005f + 1.0e-6f);
        while (shared != 0u) {
            uint src = ctz(shared);
            shared &= shared - 1u;
            half3 gap = max(max(simd_shuffle(sl, src) - hi, lo - simd_shuffle(sh, src)), half3(0.0h));
            uint highest = simd_shuffle(maxID, src);
            if (highest > info.z && dot(gap, gap) <= limit) pending |= 1u << src;
        }
        if (!active) continue;

        uint block = 0u, mask = 0u;
        while ((pending | mask) != 0u) {
            // Drain up to eight leaves in one distance loop. A batch may
            // span blocks. Waiting to tighten top.worst only adds work.
            uint leafIDs[8], hits[8];
            uint pendingLeaves = 0u;
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < 8u && (pending | mask) != 0u; ++k) {
                if (mask == 0u) {
                    block = b * 32u + ctz(pending);
                    pending &= pending - 1u;
                    mask = msEdgeMask16(leaves + block * 4u, lo, hi, top.worst, info.z);
                }
                if (mask != 0u) {
                    uint leaf = block * 16u + ctz(mask);
                    mask &= mask - 1u;
                    uint word = msEdgeMask16(boxes + leaf * 4u, lo, hi, top.worst, info.z);
#if MS_TOP_K == 8
                    uint4 skip = select(uint4(0u), checkedBitsLo, checkedLeavesLo == leaf)
                               | select(uint4(0u), checkedBitsHi, checkedLeavesHi == leaf);
#else
                    uint4 skip = select(uint4(0u), checkedBits, checkedLeaves == leaf);
#endif
                    word &= ~(skip.x | skip.y | skip.z | skip.w);
                    leafIDs[k] = leaf;
                    hits[k] = word;
                    if (word != 0u) pendingLeaves |= 1u << k;
                }
            }
            while (pendingLeaves != 0u) {
                uint k = ctz(pendingLeaves), word = hits[k];
                uint other = leafIDs[k] * 16u + ctz(word);
                hits[k] = word & (word - 1u);
                if (hits[k] == 0u) pendingLeaves &= pendingLeaves - 1u;
                uint4 edge = msEdgeInfo(edges[other]);
                if (!msAcceptBody(info.x, edge.x, reordBodyIds)) continue;
#if MS_BODY_FILTER != 2
                if (any(edge.xyxy == info.xxyy)) continue;
#endif
                float d2 = msRankDistSq(qe, pos4, pos4[edge.x].xyz, pos4[edge.y].xyz);
                if (!(d2 < top.worst)) continue;
                bool local = false;
#if MS_BODY_FILTER != 2
                MeshletDirectNeighbors a = adj[info.x], c = adj[info.y];
                MeshletRing x(edge.x), y(edge.y);
                local = any((a.first == x) | (a.first == y) | (a.second == x) | (a.second == y) |
                            (c.first == x) | (c.first == y) | (c.second == x) | (c.second == y));
#if MS_RING_MORE
                local = local || msRingMoreHas(edge.x, a, adj) || msRingMoreHas(edge.y, a, adj)
                              || msRingMoreHas(edge.x, c, adj) || msRingMoreHas(edge.y, c, adj);
#endif
                if (local && d2 >= MS_CREASE_R2) continue;
#endif
                msTop4Insert(top, other | (local ? MS_LOCAL_BIT : 0u), d2);
            }
        }
    }
#if MS_TOP_K == 8
    msTop4PromoteTop4(top);
    if (active) {
        winners[re * 2u] = uint4(top.b0, top.b1, top.b2, top.b3);
        winners[re * 2u + 1u] = uint4(top.b4, top.b5, top.b6, top.b7);
    }
#else
    msTop4PromoteBest(top);
    if (active) winners[re] = uint4(top.b0, top.b1, top.b2, top.b3);
#endif
    msEmitEeTop4(active, info.z, lane, u.maxEePairs, top, edges, pairCounts, eePair0, eePair1);
}
#endif
