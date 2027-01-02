#include "meshlet_knn.cuh"
#include "meshlet_hint_priority.h"
#include "fcd_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#define BODY_MESHLET
#include "body_filter.cuh"

namespace fcd {

namespace {

// Below sm_80 (e.g. Turing sm_75: 4 MB L2, smaller L1I, no hardware HMNMX2),
// unrolling EE loops bloats SASS 3-4x and thrashes I-cache, and a 6 blocks/SM
// target keeps occupancy up. Overflow-list walks need more registers, so allow
// four blocks there. Keep unrolling and hardware HMNMX2 on sm_80+.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define MS_HAS_HMNMX2 0
#define MS_EE_UNROLL _Pragma("unroll 1")
#if FCD_ST_KNN_SLOTS == 4
#define MS_EE_LB(MORE) __launch_bounds__(128, (MORE) ? 4 : 6)
#else
#define MS_EE_LB(MORE)
#endif
#else
#define MS_HAS_HMNMX2 1
#define MS_EE_UNROLL _Pragma("unroll")
#define MS_EE_LB(MORE)
#endif

static constexpr uint32_t MS_VT_SG_PER_TG          = 4u;
static constexpr uint32_t MS_REUSE_VT_TG_SIZE      = 128u;
static constexpr uint32_t MS_EE_TG_SIZE            = 128u;
static constexpr uint32_t MS_CAND_CAP              = 64u;

static constexpr uint32_t MS_INVALID_ID            = 0xFFFFFFFFu;
static constexpr uint32_t MS_LOCAL_BIT             = 0x80000000u;
static constexpr uint32_t MS_ID_MASK               = 0x7FFFFFFFu;
static constexpr float    MS_CREASE_R2             = 0.0024f * 0.0024f;
static constexpr float    MS_CFL_CUM_SCALE_SQ      = 0.45f * 0.45f;
static constexpr float    MS_CFL_STEP_SCALE_SQ     = 0.45f * 0.45f;
static constexpr float    MS_EE_REVGATE_SCALE_SQ   = 0.58f * 0.58f;
static constexpr float    MS_FLT_MAX               = 3.402823466e+38f;
static constexpr float    MS_HALF_MAX              = 65504.0f;          // largest finite half
static constexpr float    MS_FRAME_SWITCH_SQ       = 128.0f * 128.0f;   // box frame leaves world space once |anchor| >= 128r (in r^2)

struct MeshletParams {
#ifdef FCD_SPLIT
    BodyFilter filter;
    uint32_t stride;
#else
    static constexpr uint32_t stride = 6u;
#endif
    uint32_t vertexCount;
    uint32_t totalQueryCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t meshletCount;
    uint32_t queryClusterCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    float    queryRadiusSq;
    uint32_t flagSlot;
    uint32_t anchorRv;       // vertex whose current position anchors the FP16 box frame (#79)
    uint32_t spatial;        // opt-in direct EE discovery and relative-motion refresh
    float    queryRadius;
};

// Per-step mode in doDiscFlag[flagSlot]. MS_MODE_VT occurs in regular high recall only.
static constexpr uint32_t MS_MODE_REUSE = 0u;  // VT and EE reuse their caches
static constexpr uint32_t MS_MODE_FULL  = 1u;  // VT and EE discovery
static constexpr uint32_t MS_MODE_VT    = 2u;  // VT discovery, EE reuse

// Words of doDiscFlag: [0..1] mode per parity, [2..3] reverse hints valid per parity, [4] steps since
// full discovery, [5] step index. Regular high recall appends its relative-motion state.
static constexpr uint32_t MS_STATE_WORDS      = 8u;
static constexpr uint32_t MS_STATE_WORDS_HIGH = 16u;
static constexpr uint32_t MS_RADIUS_SQ_WORD   = 6u;  // bits of the previous step's queryRadiusSq
static constexpr uint32_t MS_BUDGET_WORD      = 7u;  // bits of the relative motion since the last VT discovery
static constexpr uint32_t MS_MOTION_WORD      = 8u;  // bits of max |u|^2, then the keys of max -u.xyz and max u.xyz
static constexpr uint32_t MS_MOTION_KEYS      = 7u;
static constexpr uint32_t MS_RADIUS_WORD      = 15u; // distinct radii can round to the same square
static constexpr float    MS_VT_BUDGET_SCALE  = 0.45f;

struct alignas(16) MeshletTriBox4 {
    __half2 minX[2], minY[2], minZ[2];
    __half2 maxX[2], maxY[2], maxZ[2];
};
static_assert(sizeof(MeshletTriBox4) == 48, "MeshletTriBox4 must be 48 bytes");

struct alignas(16) MeshletBox32 {
    __half minX[32], minY[32], minZ[32];
    __half maxX[32], maxY[32], maxZ[32];
};
static_assert(sizeof(MeshletBox32) == 384, "MeshletBox32 must be 384 bytes");

// The row type specializes every locality test. Only the 32-bit overflow variant
// follows the list marker in slot 7. Registers always hold widened vertex IDs.
template<typename Index4, bool MORE = false>
struct MeshletRingRow {
    static_assert(!MORE || sizeof(Index4) == sizeof(uint4), "overflow markers require 32-bit indices");
    static constexpr bool more = MORE;
    using Vector = Index4;
    Index4 first, second;
};
using MeshletDirectNeighbors = MeshletRingRow<uint4>;
static_assert(sizeof(MeshletDirectNeighbors) == 32, "MeshletDirectNeighbors must be 32 bytes");

struct MeshletVertLocalMask {
    uint32_t m0 = MS_INVALID_ID, m1 = MS_INVALID_ID;
    uint32_t inc0 = 0u, ring0 = 0u;
    uint32_t inc1 = 0u, ring1 = 0u;
};
static_assert(sizeof(MeshletVertLocalMask) == 24, "MeshletVertLocalMask must be 24 bytes");

static constexpr uint32_t MS_CAND_STRIDE4 = (FCD_ST_KNN_SLOTS == 8) ? 2u : 1u;

#if FCD_ST_KNN_SLOTS == 8
// Meshlet traversal owns one query per lane. Give each lane its own shared-memory
// column so the slot index can vary across lanes without introducing bank conflicts.
static constexpr uint32_t MS_TOP_COLUMNS = 128u;
static_assert(MS_VT_SG_PER_TG * 32u <= MS_TOP_COLUMNS && MS_EE_TG_SIZE <= MS_TOP_COLUMNS &&
              MS_REUSE_VT_TG_SIZE <= MS_TOP_COLUMNS, "every K=8 meshlet block needs one storage column per thread");
struct MeshletTopStorage {
    uint32_t ids[8][MS_TOP_COLUMNS];
    float distances[8][MS_TOP_COLUMNS];
};

struct Top4 {
    MeshletTopStorage* slots;
    float worst;
    uint32_t worstIdx;
    BodyFilter filter{};

    __device__ __forceinline__ uint32_t& id(uint32_t k) { return slots->ids[k][threadIdx.x]; }
    __device__ __forceinline__ uint32_t id(uint32_t k) const { return slots->ids[k][threadIdx.x]; }
    __device__ __forceinline__ float& distance(uint32_t k) { return slots->distances[k][threadIdx.x]; }

    __device__ __forceinline__ uint32_t rawId(uint32_t k) const {
        const uint32_t packed = id(k);
        return (packed != MS_INVALID_ID) ? (packed & MS_ID_MASK) : MS_INVALID_ID;
    }

    __device__ __forceinline__ uint4 packed4(uint32_t k) const {
        return make_uint4(id(k), id(k + 1u), id(k + 2u), id(k + 3u));
    }

    __device__ __forceinline__ uint4 raw4() const {
        return make_uint4(rawId(0u), rawId(1u), rawId(2u), rawId(3u));
    }
};

__device__ __forceinline__ Top4 msInitTop4(float r2) {
    __shared__ MeshletTopStorage storage;
    Top4 top{&storage, r2, 0u};
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        top.id(k) = MS_INVALID_ID;
        top.distance(k) = r2;
    }
    return top;
}

__device__ __forceinline__ void msUpdateWorst(Top4& t) {
    // The pairwise comparisons preserve the slot chosen on ties and unordered distances.
    const bool r0 = t.distance(1u) > t.distance(0u);
    const bool r1 = t.distance(3u) > t.distance(2u);
    const bool r2 = t.distance(5u) > t.distance(4u);
    const bool r3 = t.distance(7u) > t.distance(6u);
    const float m0 = r0 ? t.distance(1u) : t.distance(0u), m1 = r1 ? t.distance(3u) : t.distance(2u);
    const float m2 = r2 ? t.distance(5u) : t.distance(4u), m3 = r3 ? t.distance(7u) : t.distance(6u);
    const uint32_t i0 = r0 ? 1u : 0u, i1 = r1 ? 3u : 2u, i2 = r2 ? 5u : 4u, i3 = r3 ? 7u : 6u;
    const bool r01 = m1 > m0, r23 = m3 > m2;
    const float m01 = r01 ? m1 : m0, m23 = r23 ? m3 : m2;
    const uint32_t i01 = r01 ? i1 : i0, i23 = r23 ? i3 : i2;
    const bool rAll = m23 > m01;
    t.worst = rAll ? m23 : m01;
    t.worstIdx = rAll ? i23 : i01;
}

__device__ __forceinline__ uint32_t msLane4(uint4 v, uint32_t k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

__device__ __forceinline__ bool msTop4Contains(const Top4& t, uint32_t rawId) {
    bool found = false;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) found |= rawId == (t.id(k) & MS_ID_MASK);
    return found;
}

__device__ __forceinline__ void msTop4Insert(Top4& t, uint32_t packedId, float d2) {
    t.id(t.worstIdx) = packedId;
    t.distance(t.worstIdx) = d2;
    msUpdateWorst(t);
}

template <uint32_t N>
__device__ __forceinline__ void msPromoteSlots(Top4& t) {
    #pragma unroll 1
    for (uint32_t i = 0u; i < N; ++i) {
        uint32_t id = t.id(i);
        float d2 = t.distance(i);
        #pragma unroll 1
        for (uint32_t j = i + 1u; j < 8u; ++j) {
            const float otherD2 = t.distance(j);
            const uint32_t otherId = t.id(j);
            if (otherId != MS_INVALID_ID && otherD2 < d2) {
                t.id(j) = id;
                t.distance(j) = d2;
                id = otherId;
                d2 = otherD2;
            }
        }
        t.id(i) = id;
        t.distance(i) = d2;
    }
    msUpdateWorst(t);
}

__device__ __forceinline__ void msTop4PromoteBest(Top4& t) { msPromoteSlots<1>(t); }
__device__ __forceinline__ void msTop4PromoteTop2(Top4& t) { msPromoteSlots<2>(t); }
__device__ __forceinline__ void msTop4PromoteTop4(Top4& t) { msPromoteSlots<4>(t); }

__device__ __forceinline__ void msPromoteDiverseSlot0(Top4& t, float r2) {
    msTop4PromoteTop4(t);
    const uint32_t first = t.id(0u);
    if (first == MS_INVALID_ID || (first & MS_LOCAL_BIT) == 0u) return;

    uint32_t best = 0u;
    float bestD2 = r2;
    for (uint32_t k = 1u; k < 8u; ++k) {
        const uint32_t id = t.id(k);
        const float d2 = t.distance(k);
        if (id != MS_INVALID_ID && (id & MS_LOCAL_BIT) == 0u && d2 < bestD2) {
            best = k;
            bestD2 = d2;
        }
    }
    if (best != 0u) {
        t.id(0u) = t.id(best);
        t.id(best) = first;
        const float firstD2 = t.distance(0u);
        t.distance(0u) = bestD2;
        t.distance(best) = firstD2;
    }
}

__device__ __forceinline__ void msEmitWarpPairs8(
    uint32_t cnt, uint32_t a, uint4 lo, uint4 hi,
    uint32_t maxPairs, uint32_t* __restrict__ counter, uint32_t* __restrict__ outA, uint32_t* __restrict__ outB
) {
    if (!__any_sync(0xFFFFFFFFu, cnt != 0u)) return;
    uint32_t dst = 0u;
    warpReserveSlots(cnt, counter, dst);
    const uint32_t maxW = (dst < maxPairs) ? min(cnt, maxPairs - dst) : 0u;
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
    uint32_t b0, b1, b2, b3;
    float d0, d1, d2, d3;
    float worst;
    BodyFilter filter{};
};

__device__ __forceinline__ Top4 msInitTop4(float r2) {
    return { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, r2, r2, r2, r2, r2 };
}

__device__ __forceinline__ uint32_t msLane4(uint4 v, uint32_t k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

__device__ __forceinline__ bool msTop4Contains(const Top4& t, uint32_t rawId) {
    return rawId == (t.b0 & MS_ID_MASK) || rawId == (t.b1 & MS_ID_MASK) ||
           rawId == (t.b2 & MS_ID_MASK) || rawId == (t.b3 & MS_ID_MASK);
}

__device__ __forceinline__ void msTop4Insert(Top4& t, uint32_t packedId, float d2) {
    if (t.d0 >= t.d1 && t.d0 >= t.d2 && t.d0 >= t.d3)      { t.b0 = packedId; t.d0 = d2; }
    else if (t.d1 >= t.d2 && t.d1 >= t.d3)                 { t.b1 = packedId; t.d1 = d2; }
    else if (t.d2 >= t.d3)                                 { t.b2 = packedId; t.d2 = d2; }
    else                                                   { t.b3 = packedId; t.d3 = d2; }
    t.worst = fmaxf(fmaxf(t.d0, t.d1), fmaxf(t.d2, t.d3));
}

__device__ __forceinline__ void msTop4PromoteBest(Top4& t) {
    if (t.b1 != MS_INVALID_ID && t.d1 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b1; t.d0 = t.d1; t.b1 = tb; t.d1 = td; }
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b2; t.d0 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d0) { uint32_t tb = t.b0; float td = t.d0; t.b0 = t.b3; t.d0 = t.d3; t.b3 = tb; t.d3 = td; }
}

__device__ __forceinline__ void msTop4PromoteTop2(Top4& t) {
    msTop4PromoteBest(t);
    if (t.b2 != MS_INVALID_ID && t.d2 < t.d1) { uint32_t tb = t.b1; float td = t.d1; t.b1 = t.b2; t.d1 = t.d2; t.b2 = tb; t.d2 = td; }
    if (t.b3 != MS_INVALID_ID && t.d3 < t.d1) { uint32_t tb = t.b1; float td = t.d1; t.b1 = t.b3; t.d1 = t.d3; t.b3 = tb; t.d3 = td; }
}

__device__ __forceinline__ void msPromoteDiverseSlot0(Top4& t, float r2) {
    msTop4PromoteBest(t);
    if (t.b0 != MS_INVALID_ID && (t.b0 & MS_LOCAL_BIT) != 0u) {
        uint32_t bestNl = 0u;
        float bestD = r2;
        if (t.b1 != MS_INVALID_ID && (t.b1 & MS_LOCAL_BIT) == 0u && t.d1 < bestD) { bestNl = 1u; bestD = t.d1; }
        if (t.b2 != MS_INVALID_ID && (t.b2 & MS_LOCAL_BIT) == 0u && t.d2 < bestD) { bestNl = 2u; bestD = t.d2; }
        if (t.b3 != MS_INVALID_ID && (t.b3 & MS_LOCAL_BIT) == 0u && t.d3 < bestD) { bestNl = 3u; bestD = t.d3; }
        if (bestNl == 1u)      { uint32_t tb = t.b0; t.b0 = t.b1; t.b1 = tb; float td = t.d0; t.d0 = t.d1; t.d1 = td; }
        else if (bestNl == 2u) { uint32_t tb = t.b0; t.b0 = t.b2; t.b2 = tb; float td = t.d0; t.d0 = t.d2; t.d2 = td; }
        else if (bestNl == 3u) { uint32_t tb = t.b0; t.b0 = t.b3; t.b3 = tb; float td = t.d0; t.d0 = t.d3; t.d3 = td; }
    }
}
#endif

__device__ __forceinline__ void msEmitWarpPairs(
    uint32_t cnt, uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1,
    uint32_t a2, uint32_t b2, uint32_t a3, uint32_t b3,
    uint32_t maxPairs, uint32_t* __restrict__ counter, uint32_t* __restrict__ outA, uint32_t* __restrict__ outB
) {
    if (!__any_sync(0xFFFFFFFFu, cnt != 0u)) return;
    uint32_t dst = 0u;
    warpReserveSlots(cnt, counter, dst);
    if (cnt > 0u && dst < maxPairs)      { outA[dst]      = a0; outB[dst]      = b0; }
    if (cnt > 1u && dst + 1u < maxPairs) { outA[dst + 1u] = a1; outB[dst + 1u] = b1; }
    if (cnt > 2u && dst + 2u < maxPairs) { outA[dst + 2u] = a2; outB[dst + 2u] = b2; }
    if (cnt > 3u && dst + 3u < maxPairs) { outA[dst + 3u] = a3; outB[dst + 3u] = b3; }
}

__device__ __forceinline__ float msWarpMinFloat(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float msWarpMaxFloat(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float msWarpMaxNonNeg(float v) {
#if __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(0xFFFFFFFFu, __float_as_uint(v)));
#else
    return msWarpMaxFloat(v);
#endif
}

__device__ __forceinline__ uint32_t msWarpMaxU32(uint32_t v) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xFFFFFFFFu, v);
#else
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = max(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
#endif
}

// Order-preserving map from floats to unsigned integers, because CUDA has no float atomicMax.
// No finite float maps to 0, which marks an empty maximum.
__device__ __forceinline__ uint32_t msFloatKey(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float msKeyFloat(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}

__device__ __forceinline__ __half2 msHalf2FromU32(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

// Hardware HMNMX2 was added in sm_80; below sm_80 ptxas emulates __hmax2 with
// FP16<->FP32 round-trips. Because [minV, maxV] and [l, h] are valid intervals,
// at most one of (minV - h) or (l - maxV) is positive, so clamping each to >0
// via __hgt2_mask and adding stays purely in native FP16.
__device__ __forceinline__ __half2 msGapHalf2(__half2 minV, __half2 maxV, __half2 l, __half2 h, __half2 z2) {
#if MS_HAS_HMNMX2
    return __hmax2(__hmax2(__hsub2(minV, h), __hsub2(l, maxV)), z2);
#else
    const __half2 a = __hsub2(minV, h), b = __hsub2(l, maxV);
    const uint32_t ua = (*reinterpret_cast<const uint32_t*>(&a)) & __hgt2_mask(a, z2);
    const uint32_t ub = (*reinterpret_cast<const uint32_t*>(&b)) & __hgt2_mask(b, z2);
    return __hadd2(msHalf2FromU32(ua), msHalf2FromU32(ub));
#endif
}

__device__ __forceinline__ void msTriBoxDistSq4(
    const MeshletTriBox4* __restrict__ tbPtr,
    __half2 lx, __half2 hx, __half2 ly, __half2 hy, __half2 lz, __half2 hz,
    __half2& out01, __half2& out23
) {
    const uint4* raw = reinterpret_cast<const uint4*>(tbPtr);
    const uint4 w0 = __ldg(raw), w1 = __ldg(raw + 1), w2 = __ldg(raw + 2);
    const __half2 z2 = __float2half2_rn(0.0f);
    auto pairDist = [&](uint32_t minX, uint32_t minY, uint32_t minZ, uint32_t maxX, uint32_t maxY, uint32_t maxZ) {
        const __half2 gx = msGapHalf2(msHalf2FromU32(minX), msHalf2FromU32(maxX), lx, hx, z2);
        const __half2 gy = msGapHalf2(msHalf2FromU32(minY), msHalf2FromU32(maxY), ly, hy, z2);
        const __half2 gz = msGapHalf2(msHalf2FromU32(minZ), msHalf2FromU32(maxZ), lz, hz, z2);
        return __hfma2(gx, gx, __hfma2(gy, gy, __hmul2(gz, gz)));
    };
    out01 = pairDist(w0.x, w0.z, w1.x, w1.z, w2.x, w2.z);
    out23 = pairDist(w0.y, w0.w, w1.y, w1.w, w2.y, w2.w);
}

__device__ __forceinline__ uint32_t msMask4(__half2 d01, __half2 d23, __half2 thresh2) {
    const __half2 c01 = __hle2(d01, thresh2), c23 = __hle2(d23, thresh2);
    const uint32_t m01 = *reinterpret_cast<const uint32_t*>(&c01);
    const uint32_t m23 = *reinterpret_cast<const uint32_t*>(&c23);
    return ((m01 & 0x00000400u) >> 10u) | ((m01 & 0x04000000u) >> 25u)
         | ((m23 & 0x00000400u) >> 8u)  | ((m23 & 0x04000000u) >> 23u);
}

__device__ __forceinline__ float3 msWarpMinFloat3(float3 v) {
    return make_float3(msWarpMinFloat(v.x), msWarpMinFloat(v.y), msWarpMinFloat(v.z));
}

__device__ __forceinline__ float3 msWarpMaxFloat3(float3 v) {
    return make_float3(msWarpMaxFloat(v.x), msWarpMaxFloat(v.y), msWarpMaxFloat(v.z));
}

__device__ __forceinline__ __half msShflHalf(__half v, int srcLane) {
    const unsigned short u = __shfl_sync(0xFFFFFFFFu, __half_as_ushort(v), srcLane);
    return __ushort_as_half(u);
}

// FP32 origin of this step's FP16 boxes (#79). Far from the world origin, world-space FP16 spacing
// outgrows the query radius (62.5 mm at 64 m) and overflows past 65,504 m, so boxes and queries are
// stored relative to the current position of a central vertex once it lies 128r or more from the
// world origin (where world-space FP16 spacing reaches r/16 to r/8). Closer in, the frame stays at
// the world origin, exactly as before. ms_build_boxes and ms_query_vt read the same pos4 entry of the
// same step, so the boxes and the queries always share the frame, and steps that skip the rebuild read
// no boxes.
__device__ __forceinline__ float3 msFrameOrigin(const MeshletParams& u, const float4* __restrict__ pos4) {
    const float4 a4 = __ldg(pos4 + min(u.anchorRv, max(u.vertexCount, 1u) - 1u));
    const float3 a = make_float3(a4.x, a4.y, a4.z);
    const float t = MS_FRAME_SWITCH_SQ * u.queryRadiusSq;
    const bool far = !f3_non_finite(a) && (a.x * a.x >= t || a.y * a.y >= t || a.z * a.z >= t);
    return far ? a : make_float3(0.0f, 0.0f, 0.0f);
}

// Offset from the frame origin rounded down / up to FP16, saturated to the finite FP16 range. The FP32
// difference is rounded the same way, and saturation never lengthens a distance, so culls stay conservative.
__device__ __forceinline__ __half msHalfDown(float v, float o) {
    return __float2half_rd(fminf(fmaxf(__fsub_rd(v, o), -MS_HALF_MAX), MS_HALF_MAX));
}

__device__ __forceinline__ __half msHalfUp(float v, float o) {
    return __float2half_ru(fminf(fmaxf(__fsub_ru(v, o), -MS_HALF_MAX), MS_HALF_MAX));
}

// Empty boxes (no finite vertex) are inverted at the FP16 limits, so every gap to them overflows.
__device__ __forceinline__ void msStoreBox32(MeshletBox32* __restrict__ boxes, uint32_t idx, float3 lo, float3 hi, float3 o) {
    const uint32_t blk = idx >> 5u, sl = idx & 31u;
    const bool empty = lo.x > hi.x || lo.y > hi.y || lo.z > hi.z;
    const __half emptyLo = __float2half_rd(MS_HALF_MAX), emptyHi = __float2half_ru(-MS_HALF_MAX);
    boxes[blk].minX[sl] = empty ? emptyLo : msHalfDown(lo.x, o.x);
    boxes[blk].minY[sl] = empty ? emptyLo : msHalfDown(lo.y, o.y);
    boxes[blk].minZ[sl] = empty ? emptyLo : msHalfDown(lo.z, o.z);
    boxes[blk].maxX[sl] = empty ? emptyHi : msHalfUp(hi.x, o.x);
    boxes[blk].maxY[sl] = empty ? emptyHi : msHalfUp(hi.y, o.y);
    boxes[blk].maxZ[sl] = empty ? emptyHi : msHalfUp(hi.z, o.z);
}

__device__ __forceinline__ bool msAnyEq4(uint4 v, uint32_t t) {
    return v.x == t || v.y == t || v.z == t || v.w == t;
}

__device__ __forceinline__ uint4 msEdgeInfo(uint4 e) { return e; }
__device__ __forceinline__ uint4 msEdgeInfo(uint2 e) {
    return make_uint4(e.x & 65535u, e.x >> 16, e.y, 0u);
}

template<typename Index4>
__device__ __forceinline__ uint4 msWiden(Index4 v) { return make_uint4(v.x, v.y, v.z, v.w); }

template<typename Ring>
__device__ __forceinline__ MeshletDirectNeighbors msLoadAdj8(const Ring* __restrict__ arr, uint32_t idx) {
    const auto* p = reinterpret_cast<const typename Ring::Vector*>(arr) + 2u * idx;
    return { msWiden(__ldg(p)), msWiden(__ldg(p + 1)) };
}

template<typename Ring>
__device__ __forceinline__ bool msIsDirectNeighbor(
    uint32_t target, const MeshletDirectNeighbors& ring, const Ring* __restrict__ table
) {
    if constexpr (Ring::more) {
        return fcdRingHas<true>(target, ring.first, ring.second, reinterpret_cast<const uint4*>(table));
    }
    return msAnyEq4(ring.first, target) || msAnyEq4(ring.second, target);
}

// Propagation still takes at most eight neighbors. An overflowing row stores
// neighbor eight immediately after the list length, not in the marker itself.
template<typename Ring>
__device__ __forceinline__ uint32_t msSeedNeighbor(
    const MeshletDirectNeighbors& ring, uint32_t slot, const Ring* __restrict__ table
) {
    const uint32_t nb = slot < 4u ? msLane4(ring.first, slot) : msLane4(ring.second, slot - 4u);
    if constexpr (Ring::more) {
        if (slot == 7u && nb != MS_INVALID_ID && (nb & 0x80000000u) != 0u) {
            return __ldg(reinterpret_cast<const uint32_t*>(table) + (nb & 0x7fffffffu) + 1u);
        }
    }
    return nb;
}

template<typename Ring>
__device__ __forceinline__ bool msIsLocalFace(
    bool isVirt, uint32_t ra, uint32_t rb, uint32_t rc,
    const MeshletDirectNeighbors& adj0, uint32_t u1,
    const Ring* __restrict__ reordVertAdj8
) {
    if (!isVirt) {
        return msIsDirectNeighbor(ra, adj0, reordVertAdj8) || msIsDirectNeighbor(rb, adj0, reordVertAdj8) ||
               msIsDirectNeighbor(rc, adj0, reordVertAdj8);
    }
    const MeshletDirectNeighbors adj1 = msLoadAdj8(reordVertAdj8, u1);
    const auto either = [&](uint32_t v) {
        return msIsDirectNeighbor(v, adj0, reordVertAdj8) || msIsDirectNeighbor(v, adj1, reordVertAdj8);
    };
    const uint32_t cnt = uint32_t(either(ra)) + uint32_t(either(rb)) + uint32_t(either(rc));
    return cnt >= 2u;
}

__device__ __forceinline__ float3 msGatherQueryPos(
    uint32_t rv, uint32_t vertexCount, const float* __restrict__ pos,
    const uint32_t* __restrict__ reordToOrigV, const uint4* __restrict__ virtSampleInfo
) {
    if (rv < vertexCount) {
        const uint32_t ov = __ldg(reordToOrigV + rv);
        return (ov < vertexCount) ? readV3(pos, ov) : make_float3(0.0f, 0.0f, 0.0f);
    }
    const uint4 vs = __ldg(virtSampleInfo + (rv - vertexCount));
    const uint32_t ov0 = (vs.x < vertexCount) ? __ldg(reordToOrigV + vs.x) : 0u;
    const uint32_t ov1 = (vs.y < vertexCount) ? __ldg(reordToOrigV + vs.y) : 0u;
    const float3 p0 = (ov0 < vertexCount) ? readV3(pos, ov0) : make_float3(0.0f, 0.0f, 0.0f);
    const float3 p1 = (ov1 < vertexCount) ? readV3(pos, ov1) : make_float3(0.0f, 0.0f, 0.0f);
    const float t = __uint_as_float(vs.z);
    return f3_fma(f3_sub(p1, p0), t, p0);
}

// ============================================================================
// Kernel 1: Gather reordered + virtual positions & evaluate CFL trigger
// ============================================================================
// VT_BUDGET (regular high recall) also reduces the extrema of this step's vertex displacements.
template<bool VT_BUDGET>
__global__ void ms_gather_pos_cfl_kernel(
    MeshletParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ reordToOrigV,
    float4* __restrict__ pos4Out,
    const float4* __restrict__ prevPos4,
    uint32_t* __restrict__ doDiscFlag,
    uint32_t* __restrict__ pairCounts,
    const uint4* __restrict__ virtSampleInfo
) {
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;
    const uint32_t curStep = doDiscFlag[5];

    if (tgId == 0u && lid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
        doDiscFlag[u.flagSlot ^ 1u] = 0u;
        doDiscFlag[2u + (u.flagSlot ^ 1u)] = 0u;
        if (curStep == 0u) {
            atomicExch(&doDiscFlag[u.flagSlot], 1u);
            doDiscFlag[2u + u.flagSlot] = 0u;
            doDiscFlag[4] = 0u;
        } else {
            const uint32_t s = doDiscFlag[4] + 1u;
            doDiscFlag[4] = s;
            if (s >= u.stride) atomicExch(&doDiscFlag[u.flagSlot], 1u);
        }
    }

    const uint32_t rv = tgId * 256u + lid;
    bool fast = false;
    uint32_t motion[MS_MOTION_KEYS] = {};  // stays 0 on virtual samples and padding
    if (rv < u.totalQueryCount) {
        const float3 p = msGatherQueryPos(rv, u.vertexCount, pos, reordToOrigV, virtSampleInfo);
        if (curStep != 0u && rv < u.vertexCount) {
            const float4 prevStep = pos4Out[rv];
            const float4 prevDisc = __ldg(prevPos4 + rv);
            const float3 dpStep = make_float3(p.x - prevStep.x, p.y - prevStep.y, p.z - prevStep.z);
            const float3 dpCum  = make_float3(p.x - prevDisc.x, p.y - prevDisc.y, p.z - prevDisc.z);
            bool relative = false;
            if (u.spatial && u.vertexCount != 0u) {
                const uint32_t av = min(u.anchorRv, u.vertexCount - 1u);
                const float3 anchor = msGatherQueryPos(av, u.vertexCount, pos, reordToOrigV, virtSampleInfo);
                const float4 prevAnchor = __ldg(prevPos4 + av);
                const float3 anchorDelta = make_float3(anchor.x - prevAnchor.x, anchor.y - prevAnchor.y, anchor.z - prevAnchor.z);
                const float3 delta = f3_sub(dpCum, anchorDelta);
                relative = f3_dot(delta, delta) >= u.queryRadiusSq * (0.125f * 0.125f);
            }
            // A non-finite position, in this frame or stored from an earlier one, also counts as fast.
            // The test reads exponent bits of loaded values, as fast math may treat computed ones as finite.
            fast = relative || (f3_dot(dpStep, dpStep) > u.queryRadiusSq * MS_CFL_STEP_SCALE_SQ) ||
                   (f3_dot(dpCum, dpCum)   > u.queryRadiusSq * MS_CFL_CUM_SCALE_SQ) ||
                   f3_non_finite(p) || f3_non_finite(make_float3(prevStep.x, prevStep.y, prevStep.z)) ||
                   f3_non_finite(make_float3(prevDisc.x, prevDisc.y, prevDisc.z));
            if constexpr (VT_BUDGET) {
                motion[0] = __float_as_uint(f3_dot(dpStep, dpStep));
                motion[1] = msFloatKey(-dpStep.x);
                motion[2] = msFloatKey(-dpStep.y);
                motion[3] = msFloatKey(-dpStep.z);
                motion[4] = msFloatKey(dpStep.x);
                motion[5] = msFloatKey(dpStep.y);
                motion[6] = msFloatKey(dpStep.z);
            }
        }
        pos4Out[rv] = make_float4(p.x, p.y, p.z, 0.0f);
    }
    if (__any_sync(0xFFFFFFFFu, fast) && lane == 0u) {
        atomicExch(&doDiscFlag[u.flagSlot], 1u);
    }
    if constexpr (VT_BUDGET) {
        // Every thread of the block takes part, including those without a vertex.
        __shared__ uint32_t sMotion[MS_MOTION_KEYS][8];
        #pragma unroll
        for (uint32_t i = 0u; i < MS_MOTION_KEYS; ++i) {
            const uint32_t m = msWarpMaxU32(motion[i]);
            if (lane == 0u) sMotion[i][lid >> 5u] = m;
        }
        __syncthreads();
        if (lid < MS_MOTION_KEYS) {
            uint32_t m = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) m = max(m, sMotion[lid][w]);
            if (m != 0u) atomicMax(&doDiscFlag[MS_MOTION_WORD + lid], m);
        }
    }
}

// Regular high recall: choose this step's mode after all gather blocks have finished. Points on faces,
// edges and virtual samples are convex combinations of vertices, so one step changes the distance of any
// two of them by at most D = min(2 max|u|, |max u - min u|). Summing D also covers motion that reverses.
__global__ void ms_finalize_vt_budget_kernel(MeshletParams u, uint32_t* __restrict__ s) {
    const uint32_t radiusSqBits = __float_as_uint(u.queryRadiusSq);
    const uint32_t radiusBits = __float_as_uint(u.queryRadius);
    uint32_t mode = MS_MODE_FULL;
    float budget = 0.0f;
    // Step 0 already requests full discovery. Later, any change of the radius does.
    const bool full = s[u.flagSlot] == MS_MODE_FULL || s[MS_RADIUS_SQ_WORD] != radiusSqBits ||
                      s[MS_RADIUS_WORD] != radiusBits;
    if (!full) {
        const uint32_t* m = s + MS_MOTION_WORD;
        float travel = 0.0f;
        if (m[1] != 0u) {
            const float dx = msKeyFloat(m[4]) + msKeyFloat(m[1]);
            const float dy = msKeyFloat(m[5]) + msKeyFloat(m[2]);
            const float dz = msKeyFloat(m[6]) + msKeyFloat(m[3]);
            travel = fminf(2.0f * sqrtf(__uint_as_float(m[0])), sqrtf(dx * dx + dy * dy + dz * dz));
        }
        budget = __uint_as_float(s[MS_BUDGET_WORD]) + travel;
        const bool refresh = !(budget <= MS_VT_BUDGET_SCALE * u.queryRadius);
        mode = refresh ? MS_MODE_VT : MS_MODE_REUSE;
        if (refresh) budget = 0.0f;
    }
    // Always write the mode. A replayed user graph can leave the previous one in this slot.
    s[u.flagSlot] = mode;
    s[MS_RADIUS_SQ_WORD] = radiusSqBits;
    s[MS_RADIUS_WORD] = radiusBits;
    s[MS_BUDGET_WORD] = __float_as_uint(budget);
    for (uint32_t i = 0u; i < MS_MOTION_KEYS; ++i) s[MS_MOTION_WORD + i] = 0u;
}

// ============================================================================
// Kernel 2: Build TriBox4 + MeshletBox32 + SuperBox32 (discovery steps only)
// ============================================================================
__global__ void ms_build_boxes_kernel(
    MeshletParams u,
    const uint32_t* __restrict__ meshletReordVerts,
    const float4* __restrict__ pos4,
    MeshletBox32* __restrict__ superBoxes,
    const uint32_t* __restrict__ meshletFaceCount,
    const uint32_t* __restrict__ meshletFacesLocal,
    MeshletTriBox4* __restrict__ triBoxesOut,
    MeshletBox32* __restrict__ meshletBoxes32,
    const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t blk = blockIdx.x;
    if (blk >= ((u.meshletCount + 31u) >> 5u)) return;

    const uint32_t lid = threadIdx.x;
    const uint32_t sgId = lid >> 5u;
    const uint32_t lane = lid & 31u;

    __shared__ float sVx[8][32], sVy[8][32], sVz[8][32];
    __shared__ float3 sLo[8], sHi[8];
    const float3 origin = msFrameOrigin(u, pos4);
    // Warps without a live meshlet (partial last block) keep an empty box and drop out of the reduction.
    float3 sgLo = make_float3(MS_FLT_MAX, MS_FLT_MAX, MS_FLT_MAX);
    float3 sgHi = make_float3(-MS_FLT_MAX, -MS_FLT_MAX, -MS_FLT_MAX);

    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            const uint32_t rv = __ldg(meshletReordVerts + m * 32u + lane);
            const float4 p4 = (rv < u.vertexCount) ? __ldg(pos4 + rv) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float3 p = make_float3(p4.x, p4.y, p4.z);
            sVx[sgId][lane] = p.x; sVy[sgId][lane] = p.y; sVz[sgId][lane] = p.z;
            const bool pFinite = (rv < u.vertexCount) && !f3_non_finite(p);
            const bool anyFinite = __any_sync(0xFFFFFFFFu, pFinite);
            const float3 lo = msWarpMinFloat3(pFinite ? p : make_float3(MS_FLT_MAX, MS_FLT_MAX, MS_FLT_MAX));
            const float3 hi = msWarpMaxFloat3(pFinite ? p : make_float3(-MS_FLT_MAX, -MS_FLT_MAX, -MS_FLT_MAX));
            __syncwarp();

            const uint32_t fCnt = __ldg(meshletFaceCount + m);
            // Empty lane: inverted at the FP16 limits, so it never passes.
            __half tLoX = __float2half_rd(MS_HALF_MAX), tLoY = tLoX, tLoZ = tLoX;
            __half tHiX = __float2half_ru(-MS_HALF_MAX), tHiY = tHiX, tHiZ = tHiX;
            if (lane < fCnt) {
                const uint32_t fp = __ldg(meshletFacesLocal + m * 32u + lane);
                const uint32_t ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                const float3 a = make_float3(sVx[sgId][ia], sVy[sgId][ia], sVz[sgId][ia]);
                const float3 b = make_float3(sVx[sgId][ib], sVy[sgId][ib], sVz[sgId][ib]);
                const float3 c = make_float3(sVx[sgId][ic], sVy[sgId][ic], sVz[sgId][ic]);
                if (!f3_non_finite(a) && !f3_non_finite(b) && !f3_non_finite(c)) {
                    const float3 fLo = f3_min(a, f3_min(b, c));
                    const float3 fHi = f3_max(a, f3_max(b, c));
                    tLoX = msHalfDown(fLo.x, origin.x); tLoY = msHalfDown(fLo.y, origin.y); tLoZ = msHalfDown(fLo.z, origin.z);
                    tHiX = msHalfUp(fHi.x, origin.x);   tHiY = msHalfUp(fHi.y, origin.y);   tHiZ = msHalfUp(fHi.z, origin.z);
                }
            }
            const int baseL = static_cast<int>(lane & ~3u);
            MeshletTriBox4 tb;
            tb.minX[0] = __halves2half2(tLoX, msShflHalf(tLoX, baseL + 1));
            tb.minX[1] = __halves2half2(msShflHalf(tLoX, baseL + 2), msShflHalf(tLoX, baseL + 3));
            tb.minY[0] = __halves2half2(tLoY, msShflHalf(tLoY, baseL + 1));
            tb.minY[1] = __halves2half2(msShflHalf(tLoY, baseL + 2), msShflHalf(tLoY, baseL + 3));
            tb.minZ[0] = __halves2half2(tLoZ, msShflHalf(tLoZ, baseL + 1));
            tb.minZ[1] = __halves2half2(msShflHalf(tLoZ, baseL + 2), msShflHalf(tLoZ, baseL + 3));
            tb.maxX[0] = __halves2half2(tHiX, msShflHalf(tHiX, baseL + 1));
            tb.maxX[1] = __halves2half2(msShflHalf(tHiX, baseL + 2), msShflHalf(tHiX, baseL + 3));
            tb.maxY[0] = __halves2half2(tHiY, msShflHalf(tHiY, baseL + 1));
            tb.maxY[1] = __halves2half2(msShflHalf(tHiY, baseL + 2), msShflHalf(tHiY, baseL + 3));
            tb.maxZ[0] = __halves2half2(tHiZ, msShflHalf(tHiZ, baseL + 1));
            tb.maxZ[1] = __halves2half2(msShflHalf(tHiZ, baseL + 2), msShflHalf(tHiZ, baseL + 3));
            if ((lane & 3u) == 0u) triBoxesOut[m * 8u + (lane >> 2u)] = tb;
            if (lane == 0u) {
                // lo > hi when no vertex is finite: an empty box that stays out of the reduction.
                msStoreBox32(meshletBoxes32, m, lo, hi, origin);
                if (anyFinite) {
                    sgLo = f3_min(sgLo, lo);
                    sgHi = f3_max(sgHi, hi);
                }
            }
        }
    }
    if (lane == 0u) { sLo[sgId] = sgLo; sHi[sgId] = sgHi; }
    __syncthreads();

    if (lid == 0u) {
        float3 outLo = sLo[0], outHi = sHi[0];
        for (uint32_t i = 1u; i < 8u; ++i) {
            outLo = f3_min(outLo, sLo[i]);
            outHi = f3_max(outHi, sHi[i]);
        }
        msStoreBox32(superBoxes, blk, outLo, outHi, origin);
    }
}

// ============================================================================
// VT Discovery & Reuse Helpers
// ============================================================================
template<bool BRANCHLESS_TRI = true, typename Index4, typename Ring>
__device__ __forceinline__ void msTestVtFace(
    bool isVirt, bool reuse, uint32_t u0, uint32_t u1, float3 myP,
    bool& adjLoaded, MeshletDirectNeighbors& myAdj0,
    const Ring* __restrict__ reordVertAdj8,
    uint32_t slot, uint32_t maxSlot, uint32_t faceCount,
    const Index4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    Top4& top
) {
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    const auto fv = __ldg(meshletFaceReordVerts + slot);
    if (fv.w >= faceCount) return;
    const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
    if (!top.filter.accepts(u0, ra) || (!top.filter.external && (u0 == ra || u0 == rb || u0 == rc))) return;
    if (!top.filter.external && isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
    const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
    const float3 pa = make_float3(pa4.x, pa4.y, pa4.z);
    const float3 pb = make_float3(pb4.x, pb4.y, pb4.z);
    const float3 pc = make_float3(pc4.x, pc4.y, pc4.z);
    if (reuse) {
        if (fcd_point_box_dist_sq(myP, f3_min(pa, f3_min(pb, pc)), f3_max(pa, f3_max(pb, pc))) >= top.worst) return;
    }
    float td2;
    if constexpr (BRANCHLESS_TRI) {
        td2 = fcd_tri_dist_sq_bounded_branchless(pa, pb, pc, myP, top.worst);
    } else {
        td2 = fcd_tri_dist_sq_bounded(pa, pb, pc, myP, top.worst);
    }
    if (td2 < top.worst) {
        bool isLoc = false;
        if (!top.filter.external && (reuse || td2 >= MS_CREASE_R2)) {
            if (!adjLoaded) { myAdj0 = msLoadAdj8(reordVertAdj8, u0); adjLoaded = true; }
            isLoc = msIsLocalFace(isVirt, ra, rb, rc, myAdj0, u1, reordVertAdj8);
            if (isLoc && td2 >= MS_CREASE_R2) return;
        }
        msTop4Insert(top, reuse ? (slot | (isLoc ? MS_LOCAL_BIT : 0u)) : slot, td2);
    }
}

__device__ __forceinline__ __half msHalfPointBoxDistSq(
    __half bLoX, __half bLoY, __half bLoZ, __half bHiX, __half bHiY, __half bHiZ,
    __half qLoX, __half qLoY, __half qLoZ, __half qHiX, __half qHiY, __half qHiZ
) {
#if MS_HAS_HMNMX2
    const __half z = __float2half_rn(0.0f);
    const __half gx = __hmax(__hmax(__hsub(bLoX, qHiX), __hsub(qLoX, bHiX)), z);
    const __half gy = __hmax(__hmax(__hsub(bLoY, qHiY), __hsub(qLoY, bHiY)), z);
    const __half gz = __hmax(__hmax(__hsub(bLoZ, qHiZ), __hsub(qLoZ, bHiZ)), z);
    return __hfma(gx, gx, __hfma(gy, gy, __hmul(gz, gz)));
#else
    const __half2 z2 = __float2half2_rn(0.0f);
    const __half2 gxy = msGapHalf2(__halves2half2(bLoX, bLoY), __halves2half2(bHiX, bHiY),
                                   __halves2half2(qLoX, qLoY), __halves2half2(qHiX, qHiY), z2);
    const __half2 gzz = msGapHalf2(__halves2half2(bLoZ, bLoZ), __halves2half2(bHiZ, bHiZ),
                                   __halves2half2(qLoZ, qLoZ), __halves2half2(qHiZ, qHiZ), z2);
    const __half2 sq = __hmul2(gxy, gxy);
    const __half2 sqz = __hmul2(gzz, gzz);
    return __hadd(__hadd(__low2half(sq), __high2half(sq)), __low2half(sqz));
#endif
}

#if FCD_ST_KNN_SLOTS == 8
struct MsWarpBounds {
    uint32_t x, y, z;
};

__device__ __forceinline__ __half msWarpBoxDistSq(
    const MeshletBox32& box, uint32_t lane, const volatile MsWarpBounds& bounds
) {
    const uint32_t x = bounds.x, y = bounds.y, z = bounds.z;
    return msHalfPointBoxDistSq(
        __ldg(&box.minX[lane]), __ldg(&box.minY[lane]), __ldg(&box.minZ[lane]),
        __ldg(&box.maxX[lane]), __ldg(&box.maxY[lane]), __ldg(&box.maxZ[lane]),
        __ushort_as_half(x), __ushort_as_half(y), __ushort_as_half(z),
        __ushort_as_half(x >> 16u), __ushort_as_half(y >> 16u), __ushort_as_half(z >> 16u)
    );
}
#endif

#if FCD_ST_KNN_SLOTS == 4
// Two alternating 32-entry banks. Each enqueue adds at most one item per
// lane, so a partial bank can overflow into the next one before a flush.
struct MsVtQueue {
    uint2 items[64]; // slot, owner lane | maybeLocal << 5 | isVirt << 6
    uint32_t hits[32];
    float distances[32];
};

template<typename Index4, typename Ring>
__device__ __forceinline__ void msFlushVtQueue(
    MsVtQueue& q, uint32_t base, uint32_t count, float3 myP, uint32_t myU0, uint32_t myU1,
    const Index4* __restrict__ meshletFaceReordVerts, const float4* __restrict__ pos4,
    const Ring* __restrict__ reordVertAdj8, Top4& top, __half& worstD2H
) {
    constexpr unsigned full = 0xffffffffu;
    const uint32_t lane = threadIdx.x & 31u;
    q.hits[lane] = 0u;
    __syncwarp();
    const uint2 item = lane < count ? q.items[base + lane] : make_uint2(0, 0);
    const uint32_t owner = item.y & 31u;
    // All lanes participate in the shuffles, including the unused tail.
    const bool local = (item.y & 32u) != 0, virt = (item.y & 64u) != 0;
    const float3 p = make_float3(__shfl_sync(full, myP.x, owner), __shfl_sync(full, myP.y, owner),
                                 __shfl_sync(full, myP.z, owner));
    const float bound = __shfl_sync(full, top.worst, owner);
    const uint32_t u0 = __shfl_sync(full, myU0, owner), u1 = __shfl_sync(full, myU1, owner);
    if (lane < count && bound > 0.0f) {
        const auto f = __ldg(meshletFaceReordVerts + item.x);
        const bool incident = local && (u0 == f.x || u0 == f.y || u0 == f.z ||
                                       (virt && (u1 == f.x || u1 == f.y || u1 == f.z)));
        if (top.filter.accepts(u0, f.x) && !incident) {
            const float4 a = __ldg(pos4 + f.x), b = __ldg(pos4 + f.y), c = __ldg(pos4 + f.z);
            const float d2 = fcd_tri_dist_sq_bounded_branchless(
                make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z),
                make_float3(c.x, c.y, c.z), p, bound);
            if (d2 < bound && !(local && d2 >= MS_CREASE_R2 &&
                                msIsLocalFace(virt, f.x, f.y, f.z, msLoadAdj8(reordVertAdj8, u0), u1, reordVertAdj8))) {
                q.distances[lane] = d2;
                atomicOr(q.hits + owner, 1u << lane);
            }
        }
    }
    __syncwarp();
    // Replay in candidate order. Earlier hits can tighten the owner's bound.
    uint32_t hits = q.hits[lane];
    if (hits) {
        do {
            const uint32_t src = __ffs(hits) - 1;
            const float d2 = q.distances[src];
            if (d2 < top.worst) msTop4Insert(top, q.items[base + src].x, d2);
            hits &= hits - 1;
        } while (hits);
        worstD2H = __float2half_ru(top.worst * 1.005f + 1.0e-6f);
    }
    __syncwarp();
}
#endif

template<typename Index4, typename Ring>
__device__ __forceinline__ void msTestMeshletVt(
#if FCD_ST_KNN_SLOTS == 4
    MsVtQueue& q, uint32_t& written,
#endif
    uint32_t m,
    __half mLoX, __half mLoY, __half mLoZ, __half mHiX, __half mHiY, __half mHiZ,
    bool active, bool isVirt, uint32_t myU0, uint32_t myU1, float3 myP,
    __half myLoX, __half myLoY, __half myLoZ, __half myHiX, __half myHiY, __half myHiZ,
    const MeshletVertLocalMask& myLoc, __half creaseH,
    const MeshletTriBox4* __restrict__ triBoxes,
    const Index4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    const Ring* __restrict__ reordVertAdj8,
    Top4& top, __half& worstD2H
) {
    const bool laneHit = active && (top.worst > 0.0f) && __hle(
        msHalfPointBoxDistSq(mLoX, mLoY, mLoZ, mHiX, mHiY, mHiZ, myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ),
        worstD2H
    );
#if FCD_ST_KNN_SLOTS == 4
    const unsigned hits = __ballot_sync(0xffffffffu, laneHit);
    if (!hits) return;
#else
    if (!__any_sync(0xFFFFFFFFu, laneHit)) return;
#endif

    const uint32_t tbBase = m * 8u, fBaseSlot = m * 32u;
    uint32_t passMask = 0u;
    const bool allLocCovered = (myLoc.m0 == MS_INVALID_ID) || ((myLoc.m0 & MS_LOCAL_BIT) != 0u);
    const uint32_t locM0 = (myLoc.m0 != MS_INVALID_ID) ? (myLoc.m0 & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t locM1 = (myLoc.m1 != MS_INVALID_ID) ? (myLoc.m1 & MS_ID_MASK) : MS_INVALID_ID;
    const bool isLoc0 = (m == locM0), isLoc1 = (m == locM1);
    const bool anyLoc = !top.filter.external && __any_sync(0xFFFFFFFFu, laneHit && (isLoc0 || isLoc1));
#if FCD_ST_KNN_SLOTS == 4
    // Rank live queries, split the eight rows over 4, 2 or 1 lanes per
    // query, then reduce both masks and shuffle them back to the owners.
    const unsigned lane = threadIdx.x & 31u;
    const unsigned count = __popc(hits);
    const unsigned ownerRank = __popc(hits & ((1u << lane) - 1u));
    const bool sparse = count <= 16;
    const unsigned owners = sparse ? (count <= 8 ? 8u : 16u) : 32u;
    __half bound = worstD2H;
    if (sparse) {
        __shared__ unsigned lanes[MS_VT_SG_PER_TG][16];
        unsigned* ids = lanes[threadIdx.x >> 5];
        if (laneHit) ids[ownerRank] = lane;
        __syncwarp();
        // Extra lanes repeat a live query. Only ranks below count are read back.
        const unsigned owner = ids[min(lane & (owners - 1), count - 1)];
        __syncwarp();
        bound = msShflHalf(worstD2H, owner);
        myLoX = msShflHalf(myLoX, owner); myHiX = msShflHalf(myHiX, owner);
        myLoY = msShflHalf(myLoY, owner); myHiY = msShflHalf(myHiY, owner);
        myLoZ = msShflHalf(myLoZ, owner); myHiZ = msShflHalf(myHiZ, owner);
    }
    const __half2 loX2 = __half2half2(myLoX), loY2 = __half2half2(myLoY), loZ2 = __half2half2(myLoZ);
    const __half2 hiX2 = __half2half2(myHiX), hiY2 = __half2half2(myHiY), hiZ2 = __half2half2(myHiZ);
    const __half2 worst2 = __half2half2(bound), crease2 = __half2half2(creaseH);
    uint32_t creaseMask = 0u;
    // Each group of "owners" lanes covers owners / 4 consecutive rows.
    const unsigned start = (lane & ~(owners - 1)) >> 2;
    #pragma unroll 2
    for (unsigned i = 0; i < (owners >> 2); ++i) {
        const unsigned g = start + i;
        __half2 d01, d23;
        msTriBoxDistSq4(triBoxes + tbBase + g, loX2, hiX2, loY2, hiY2, loZ2, hiZ2, d01, d23);
        passMask |= msMask4(d01, d23, worst2) << (4 * g);
        if (anyLoc) creaseMask |= msMask4(d01, d23, crease2) << (4 * g);
    }
    if (sparse) {
        if (count <= 8) {
            passMask |= __shfl_xor_sync(0xffffffffu, passMask, 8);
            creaseMask |= __shfl_xor_sync(0xffffffffu, creaseMask, 8);
        }
        passMask |= __shfl_xor_sync(0xffffffffu, passMask, 16);
        creaseMask |= __shfl_xor_sync(0xffffffffu, creaseMask, 16);
        passMask = __shfl_sync(0xffffffffu, passMask, ownerRank);
        creaseMask = __shfl_sync(0xffffffffu, creaseMask, ownerRank);
    }
    if (!laneHit) passMask = 0;
#endif
    if (laneHit) {
#if FCD_ST_KNN_SLOTS == 8
        // Keep the original one-lane mask loop to avoid spilling Top-8.
        const __half2 loX2 = __half2half2(myLoX), loY2 = __half2half2(myLoY), loZ2 = __half2half2(myLoZ);
        const __half2 hiX2 = __half2half2(myHiX), hiY2 = __half2half2(myHiY), hiZ2 = __half2half2(myHiZ);
        const __half2 worst2 = __half2half2(worstD2H), crease2 = __half2half2(creaseH);
        uint32_t creaseMask = 0u;
        #pragma unroll
        for (uint32_t g = 0u; g < 8u; ++g) {
            __half2 d01, d23;
            msTriBoxDistSq4(triBoxes + (tbBase + g), loX2, hiX2, loY2, hiY2, loZ2, hiZ2, d01, d23);
            const uint32_t shift = g << 2u;
            passMask |= (msMask4(d01, d23, worst2) << shift);
            if (anyLoc) creaseMask |= (msMask4(d01, d23, crease2) << shift);
        }
#endif
        if (anyLoc) {
            if (isLoc0)      { passMask &= ~myLoc.inc0; passMask &= ~(myLoc.ring0 & ~creaseMask); }
            else if (isLoc1) { passMask &= ~myLoc.inc1; passMask &= ~(myLoc.ring1 & ~creaseMask); }
        }
#if FCD_ST_KNN_SLOTS == 8
        // Temporal and neighbor seeds can already occupy either half of the list.
        #pragma unroll
        for (uint32_t k = 0u; k < FCD_ST_KNN_SLOTS; ++k) {
            const uint32_t id = top.id(k);
            if ((id ^ fBaseSlot) < 32u) passMask &= ~(1u << (id & 31u));
        }
#else
        if ((top.b0 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b0 & 31u));
        if ((top.b1 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b1 & 31u));
        if ((top.b2 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b2 & 31u));
        if ((top.b3 ^ fBaseSlot) < 32u) passMask &= ~(1u << (top.b3 & 31u));
#endif
    }
    if (!__any_sync(0xFFFFFFFFu, passMask != 0u)) return;

    // The two meshlet masks only account for the first eight neighbors.
    const bool maybeLocal = !top.filter.external && (Ring::more || isLoc0 || isLoc1 || !allLocCovered);
#if FCD_ST_KNN_SLOTS == 4
    // Append one face per owner at a time, in increasing face order.
    // The low five bits of written give the fill level, bit 5 selects the bank.
    const uint32_t meta = lane | (uint32_t(maybeLocal) << 5u) | (uint32_t(isVirt) << 6u);
    while (const unsigned mask = __ballot_sync(0xffffffffu, passMask != 0)) {
        const uint32_t n = __popc(mask);
        if (passMask) {
            const uint32_t rank = __popc(mask & ((1u << lane) - 1));
            const uint32_t fi = __ffs(passMask) - 1;
            q.items[(written + rank) & 63u] = make_uint2(fBaseSlot + fi, meta);
            passMask &= passMask - 1;
        }
        if ((written & 31u) + n >= 32u) {
            msFlushVtQueue(q, written & 32u, 32, myP, myU0, myU1,
                           meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
            if (top.worst == 0.0f) passMask = 0u;
        }
        written += n;
    }
#else
    while (passMask != 0u && top.worst > 0.0f) {
        const uint32_t fi = static_cast<uint32_t>(__ffs(static_cast<int>(passMask)) - 1);
        passMask &= (passMask - 1u);
        const uint32_t slot = fBaseSlot + fi;
        const auto fv = __ldg(meshletFaceReordVerts + slot);
        const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
        if (!top.filter.accepts(myU0, ra)) continue;
        if (maybeLocal) {
            if (myU0 == ra || myU0 == rb || myU0 == rc) continue;
            if (isVirt && (myU1 == ra || myU1 == rb || myU1 == rc)) continue;
        }
        const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
        const float td2 = fcd_tri_dist_sq_bounded_branchless(
            make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
            make_float3(pc4.x, pc4.y, pc4.z), myP, top.worst
        );
        if (td2 < top.worst) {
            if (maybeLocal && td2 >= MS_CREASE_R2 && msIsLocalFace(isVirt, ra, rb, rc, msLoadAdj8(reordVertAdj8, myU0), myU1, reordVertAdj8)) continue;
            msTop4Insert(top, slot, td2);
            worstD2H = __float2half_ru(top.worst * 1.005f + 1.0e-6f);
        }
    }
#endif
}

template<typename Index4, typename Ring>
__device__ __forceinline__ void msFlushCandList(
    const uint32_t* sCand, uint32_t head, uint32_t tail,
    bool active, bool isVirt, uint32_t myU0, uint32_t myU1, float3 myP,
#if FCD_ST_KNN_SLOTS == 8
    const MeshletParams& u, const MeshletVertLocalMask* __restrict__ masks, uint32_t query,
#else
    __half myLoX, __half myLoY, __half myLoZ, __half myHiX, __half myHiY, __half myHiZ,
    const MeshletVertLocalMask& myLoc, __half creaseH,
#endif
    const MeshletBox32* __restrict__ meshletBoxes32,
    const MeshletTriBox4* __restrict__ triBoxes,
    const Index4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ pos4,
    const Ring* __restrict__ reordVertAdj8,
    Top4& top, __half& worstD2H
) {
#if FCD_ST_KNN_SLOTS == 8
    // FP16 query bounds in the frame ms_build_boxes used for this step's boxes. Re-read from the kernel
    // parameters and pos4 here rather than kept live across the candidate loop (it would spill at 80 registers).
    const float3 origin = msFrameOrigin(u, pos4);
    const float3 safeP = active ? myP : origin;
    const __half myLoX = msHalfDown(safeP.x, origin.x), myLoY = msHalfDown(safeP.y, origin.y), myLoZ = msHalfDown(safeP.z, origin.z);
    const __half myHiX = msHalfUp(safeP.x, origin.x),   myHiY = msHalfUp(safeP.y, origin.y),   myHiZ = msHalfUp(safeP.z, origin.z);
    const MeshletVertLocalMask myLoc = masks[query];
    const __half creaseH = __float2half_ru(MS_CREASE_R2 * 1.005f + 1.0e-6f);
#else
    __shared__ MsVtQueue queues[MS_VT_SG_PER_TG];
    MsVtQueue& q = queues[threadIdx.x >> 5];
#endif
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
#if FCD_ST_KNN_SLOTS == 4
        uint32_t written = 0;
#endif
        const uint32_t lo = (pass == 0u) ? 0u : tail;
        const uint32_t hi = (pass == 0u) ? head : MS_CAND_CAP;
        for (uint32_t i = lo; i < hi; ++i) {
            const uint32_t m = sCand[i], blk = m >> 5u, sl = m & 31u;
            const MeshletBox32* mb = meshletBoxes32 + blk;
            msTestMeshletVt(
#if FCD_ST_KNN_SLOTS == 4
                q, written,
#endif
                m,
                __ldg(&mb->minX[sl]), __ldg(&mb->minY[sl]), __ldg(&mb->minZ[sl]),
                __ldg(&mb->maxX[sl]), __ldg(&mb->maxY[sl]), __ldg(&mb->maxZ[sl]),
                active, isVirt, myU0, myU1, myP, myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ,
                myLoc, creaseH, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H
            );
        }
#if FCD_ST_KNN_SLOTS == 4
        if (written & 31u) {
            msFlushVtQueue(q, written & 32u, written & 31u, myP, myU0, myU1,
                           meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H);
        }
#endif
    }
}

template<typename Index4, typename Ring>
__device__ __forceinline__ void msTagLocalSlot(
    uint32_t& b, float d, uint32_t maxSlot, bool isVirt, uint32_t myU1,
    const MeshletDirectNeighbors& adj0,
    const Index4* __restrict__ meshletFaceReordVerts,
    const Ring* __restrict__ reordVertAdj8
) {
    if (b < maxSlot && d < MS_CREASE_R2) {
        const auto fv = __ldg(meshletFaceReordVerts + b);
        if (msIsLocalFace(isVirt, fv.x, fv.y, fv.z, adj0, myU1, reordVertAdj8)) b |= MS_LOCAL_BIT;
    }
}

template<typename Index4>
__device__ __forceinline__ void msEmitVtTop4(
    bool doEmit, uint32_t origV, uint32_t maxSlot, uint32_t faceCount, uint32_t maxVtPairs,
    const Top4& top, const Index4* __restrict__ meshletFaceReordVerts,
    uint32_t* __restrict__ pairCounts, uint32_t* __restrict__ vtPairV, uint32_t* __restrict__ vtPairF
) {
#if FCD_ST_KNN_SLOTS == 8
    uint4 lo = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    uint4 hi = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    uint32_t cnt = 0u;
    if (doEmit) {
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t id = top.rawId(k);
            const uint32_t f = (id < maxSlot) ? __ldg(meshletFaceReordVerts + id).w : MS_INVALID_ID;
            if (f < faceCount) {
                if      (cnt == 0u) lo.x = f;
                else if (cnt == 1u) lo.y = f;
                else if (cnt == 2u) lo.z = f;
                else if (cnt == 3u) lo.w = f;
                else if (cnt == 4u) hi.x = f;
                else if (cnt == 5u) hi.y = f;
                else if (cnt == 6u) hi.z = f;
                else                hi.w = f;
                ++cnt;
            }
        }
    }
    msEmitWarpPairs8(cnt, origV, lo, hi, maxVtPairs, pairCounts + 0, vtPairV, vtPairF);
#else
    uint32_t e0 = MS_INVALID_ID, e1 = MS_INVALID_ID, e2 = MS_INVALID_ID, e3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        const uint32_t ids[4] = {
            (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
            (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
        };
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t f = (ids[k] < maxSlot) ? __ldg(meshletFaceReordVerts + ids[k]).w : MS_INVALID_ID;
            if (f < faceCount) {
                if (cnt == 0u) e0 = f; else if (cnt == 1u) e1 = f; else if (cnt == 2u) e2 = f; else e3 = f;
                ++cnt;
            }
        }
    }
    msEmitWarpPairs(cnt, origV, e0, origV, e1, origV, e2, origV, e3, maxVtPairs, pairCounts + 0, vtPairV, vtPairF);
#endif
}

// ============================================================================
// Kernel 3: Cooperative SuperBox32 + MeshletBox32 + TriBox4 Discovery VT
// ============================================================================
// VT_BUDGET: a VT-only refresh keeps the EE discovery age and the anchors of the absolute CFL test.
template<bool HAS_VIRTUAL, bool VT_BUDGET, typename Index4, typename Ring>
#if FCD_ST_KNN_SLOTS == 8
// Keep six blocks for ordinary meshes. Following the overflow list needs more registers.
__global__ void __launch_bounds__(128, Ring::more ? 4 : 6) ms_query_vt_kernel(
#else
__global__ void ms_query_vt_kernel(
#endif
    MeshletParams u,
    const float4* __restrict__ pos4,
    const uint2* __restrict__ clusterSpan,
    const uint32_t* __restrict__ reordToOrigV,
    const Ring* __restrict__ reordVertAdj8,
    const uint4* __restrict__ vtTop4In,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    const MeshletTriBox4* __restrict__ triBoxes,
    const Index4* __restrict__ meshletFaceReordVerts,
    const MeshletVertLocalMask* __restrict__ vertLocalMask,
    const MeshletBox32* __restrict__ meshletBoxes32,
    const MeshletBox32* __restrict__ superBoxes,
    uint4* __restrict__ vtTop4Out,
    float4* __restrict__ prevPos4,
    const uint4* __restrict__ faceAdj4,
    uint32_t* __restrict__ doDiscFlag,
    const uint4* __restrict__ virtSampleInfo
) {
    const uint32_t mode = doDiscFlag[u.flagSlot];
    if (mode == MS_MODE_REUSE) return;
    const bool anchor = !VT_BUDGET || mode == MS_MODE_FULL;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t sgId = lid >> 5u;
    const uint32_t lane = lid & 31u;

    if (tgId == 0u && lid == 0u) {
        if (anchor) doDiscFlag[4] = 0u;
        doDiscFlag[5] = doDiscFlag[5] + 1u;
    }
    const uint32_t q = tgId * MS_VT_SG_PER_TG + sgId;
    if (q >= u.queryClusterCount || u.vertexCount == 0u || u.totalQueryCount == 0u) return;

    __shared__ uint32_t sWork[MS_VT_SG_PER_TG][MS_CAND_CAP];

    const uint2 span = __ldg(clusterSpan + q);
    const uint32_t vStart = span.x, vCnt = min(span.y, 32u);
    const bool slotActive = (lane < vCnt) && (vStart + lane < u.totalQueryCount);
    const uint32_t myRv = slotActive ? (vStart + lane) : min(vStart, u.totalQueryCount - 1u);
    const bool isVirt = HAS_VIRTUAL && (myRv >= u.vertexCount);
    uint32_t myU0 = myRv, myU1 = myRv;
    if (isVirt) {
        const uint4 vs = __ldg(virtSampleInfo + (myRv - u.vertexCount));
        myU0 = min(vs.x, u.vertexCount - 1u);
        myU1 = min(vs.y, u.vertexCount - 1u);
    }

    const float4 myP4 = __ldg(pos4 + myRv);
    const float3 myP = make_float3(myP4.x, myP4.y, myP4.z);
    // Record prevPos4 before filtering non-finite lanes so #101 detects NaN/Inf on the next frame.
    if (anchor && slotActive && !isVirt) prevPos4[myRv] = make_float4(myP.x, myP.y, myP.z, 0.0f);
    const bool active = slotActive && !f3_non_finite(myP);
    if (!__any_sync(0xFFFFFFFFu, active)) {
        if (slotActive) {
            vtTop4Out[myRv * MS_CAND_STRIDE4] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
            vtTop4Out[myRv * 2u + 1u] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#endif
        }
        return;
    }

    // FP16 query bounds in the frame ms_build_boxes used for this step's boxes.
    const float3 origin = msFrameOrigin(u, pos4);
#if FCD_ST_KNN_SLOTS != 8
    const float3 safeP = active ? myP : origin;
    const __half myLoX = msHalfDown(safeP.x, origin.x), myLoY = msHalfDown(safeP.y, origin.y), myLoZ = msHalfDown(safeP.z, origin.z);
    const __half myHiX = msHalfUp(safeP.x, origin.x),   myHiY = msHalfUp(safeP.y, origin.y),   myHiZ = msHalfUp(safeP.z, origin.z);
    const MeshletVertLocalMask myLoc = vertLocalMask[myRv];
#endif
    const float3 qLo = msWarpMinFloat3(active ? myP : make_float3(MS_FLT_MAX, MS_FLT_MAX, MS_FLT_MAX));
    const float3 qHi = msWarpMaxFloat3(active ? myP : make_float3(-MS_FLT_MAX, -MS_FLT_MAX, -MS_FLT_MAX));
#if FCD_ST_KNN_SLOTS == 8
    // The warp shares these bounds. Keep the packed values in shared memory between box tests.
    __shared__ volatile MsWarpBounds qBounds[MS_VT_SG_PER_TG];
    if (lane == 0u) {
        qBounds[sgId].x = __half_as_ushort(msHalfDown(qLo.x, origin.x)) | (uint32_t(__half_as_ushort(msHalfUp(qHi.x, origin.x))) << 16u);
        qBounds[sgId].y = __half_as_ushort(msHalfDown(qLo.y, origin.y)) | (uint32_t(__half_as_ushort(msHalfUp(qHi.y, origin.y))) << 16u);
        qBounds[sgId].z = __half_as_ushort(msHalfDown(qLo.z, origin.z)) | (uint32_t(__half_as_ushort(msHalfUp(qHi.z, origin.z))) << 16u);
    }
    __syncwarp();
#else
    const __half qLoX = msHalfDown(qLo.x, origin.x), qLoY = msHalfDown(qLo.y, origin.y), qLoZ = msHalfDown(qLo.z, origin.z);
    const __half qHiX = msHalfUp(qHi.x, origin.x),   qHiY = msHalfUp(qHi.y, origin.y),   qHiZ = msHalfUp(qHi.z, origin.z);
#endif

    const float r2 = u.queryRadiusSq;
    const uint32_t maxSlot = u.meshletCount * 32u;
    Top4 top = msInitTop4(r2);
#ifdef FCD_SPLIT
    top.filter = u.filter;
#endif

    uint32_t prevX = MS_INVALID_ID;
    {
        bool adjLoaded = false;
        MeshletDirectNeighbors myAdj0;
        if (active) {
            const uint4 prev = __ldg(vtTop4In + myRv * MS_CAND_STRIDE4);
            prevX = prev.x & MS_ID_MASK;
            if (prevX < maxSlot) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(prev, k) & MS_ID_MASK, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
#if FCD_ST_KNN_SLOTS == 8
                const uint4 prevHi = __ldg(vtTop4In + myRv * 2u + 1u);
                if (prevHi.x != MS_INVALID_ID || prevHi.y != MS_INVALID_ID || prevHi.z != MS_INVALID_ID || prevHi.w != MS_INVALID_ID) {
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                     msLane4(prevHi, k) & MS_ID_MASK, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    }
                }
#endif
            }
        }
        const uint32_t nbr1 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 1);
        const uint32_t nbr4 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 4);
        if (active && top.worst > 0.25f * r2) {
            msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr1, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
            msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8, nbr4, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
        }
        if (active) {
            msTop4PromoteTop2(top);
#if FCD_ST_KNN_SLOTS == 8
            const uint32_t s0 = top.id(0u), s1 = top.id(1u);
#else
            const uint32_t s0 = top.b0, s1 = top.b1;
#endif
            if (s0 < maxSlot) {
                const uint4 fa = __ldg(faceAdj4 + s0);
                for (uint32_t k = 0u; k < 3u; ++k) {
                    msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(fa, k), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
            if (s1 < maxSlot) {
                const uint4 fa = __ldg(faceAdj4 + s1);
                for (uint32_t k = 0u; k < 3u; ++k) {
                    msTestVtFace<false>(isVirt, false, myU0, myU1, myP, adjLoaded, myAdj0, reordVertAdj8,
                                 msLane4(fa, k), maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
        }
    }

    __half worstD2H = __float2half_ru(top.worst * 1.005f + 1.0e-6f);
#if FCD_ST_KNN_SLOTS != 8
    const __half creaseH = __float2half_ru(MS_CREASE_R2 * 1.005f + 1.0e-6f);
#endif

    uint32_t head = 0u, tail = MS_CAND_CAP;
    __half sgMaxWorstH = __float2half_ru(msWarpMaxNonNeg(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
    const uint32_t laneMaskLt = (1u << lane) - 1u;

    const uint32_t numBlk = (u.meshletCount + 31u) >> 5u;
    const uint32_t numSuperBlk = (numBlk + 31u) >> 5u;
    for (uint32_t sb = 0u; sb < numSuperBlk; ++sb) {
        const uint32_t s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < numBlk) {
            const MeshletBox32* sbPtr = superBoxes + sb;
#if FCD_ST_KNN_SLOTS == 8
            const __half d2 = msWarpBoxDistSq(*sbPtr, lane, qBounds[sgId]);
#else
            const __half d2 = msHalfPointBoxDistSq(
                __ldg(&sbPtr->minX[lane]), __ldg(&sbPtr->minY[lane]), __ldg(&sbPtr->minZ[lane]),
                __ldg(&sbPtr->maxX[lane]), __ldg(&sbPtr->maxY[lane]), __ldg(&sbPtr->maxZ[lane]),
                qLoX, qLoY, qLoZ, qHiX, qHiY, qHiZ
            );
#endif
            sHit = __hle(d2, sgMaxWorstH);
        }
        uint32_t sMask = __ballot_sync(0xFFFFFFFFu, sHit);
        while (sMask != 0u) {
            const uint32_t blk = (sb << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(sMask)) - 1);
            sMask &= (sMask - 1u);
            const uint32_t m = (blk << 5u) + lane;
            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                const MeshletBox32* mb = meshletBoxes32 + blk;
#if FCD_ST_KNN_SLOTS == 8
                const __half cd2 = msWarpBoxDistSq(*mb, lane, qBounds[sgId]);
#else
                const __half cd2 = msHalfPointBoxDistSq(
                    __ldg(&mb->minX[lane]), __ldg(&mb->minY[lane]), __ldg(&mb->minZ[lane]),
                    __ldg(&mb->maxX[lane]), __ldg(&mb->maxY[lane]), __ldg(&mb->maxZ[lane]),
                    qLoX, qLoY, qLoZ, qHiX, qHiY, qHiZ
                );
#endif
                const __half zeroH = __float2half_rn(0.0f);
                hitZero = __heq(cd2, zeroH);
                hitFar  = __hgt(cd2, zeroH) && __hle(cd2, sgMaxWorstH);
            }
            const uint32_t zMask = __ballot_sync(0xFFFFFFFFu, hitZero);
            const uint32_t fMask = __ballot_sync(0xFFFFFFFFu, hitFar);
            const uint32_t nZ = static_cast<uint32_t>(__popc(zMask));
            const uint32_t nF = static_cast<uint32_t>(__popc(fMask));
            if (nZ + nF > 0u) {
                if (head + nZ + (MS_CAND_CAP - tail) + nF > MS_CAND_CAP) {
                    __syncwarp();
                    msFlushCandList(
                        sWork[sgId], head, tail, active, isVirt, myU0, myU1, myP,
#if FCD_ST_KNN_SLOTS == 8
                        u, vertLocalMask, myRv,
#else
                        myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ, myLoc, creaseH,
#endif
                        meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H
                    );
                    __syncwarp();
                    head = 0u; tail = MS_CAND_CAP;
                    sgMaxWorstH = __float2half_ru(msWarpMaxNonNeg(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f);
                }
                if (nZ > 0u) {
                    if (hitZero) sWork[sgId][head + static_cast<uint32_t>(__popc(zMask & laneMaskLt))] = m;
                    head += nZ;
                }
                if (nF > 0u) {
                    if (hitFar) sWork[sgId][tail - 1u - static_cast<uint32_t>(__popc(fMask & laneMaskLt))] = m;
                    tail -= nF;
                }
            }
        }
    }
    if (head > 0u || tail < MS_CAND_CAP) {
        __syncwarp();
        msFlushCandList(
            sWork[sgId], head, tail, active, isVirt, myU0, myU1, myP,
#if FCD_ST_KNN_SLOTS == 8
            u, vertLocalMask, myRv,
#else
            myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ, myLoc, creaseH,
#endif
            meshletBoxes32, triBoxes, meshletFaceReordVerts, pos4, reordVertAdj8, top, worstD2H
        );
    }

    uint32_t origV = 0u;
    if (active) {
#if FCD_ST_KNN_SLOTS == 8
        bool needTag = false;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) needTag |= top.distance(k) < MS_CREASE_R2;
        if (!top.filter.external && needTag) {
            const MeshletDirectNeighbors adj0 = msLoadAdj8(reordVertAdj8, myU0);
            for (uint32_t k = 0u; k < 8u; ++k) {
                msTagLocalSlot(top.id(k), top.distance(k), maxSlot, isVirt, myU1, adj0,
                               meshletFaceReordVerts, reordVertAdj8);
            }
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv * 2u] = top.packed4(0u);
        vtTop4Out[myRv * 2u + 1u] = top.packed4(4u);
#else
        if (!top.filter.external && (top.d0 < MS_CREASE_R2 || top.d1 < MS_CREASE_R2 || top.d2 < MS_CREASE_R2 || top.d3 < MS_CREASE_R2)) {
            const MeshletDirectNeighbors adj0 = msLoadAdj8(reordVertAdj8, myU0);
            msTagLocalSlot(top.b0, top.d0, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b1, top.d1, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b2, top.d2, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
            msTagLocalSlot(top.b3, top.d3, maxSlot, isVirt, myU1, adj0, meshletFaceReordVerts, reordVertAdj8);
        }
        msPromoteDiverseSlot0(top, r2);
        vtTop4Out[myRv] = make_uint4(top.b0, top.b1, top.b2, top.b3);
#endif
        if (!isVirt) origV = __ldg(reordToOrigV + myRv);
    } else if (slotActive) {
        vtTop4Out[myRv * MS_CAND_STRIDE4] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
        vtTop4Out[myRv * 2u + 1u] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#endif
    }

    msEmitVtTop4(active && !isVirt, origV, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// Kernel 4: Local-Propagation Reuse VT (clean CFL steps only)
// ============================================================================
template<typename Index4>
__device__ __forceinline__ void msReverifyOwnFace(
    uint32_t packedSlot, uint32_t u0, uint32_t u1, bool isVirt, float3 myP,
    uint32_t maxSlot, uint32_t faceCount,
    const Index4* __restrict__ meshletFaceReordVerts, const float4* __restrict__ pos4,
    Top4& top
) {
    if (packedSlot == MS_INVALID_ID) return;
    const uint32_t slot = packedSlot & MS_ID_MASK;
    if (slot >= maxSlot || msTop4Contains(top, slot)) return;
    const float thresh = ((packedSlot & MS_LOCAL_BIT) != 0u) ? fminf(top.worst, MS_CREASE_R2) : top.worst;
    const auto fv = __ldg(meshletFaceReordVerts + slot);
    if (fv.w >= faceCount) return;
    const uint32_t ra = fv.x, rb = fv.y, rc = fv.z;
    if (!top.filter.accepts(u0, ra) || (!top.filter.external && (u0 == ra || u0 == rb || u0 == rc))) return;
    if (!top.filter.external && isVirt && (u1 == ra || u1 == rb || u1 == rc)) return;
    const float4 pa4 = __ldg(pos4 + ra), pb4 = __ldg(pos4 + rb), pc4 = __ldg(pos4 + rc);
    const float td2 = fcd_tri_dist_sq_bounded_branchless(
        make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
        make_float3(pc4.x, pc4.y, pc4.z), myP, thresh
    );
    if (td2 < thresh) msTop4Insert(top, packedSlot, td2);
}

// Test the vertex's 1-ring crease faces (fcd_core.h: reord_vert_crease8), stored as 8 columns of
// vertexCount slots. Hits keep MS_LOCAL_BIT so later steps hold them to the crease radius.
template<typename Index4>
__device__ __forceinline__ void msProbeVertCreases(
    uint32_t rv, float3 myP, uint32_t maxSlot, uint32_t vertexCount, uint32_t faceCount,
    const uint32_t* __restrict__ reordVertCrease8,
    const Index4* __restrict__ meshletFaceReordVerts, const float4* __restrict__ pos4,
    Top4& top
) {
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float lim = fminf(top.worst, MS_CREASE_R2);
        if (lim <= 0.0f) break;
        const uint32_t slot = __ldg(reordVertCrease8 + static_cast<size_t>(j) * vertexCount + rv);
        if (slot >= maxSlot) break;
        if (msTop4Contains(top, slot)) continue;
        const auto fv = __ldg(meshletFaceReordVerts + slot);
        if (fv.w >= faceCount || fv.x == rv || fv.y == rv || fv.z == rv) continue;
        if (!top.filter.accepts(rv, fv.x)) continue;
        const float4 pa4 = __ldg(pos4 + fv.x), pb4 = __ldg(pos4 + fv.y), pc4 = __ldg(pos4 + fv.z);
        const float3 pa = make_float3(pa4.x, pa4.y, pa4.z);
        const float3 pb = make_float3(pb4.x, pb4.y, pb4.z);
        const float3 pc = make_float3(pc4.x, pc4.y, pc4.z);
        if (fcd_point_box_dist_sq(myP, f3_min(pa, f3_min(pb, pc)), f3_max(pa, f3_max(pb, pc))) >= lim) continue;
        const float d2 = fcd_tri_dist_sq_bounded_branchless(pa, pb, pc, myP, lim);
        if (d2 < lim) msTop4Insert(top, slot | MS_LOCAL_BIT, d2);
    }
}

// HIGH_RECALL selects regular high recall. The spatial preset uses the standard variant.
template<bool HAS_VIRTUAL, bool HIGH_RECALL, typename Index4, typename Ring>
__global__ void ms_reuse_vt_kernel(
    MeshletParams u,
    const float4* __restrict__ pos4,
    const uint32_t* __restrict__ reordToOrigV,
    const Ring* __restrict__ reordVertAdj8,
    const uint4* __restrict__ vtTop4In,
    uint4* __restrict__ vtTop4Out,
    const Index4* __restrict__ meshletFaceReordVerts,
    const uint4* __restrict__ faceAdj4,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    uint32_t* __restrict__ doDiscFlag,
    const uint4* __restrict__ virtSampleInfo,
    const uint32_t* __restrict__ reordVertCrease8
) {
    if (doDiscFlag[u.flagSlot] != 0u) return;

    const uint32_t rv = blockIdx.x * blockDim.x + threadIdx.x;
    if (rv == 0u) doDiscFlag[5] = doDiscFlag[5] + 1u;
    if (u.vertexCount == 0u || u.totalQueryCount == 0u) return;
    const uint32_t maxSlot = u.meshletCount * 32u;
    const bool active = (rv < u.totalQueryCount);
    const bool isVirt = HAS_VIRTUAL && (rv >= u.vertexCount);
    const uint4 own = active ? __ldg(vtTop4In + rv * MS_CAND_STRIDE4) : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    const uint32_t own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t simdN1 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 1);
    const uint32_t simdN2 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 2);
    const uint32_t simdN4 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 4);

    Top4 top = msInitTop4(u.queryRadiusSq);
#ifdef FCD_SPLIT
    top.filter = u.filter;
#endif
    bool doEmit = false;
    uint32_t origV = 0u;

    if (active) {
        uint32_t u0 = rv, u1 = rv, wingSv = MS_INVALID_ID, startK = 0u;
        MeshletDirectNeighbors myAdj;
        bool adjLoaded = false;
        bool hasSeed = (own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN4 < maxSlot);
        if (!isVirt) {
            myAdj = msLoadAdj8(reordVertAdj8, rv);
            adjLoaded = true;
            if (!hasSeed) {
                for (uint32_t tk = 0u; tk < 8u; ++tk) {
                    const uint32_t nb = msSeedNeighbor(myAdj, tk, reordVertAdj8);
                    if (nb >= u.vertexCount) break;
                    if ((__ldg(vtTop4In + nb * MS_CAND_STRIDE4).x & MS_ID_MASK) < maxSlot) { hasSeed = true; startK = 2u + tk; break; }
                }
            }
        } else {
            const uint4 vs = __ldg(virtSampleInfo + (rv - u.vertexCount));
            u0 = min(vs.x, u.vertexCount - 1u);
            u1 = min(vs.y, u.vertexCount - 1u);
            wingSv = vs.w;
            if (!hasSeed) {
                hasSeed = (simdN2 < maxSlot) ||
                          ((__ldg(vtTop4In + u0 * MS_CAND_STRIDE4).x & MS_ID_MASK) < maxSlot) ||
                          ((__ldg(vtTop4In + u1 * MS_CAND_STRIDE4).x & MS_ID_MASK) < maxSlot) ||
                          (wingSv < u.totalQueryCount && (__ldg(vtTop4In + wingSv * MS_CAND_STRIDE4).x & MS_ID_MASK) < maxSlot);
            }
        }

        // Warm queries can recover a missed crease even at zero budget. Only cold queries
        // require relative motion since the last VT discovery.
        bool hasCrease = false;
        if constexpr (HIGH_RECALL) {
            if (!isVirt && !top.filter.external && (hasSeed || __uint_as_float(doDiscFlag[MS_BUDGET_WORD]) > 0.0f)) {
                hasCrease = __ldg(reordVertCrease8 + rv) < maxSlot;
            }
        }

        if (!hasSeed && !hasCrease) {
            vtTop4Out[rv * MS_CAND_STRIDE4] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
            vtTop4Out[rv * 2u + 1u] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#endif
        } else {
            const float4 myP4 = __ldg(pos4 + rv);
            const float3 myP = make_float3(myP4.x, myP4.y, myP4.z);

            if (own0Id < maxSlot) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    msReverifyOwnFace(msLane4(own, k), u0, u1, isVirt, myP, maxSlot, u.faceCount,
                                      meshletFaceReordVerts, pos4, top);
                }
#if FCD_ST_KNN_SLOTS == 8
                const uint4 ownHi = __ldg(vtTop4In + rv * 2u + 1u);
                if (ownHi.x != MS_INVALID_ID || ownHi.y != MS_INVALID_ID || ownHi.z != MS_INVALID_ID || ownHi.w != MS_INVALID_ID) {
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        msReverifyOwnFace(msLane4(ownHi, k), u0, u1, isVirt, myP, maxSlot, u.faceCount,
                                          meshletFaceReordVerts, pos4, top);
                    }
                }
#endif
            }

            uint32_t lastNs = MS_INVALID_ID, lastNs2 = MS_INVALID_ID;
            // High recall reads all four leading slots of both endpoints of a virtual sample.
            const uint32_t kLim = !hasSeed ? 0u : (isVirt ? (HIGH_RECALL ? 12u : 8u) : 10u);
            for (uint32_t k = startK; k < kLim && top.worst > 0.0f; ++k) {
                uint32_t ns = MS_INVALID_ID;
                if (!isVirt) {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN4;
                    else {
                        const uint32_t tk = k - 2u;
                        const uint32_t nb = msSeedNeighbor(myAdj, tk, reordVertAdj8);
                        if (nb >= u.vertexCount) break;
                        ns = __ldg(vtTop4In + nb * MS_CAND_STRIDE4).x & MS_ID_MASK;
                    }
                } else {
                    if (k == 0u) ns = simdN1;
                    else if (k == 1u) ns = simdN2;
                    else if (k == 2u) ns = simdN4;
                    else if (HIGH_RECALL && k < 11u) {
                        const uint32_t i = k - 3u;  // u0.x, u1.x, u0.y, u1.y, ...
                        const uint4* row = vtTop4In + ((i & 1u) ? u1 : u0) * MS_CAND_STRIDE4;
                        ns = __ldg(reinterpret_cast<const uint32_t*>(row) + (i >> 1u)) & MS_ID_MASK;
                    }
                    else if (k == 3u) ns = __ldg(vtTop4In + u0 * MS_CAND_STRIDE4).x & MS_ID_MASK;
                    else if (k == 4u) ns = __ldg(vtTop4In + u0 * MS_CAND_STRIDE4).y & MS_ID_MASK;
                    else if (k == 5u) ns = __ldg(vtTop4In + u1 * MS_CAND_STRIDE4).x & MS_ID_MASK;
                    else if (k == 6u) ns = __ldg(vtTop4In + u1 * MS_CAND_STRIDE4).y & MS_ID_MASK;
                    else ns = (wingSv < u.totalQueryCount) ? (__ldg(vtTop4In + wingSv * MS_CAND_STRIDE4).x & MS_ID_MASK) : MS_INVALID_ID;
                }
                if (ns < maxSlot && ns != lastNs && ns != lastNs2) {
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 ns, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    lastNs2 = lastNs;
                    lastNs = ns;
                }
            }
            // Before the survivors are fixed, so that crease hits also expand to their neighbors.
            if constexpr (HIGH_RECALL) {
                if (hasCrease) {
                    msProbeVertCreases(rv, myP, maxSlot, u.vertexCount, u.faceCount,
                                       reordVertCrease8, meshletFaceReordVerts, pos4, top);
                }
            }

#if FCD_ST_KNN_SLOTS == 8
            msTop4PromoteTop4(top);
            const uint4 surv = top.raw4();
            uint4 survHi = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
            if (surv.w < maxSlot) {
                const auto nlSlot = [&](uint32_t k) -> uint32_t {
                    const uint32_t packed = top.id(k);
                    return (packed != MS_INVALID_ID && (packed & MS_LOCAL_BIT) == 0u) ? (packed & MS_ID_MASK) : MS_INVALID_ID;
                };
                survHi = make_uint4(nlSlot(4u), nlSlot(5u), nlSlot(6u), nlSlot(7u));
            }
#else
            msTop4PromoteBest(top);
            const uint4 surv = make_uint4(
                (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
                (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
            );
#endif
            for (uint32_t j = 0u; j < 4u && top.worst > 0.0f; ++j) {
                const uint32_t s = msLane4(surv, j);
                if (s >= maxSlot) continue;
                const uint4 fa = __ldg(faceAdj4 + s);
                const uint32_t mLim = (j == 0u) ? 4u : 3u;
                for (uint32_t m = 0u; m < mLim; ++m) {
                    const uint32_t nf = msLane4(fa, m);
                    if (nf >= maxSlot) break;
                    msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                 nf, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                }
            }
#if FCD_ST_KNN_SLOTS == 8
            if (surv.w < maxSlot && top.worst > 0.0f) {
                for (uint32_t j = 0u; j < 4u && top.worst > 0.0f; ++j) {
                    const uint32_t s = msLane4(survHi, j);
                    if (s >= maxSlot) continue;
                    const uint4 fa = __ldg(faceAdj4 + s);
                    for (uint32_t m = 0u; m < 3u; ++m) {
                        const uint32_t nf = msLane4(fa, m);
                        if (nf >= maxSlot) break;
                        msTestVtFace(isVirt, true, u0, u1, myP, adjLoaded, myAdj, reordVertAdj8,
                                     nf, maxSlot, u.faceCount, meshletFaceReordVerts, pos4, top);
                    }
                }
            }
#endif

            msPromoteDiverseSlot0(top, u.queryRadiusSq);
#if FCD_ST_KNN_SLOTS == 8
            vtTop4Out[rv * 2u] = top.packed4(0u);
            vtTop4Out[rv * 2u + 1u] = top.packed4(4u);
#else
            vtTop4Out[rv * MS_CAND_STRIDE4] = make_uint4(top.b0, top.b1, top.b2, top.b3);
#endif
            if (!isVirt) { origV = __ldg(reordToOrigV + rv); doEmit = true; }
        }
    }

    msEmitVtTop4(doEmit, origV, maxSlot, u.faceCount, u.maxVtPairs,
                 top, meshletFaceReordVerts, pairCounts, vtPairV, vtPairF);
}

// ============================================================================
// EE Discovery & Reuse Helpers
// ============================================================================
using meshlet_detail::msEncodeHint;
using meshlet_detail::msDecodeHint;

// Every preset resolves reverse hints that meet in one slot with an unsigned atomicMin: standard reuse
// by rotating priority (stableHints), spatial by reordered edge ID, regular high recall by original ID.
struct QueryEdge {
    uint32_t re, origE, u0, u1, step;
    bool stableHints;
    bool spatial;
    float3 p0, d1, loP, hiP;
    float aLenSq, invA;
};

__device__ __forceinline__ QueryEdge msLoadQueryEdge(
    uint32_t re, uint32_t origE, uint32_t u0, uint32_t u1, const float4* __restrict__ pos4,
    uint32_t step, bool stableHints, bool spatial = false
) {
    const float4 p04 = __ldg(pos4 + u0), p14 = __ldg(pos4 + u1);
    const float3 p0 = make_float3(p04.x, p04.y, p04.z);
    const float3 p1 = make_float3(p14.x, p14.y, p14.z);
    const float3 d1 = f3_sub(p1, p0);
    const float aLenSq = f3_dot(d1, d1);
    return { re, origE, u0, u1, step, stableHints, spatial, p0, d1, f3_min(p0, p1), f3_max(p0, p1),
             aLenSq, fcd_edge_inv_len_sq(aLenSq) };
}

__device__ __forceinline__ float msPointSegSq(float3 p, float3 a, float3 b) {
    const float3 e = f3_sub(b, a), pa = f3_sub(p, a), pb = f3_sub(p, b);
    if (f3_dot(e, pa) <= 0.0f) return f3_dot(pa, pa);
    if (f3_dot(e, pb) >= 0.0f) return f3_dot(pb, pb);
    const float3 area = f3_cross(e, pa);
    return f3_dot(area, area) / f3_dot(e, e);
}

__device__ __forceinline__ float msNearEdgeDistSq(float3 a, float3 b, float3 c, float3 d) {
    float3 u = f3_sub(b, a), v = f3_sub(d, c), gap = f3_sub(c, a);
    float3 normal = f3_cross(u, v);
    float denom = f3_dot(normal, normal);
    if (f3_dot(f3_cross(gap, v), normal) > 0.5f * denom) { const float3 tmp = a; a = b; b = tmp; }
    if (f3_dot(f3_cross(gap, u), normal) > 0.5f * denom) { const float3 tmp = c; c = d; d = tmp; }
    u = f3_sub(b, a); v = f3_sub(d, c); gap = f3_sub(c, a);
    normal = f3_cross(u, v); denom = f3_dot(normal, normal);
    const float s = f3_dot(f3_cross(gap, v), normal), t = f3_dot(f3_cross(gap, u), normal);
    if (denom > 1.0e-12f * f3_dot(u, u) * f3_dot(v, v) &&
        s >= 0.0f && s <= denom && t >= 0.0f && t <= denom) {
        const float height = f3_dot(gap, normal);
        return height * height / denom;
    }
    return fminf(fminf(msPointSegSq(a, c, d), msPointSegSq(b, c, d)),
                 fminf(msPointSegSq(c, a, b), msPointSegSq(d, a, b)));
}

__device__ __forceinline__ float msRankDistSq(const QueryEdge& qe, const float4* __restrict__ pos4,
                                                float3 q0, float3 q1) {
    const float3 d2 = f3_sub(q1, q0);
    const float gap = fcd_edge_dist_sq_branchless(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, d2);
    if (qe.spatial && gap <= 1.0e-5f * fmaxf(qe.aLenSq, f3_dot(d2, d2))) {
        const float4 p1 = __ldg(pos4 + qe.u1);
        return msNearEdgeDistSq(qe.p0, make_float3(p1.x, p1.y, p1.z), q0, q1);
    }
    return gap;
}

__device__ __forceinline__ uint4 msConsumeRev(
    uint32_t readRev, uint32_t re, uint4* __restrict__ eeRevIn,
    bool& hasRev, uint32_t step, bool stableHints
) {
    if (readRev == 0u) {
        hasRev = false;
        return make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    }
    const uint4 rev = eeRevIn[re];
    hasRev = (rev.x != MS_INVALID_ID) || (rev.y != MS_INVALID_ID) || (rev.z != MS_INVALID_ID) || (rev.w != MS_INVALID_ID);
    if (hasRev) eeRevIn[re] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    if (!stableHints) return rev;
    // The opposite parity buffer contains hints written in the preceding step.
    return make_uint4(msDecodeHint(rev.x, step - 1u), msDecodeHint(rev.y, step - 1u),
                      msDecodeHint(rev.z, step - 1u), msDecodeHint(rev.w, step - 1u));
}

// Regular high recall stores original edge IDs in its reverse hints.
__device__ __forceinline__ uint4 msOrigToReordEdges(
    uint4 ids, uint32_t edgeCount, const uint32_t* __restrict__ origToReordE
) {
    const auto map = [&](uint32_t id) { return (id < edgeCount) ? __ldg(origToReordE + id) : MS_INVALID_ID; };
    return make_uint4(map(ids.x), map(ids.y), map(ids.z), map(ids.w));
}

__device__ __forceinline__ bool msHasVirtSeed(
    uint32_t vCnt, uint32_t vBase, uint32_t totalQueryCount, uint32_t maxSlot, const uint4* __restrict__ vtTop4Slot
) {
    const uint32_t lim = min(vCnt, 32u);
    for (uint32_t vi = 0u; vi < lim; ++vi) {
        const uint32_t sv = vBase + vi;
        if (sv < totalQueryCount && (__ldg(vtTop4Slot + sv * MS_CAND_STRIDE4).x & MS_ID_MASK) < maxSlot) return true;
    }
    return false;
}

template<typename Edge>
__device__ __forceinline__ void msReverifyOwnEdges(
    uint4 own, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const Edge* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4, Top4& top
) {
    if (own.x == MS_INVALID_ID) return;
    MS_EE_UNROLL
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t packed = msLane4(own, k);
        if (packed == MS_INVALID_ID) continue;
        const uint32_t oe = packed & MS_ID_MASK;
        if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) continue;
        const float thresh = ((packed & MS_LOCAL_BIT) != 0u) ? fminf(top.worst, MS_CREASE_R2) : top.worst;
        const uint4 oInfo = msEdgeInfo(__ldg(reordEdgeInfo + oe));
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        if (!top.filter.accepts(qe.u0, oInfo.x)) continue;
        const float4 q04 = __ldg(pos4 + oInfo.x), q14 = __ldg(pos4 + oInfo.y);
        const float3 q0 = make_float3(q04.x, q04.y, q04.z);
        const float3 q1 = make_float3(q14.x, q14.y, q14.z);
        if (qe.spatial && (f3_non_finite(q0) || f3_non_finite(q1))) continue;
        const float dist2 = msRankDistSq(qe, pos4, q0, q1);
#ifdef FCD_EE_REDIRECT
        if (FCD_EE_REDIRECT(qe.origE, oInfo.z, dist2)) continue;
#endif
        if (dist2 < thresh) msTop4Insert(top, packed, dist2);
    }
}

__device__ __forceinline__ void msStorePriority(uint32_t* p, uint32_t val) {
    // No thread consumes the old priority. Request the unsigned atomic
    // reduction directly so ptxas avoids loop yield paths on sm_75.
    // The next reader runs only after this kernel has completed.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.gpu.global.min.u32 [%0], %1;"
                 :: "l"(__cvta_generic_to_global(p)), "r"(val) : "memory");
#else
    atomicMin(p, val);
#endif
}

template<bool BOUND_CHECKED = false, typename Ring, typename Edge>
__device__ __forceinline__ void msTestEeCand(
    const QueryEdge& qe, uint32_t oe, uint32_t edgeCount, uint32_t vertexCount,
    float revGateSq, uint32_t revSlot, bool doRevScatter,
    const Edge* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const Ring* __restrict__ reordVertAdj8, uint32_t* __restrict__ eeRevOut,
    Top4& top
) {
    if (oe >= edgeCount || oe == qe.re || msTop4Contains(top, oe)) return;
    if (!doRevScatter && top.worst == 0.0f) return;
    const uint4 oInfo = msEdgeInfo(__ldg(reordEdgeInfo + oe));
    const bool isHi = (oInfo.z > qe.origE);
    if (!EE_BOTH_SIDES && !isHi && !doRevScatter) return;
    const uint32_t v0 = oInfo.x, v1 = oInfo.y;
    if (!top.filter.accepts(qe.u0, v0)) return;
    if (!top.filter.external && (qe.u0 == v0 || qe.u0 == v1 || qe.u1 == v0 || qe.u1 == v1)) return;

    const float4 q04 = __ldg(pos4 + v0), q14 = __ldg(pos4 + v1);
    const float3 q0 = make_float3(q04.x, q04.y, q04.z);
    const float3 q1 = make_float3(q14.x, q14.y, q14.z);
    if (qe.spatial && (f3_non_finite(q0) || f3_non_finite(q1))) return;
    // Direct spatial discovery has already tested the refitted edge AABB.
    // Other callers still need this bound, including reverse-hint scatter.
    float gap2 = 0.0f;
    if constexpr (!BOUND_CHECKED) {
        gap2 = fcd_box_dist_sq(qe.loP, qe.hiP, f3_min(q0, q1), f3_max(q0, q1));
    }
    if (!isHi) {
        if constexpr (!BOUND_CHECKED) {
            if (doRevScatter && gap2 < revGateSq && eeRevOut) {
                if (qe.stableHints) {
                    msStorePriority(eeRevOut + oe * 4u + (revSlot & 3u), msEncodeHint(qe.re, qe.step));
                } else {
                    msStorePriority(eeRevOut + oe * 4u + (revSlot & 3u), qe.spatial ? qe.re : qe.origE);
                }
            }
        }
        if constexpr (!EE_BOTH_SIDES) return;
    }
    if constexpr (!BOUND_CHECKED) {
        if (gap2 >= top.worst && (!qe.spatial || gap2 > top.worst * 1.005f + 1.0e-6f)) return;
    }

    const float dist2 = msRankDistSq(qe, pos4, q0, q1);
    if (dist2 >= top.worst) return;

    const MeshletDirectNeighbors a0 = msLoadAdj8(reordVertAdj8, qe.u0);
    bool isLoc = !top.filter.external && (msIsDirectNeighbor(v0, a0, reordVertAdj8) ||
                                          msIsDirectNeighbor(v1, a0, reordVertAdj8));
    if (!top.filter.external && !isLoc) {
        const MeshletDirectNeighbors a1 = msLoadAdj8(reordVertAdj8, qe.u1);
        isLoc = msIsDirectNeighbor(v0, a1, reordVertAdj8) || msIsDirectNeighbor(v1, a1, reordVertAdj8);
    }
    if (isLoc && dist2 >= MS_CREASE_R2) return;
#ifdef FCD_EE_REDIRECT
    if (FCD_EE_REDIRECT(qe.origE, oInfo.z, dist2)) return;
#endif
    msTop4Insert(top, oe | (isLoc ? MS_LOCAL_BIT : 0u), dist2);
}

template<typename Ring, typename Edge>
__device__ __forceinline__ void msTestEeQuad(
    uint4 q, uint32_t count, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    float revGateSq, uint32_t revSlot, bool doRevScatter,
    const Edge* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const Ring* __restrict__ reordVertAdj8, uint32_t* __restrict__ eeRevOut,
    Top4& top
) {
    MS_EE_UNROLL
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (k < count) {
            msTestEeCand(qe, msLane4(q, k), edgeCount, vertexCount, revGateSq, revSlot + k, doRevScatter,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
    }
}

template<typename Edge>
__device__ __forceinline__ void msTestEeCreaseQuad(
    uint4 q, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const Edge* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4, Top4& top
) {
    if (top.filter.external) return;
    float thresh = fminf(top.worst, MS_CREASE_R2);
    if (thresh <= 0.0f) return;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t oe = msLane4(q, k);
        if (oe >= edgeCount) break;
        if (oe == qe.re || msTop4Contains(top, oe)) continue;
        const uint4 oInfo = msEdgeInfo(__ldg(reordEdgeInfo + oe));
        if (oInfo.x >= vertexCount || oInfo.y >= vertexCount) continue;
        if (!top.filter.accepts(qe.u0, oInfo.x)) continue;
        if (oInfo.x == qe.u0 || oInfo.x == qe.u1 || oInfo.y == qe.u0 || oInfo.y == qe.u1) continue;
        const float4 q04 = __ldg(pos4 + oInfo.x), q14 = __ldg(pos4 + oInfo.y);
        const float3 q0 = make_float3(q04.x, q04.y, q04.z);
        const float3 q1 = make_float3(q14.x, q14.y, q14.z);
        if (fcd_box_dist_sq(qe.loP, qe.hiP, f3_min(q0, q1), f3_max(q0, q1)) >= thresh) continue;
        const float dist2 = fcd_edge_dist_sq_branchless(qe.p0, qe.d1, qe.aLenSq, qe.invA, q0, f3_sub(q1, q0));
        if (dist2 < thresh) {
#ifdef FCD_EE_REDIRECT
            if (FCD_EE_REDIRECT(qe.origE, oInfo.z, dist2)) continue;
#endif
            msTop4Insert(top, oe | MS_LOCAL_BIT, dist2);
            thresh = fminf(top.worst, MS_CREASE_R2);
        }
    }
}

template<uint32_t COUNT, bool USE_EXTRA, typename Ring, typename Edge>
__device__ __forceinline__ void msPullEdgeNeighbors(
    uint32_t re, uint32_t stepIdx, const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const uint4* __restrict__ reordEdgeAdj4, const uint4* __restrict__ reordEdgeAdjExtra4,
    const uint4* __restrict__ eeTop4In, const Edge* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const Ring* __restrict__ reordVertAdj8, Top4& top
) {
    const uint32_t secSlot = 1u + (stepIdx % 3u);
    const uint4 a0 = __ldg(reordEdgeAdj4 + re);
    const uint4 a1 = (USE_EXTRA && ((stepIdx & 1u) != 0u || COUNT > 4u))
        ? __ldg(reordEdgeAdjExtra4 + re)
        : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    const uint32_t rot = ((stepIdx >> 1u) & 1u) << 1u;
    uint32_t lastCand = MS_INVALID_ID;
    MS_EE_UNROLL
    for (uint32_t k = 0u; k < COUNT; ++k) {
        if (top.worst == 0.0f) break;
        uint32_t ne;
        if constexpr (!USE_EXTRA) {
            ne = msLane4(a0, k);
        } else if constexpr (COUNT == 4u) {
            if ((stepIdx & 1u) == 0u) {
                ne = msLane4(a0, k);
            } else if (k < 2u) {
                ne = msLane4(a0, rot + k);
            } else {
                const uint32_t cand = msLane4(a1, (rot + (k - 2u)) & 3u);
                ne = (cand < edgeCount) ? cand : msLane4(a0, (rot ^ 2u) + (k - 2u));
            }
        } else {
            ne = (k < 4u) ? msLane4(a0, k) : msLane4(a1, (((stepIdx & 1u) << 1u) + (k - 4u)) & 3u);
        }
        if (ne >= edgeCount) continue;
        const uint4 nOwn = __ldg(eeTop4In + ne * MS_CAND_STRIDE4);
        if (nOwn.x == MS_INVALID_ID) continue;
        const uint32_t c0 = nOwn.x & MS_ID_MASK;
        if (c0 != lastCand) {
            msTestEeCand(qe, c0, edgeCount, vertexCount, 0.0f, 0u, false,
                         reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
            lastCand = c0;
        }
        uint32_t rawSec = msLane4(nOwn, secSlot);
        if (rawSec == MS_INVALID_ID) rawSec = nOwn.y;
        if (rawSec != MS_INVALID_ID) {
            const uint32_t c1 = rawSec & MS_ID_MASK;
            if (c1 != lastCand) {
                msTestEeCand(qe, c1, edgeCount, vertexCount, 0.0f, 0u, false,
                             reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                lastCand = c1;
            }
        }
    }
}

template<typename Ring, typename Edge>
__device__ __forceinline__ void msExpandEdgeWings(
    uint32_t wingLim, uint32_t stepIdx, float revGateSq, uint32_t revSlot, bool expandSec, bool scatP0, bool scatAll,
    const QueryEdge& qe, uint32_t edgeCount, uint32_t vertexCount,
    const uint4* __restrict__ reordEdgeAdj4, const uint4* __restrict__ reordEdgeAdjExtra4,
    const Edge* __restrict__ reordEdgeInfo, const float4* __restrict__ pos4,
    const Ring* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ eeRevOut, Top4& top
) {
#if FCD_ST_KNN_SLOTS == 8
    const uint4 pids = top.raw4();
#else
    const uint4 pids = make_uint4(
        (top.b0 != MS_INVALID_ID) ? (top.b0 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b1 != MS_INVALID_ID) ? (top.b1 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b2 != MS_INVALID_ID) ? (top.b2 & MS_ID_MASK) : MS_INVALID_ID,
        (top.b3 != MS_INVALID_ID) ? (top.b3 & MS_ID_MASK) : MS_INVALID_ID
    );
#endif
    if (wingLim == 2u) {
        const uint32_t rot = 1u + (stepIdx % 3u);
        const uint32_t p0 = pids.x;
        uint32_t p1 = msLane4(pids, rot);
        if (p1 >= edgeCount) p1 = pids.y;
        if (p0 < edgeCount) {
            msTestEeQuad(__ldg(reordEdgeAdj4 + p0), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot, scatP0,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            if (expandSec) {
                const uint4 s0 = __ldg(reordEdgeAdjExtra4 + p0);
                const uint32_t off = (stepIdx & 1u) << 1u;
                msTestEeCand(qe, msLane4(s0, off), edgeCount, vertexCount, revGateSq, revSlot + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                msTestEeCand(qe, msLane4(s0, off + 1u), edgeCount, vertexCount, revGateSq, revSlot + 3u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
        if (p1 < edgeCount && p1 != p0) {
            msTestEeQuad(__ldg(reordEdgeAdj4 + p1), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + 1u, scatAll,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
        }
        return;
    }
    for (uint32_t pi = 0u; pi < wingLim; ++pi) {
        const uint32_t pid = msLane4(pids, pi);
        if (pid < edgeCount) {
            const bool doScat = (pi == 0u) ? scatP0 : scatAll;
            msTestEeQuad(__ldg(reordEdgeAdj4 + pid), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi, doScat,
                         reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            if (expandSec) {
                msTestEeQuad(__ldg(reordEdgeAdjExtra4 + pid), 4u, qe, edgeCount, vertexCount, revGateSq, revSlot + pi + 2u, scatAll,
                             reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
            }
        }
    }
}

template<typename Edge>
__device__ __forceinline__ void msEmitEeTop4(
    bool doEmit, uint32_t origE, uint32_t maxEePairs, const Top4& top,
    const Edge* __restrict__ reordEdgeInfo, uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0, uint32_t* __restrict__ eePair1
) {
#if FCD_ST_KNN_SLOTS == 8
    uint4 lo = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    uint4 hi = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    uint32_t cnt = 0u;
    if (doEmit) {
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t id = top.rawId(k);
            if (id != MS_INVALID_ID) {
                const uint32_t o = msEdgeInfo(__ldg(reordEdgeInfo + id)).z;
                if (EE_BOTH_SIDES || o > origE) {
                    if      (cnt == 0u) lo.x = o;
                    else if (cnt == 1u) lo.y = o;
                    else if (cnt == 2u) lo.z = o;
                    else if (cnt == 3u) lo.w = o;
                    else if (cnt == 4u) hi.x = o;
                    else if (cnt == 5u) hi.y = o;
                    else if (cnt == 6u) hi.z = o;
                    else                hi.w = o;
                    ++cnt;
                }
            }
        }
    }
    msEmitWarpPairs8(cnt, origE, lo, hi, maxEePairs, pairCounts + 1, eePair0, eePair1);
#else
    uint32_t eB0 = MS_INVALID_ID, eB1 = MS_INVALID_ID, eB2 = MS_INVALID_ID, eB3 = MS_INVALID_ID, cnt = 0u;
    if (doEmit) {
        const uint32_t ids[4] = { top.b0, top.b1, top.b2, top.b3 };
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (ids[k] != MS_INVALID_ID) {
                const uint32_t o = msEdgeInfo(__ldg(reordEdgeInfo + (ids[k] & MS_ID_MASK))).z;
                if (EE_BOTH_SIDES || o > origE) {
                    if (cnt == 0u) eB0 = o; else if (cnt == 1u) eB1 = o; else if (cnt == 2u) eB2 = o; else eB3 = o;
                    ++cnt;
                }
            }
        }
    }
    msEmitWarpPairs(cnt, origE, eB0, origE, eB1, origE, eB2, origE, eB3, maxEePairs, pairCounts + 1, eePair0, eePair1);
#endif
}

// Optional direct EE hierarchy. Rest-midpoint ordering from fcd_core_meshlet_build
// keeps each 16-edge leaf and 256-edge block spatially coherent. Float bounds
// avoid FP16 overflow and need no frame conversion on the T4.
struct alignas(16) MsEdgeBound {
    float3 lo, hi;
    uint32_t maxId;
};

__device__ __forceinline__ MsEdgeBound msEmptyEdgeBound() {
    const float3 lo = make_float3(MS_FLT_MAX, MS_FLT_MAX, MS_FLT_MAX);
    const float3 hi = make_float3(-MS_FLT_MAX, -MS_FLT_MAX, -MS_FLT_MAX);
    return {lo, hi, 0u};
}

__device__ __forceinline__ MsEdgeBound msUnionEdgeBound(MsEdgeBound a, MsEdgeBound b) {
    return {f3_min(a.lo, b.lo), f3_max(a.hi, b.hi), max(a.maxId, b.maxId)};
}

template<typename Edge>
__global__ void ms_refit_edges_kernel(
    MeshletParams u, const float4* __restrict__ pos4, const Edge* __restrict__ edges,
    MsEdgeBound* __restrict__ edgeBoxes, MsEdgeBound* __restrict__ leaves,
    MsEdgeBound* __restrict__ blocks, const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    __shared__ MsEdgeBound scratch[256];
    __shared__ MsEdgeBound leafBounds[16];
    const uint32_t lid = threadIdx.x;
    const uint32_t re = blockIdx.x * 256u + lid;
    MsEdgeBound box = msEmptyEdgeBound();
    if (re < u.edgeCount) {
        const uint4 info = msEdgeInfo(__ldg(edges + re));
        const float4 a4 = __ldg(pos4 + info.x), b4 = __ldg(pos4 + info.y);
        const float3 a = make_float3(a4.x, a4.y, a4.z), b = make_float3(b4.x, b4.y, b4.z);
        if (!f3_non_finite(a) && !f3_non_finite(b)) {
            box = {f3_min(a, b), f3_max(a, b), info.z};
        }
    }
    scratch[lid] = box;
    edgeBoxes[re] = box; // allocation includes the padded tail
    __syncthreads();
    if (lid < 16u) {
        MsEdgeBound leaf = msEmptyEdgeBound();
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) leaf = msUnionEdgeBound(leaf, scratch[lid * 16u + j]);
        leaves[blockIdx.x * 16u + lid] = leaf;
        leafBounds[lid] = leaf;
    }
    __syncthreads();
    if (lid == 0u) {
        MsEdgeBound block = msEmptyEdgeBound();
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) block = msUnionEdgeBound(block, leafBounds[j]);
        blocks[blockIdx.x] = block;
    }
}

__device__ __forceinline__ bool msEdgeBoxNear(const MsEdgeBound* b, const QueryEdge& qe, float worst) {
    // Keep the 16-way mask scan branchless, including owner rejection.
    const MsEdgeBound box = *b;
    const float gap = fcd_box_dist_sq(qe.loP, qe.hiP, box.lo, box.hi);
    // In a two-sided build the higher-ID edge has its own K slots.
    return (EE_BOTH_SIDES || box.maxId > qe.origE) & (gap <= worst * 1.005f + 1.0e-6f);
}

__device__ __forceinline__ uint32_t msEdgeMask16(const MsEdgeBound* boxes, const QueryEdge& qe, float worst) {
    uint32_t mask = 0u;
    #pragma unroll 8
    for (uint32_t i = 0; i < 16; ++i) {
        if (msEdgeBoxNear(boxes + i, qe, worst)) mask |= 1u << i;
    }
    return mask;
}

template<typename Ring, typename Edge>
__global__ void ms_direct_ee_kernel(
    MeshletParams u, const float4* __restrict__ pos4,
    const Edge* __restrict__ edges, const Ring* __restrict__ adj,
    const MsEdgeBound* __restrict__ edgeBoxes, const MsEdgeBound* __restrict__ leaves,
    const MsEdgeBound* __restrict__ blocks, const uint4* __restrict__ prior,
    uint4* __restrict__ winners, uint4* __restrict__ revIn,
    uint32_t* __restrict__ pairCounts, uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1, const uint32_t* __restrict__ doDiscFlag
) {
    if (doDiscFlag[u.flagSlot] == 0u) return;
    const uint32_t re = blockIdx.x * blockDim.x + threadIdx.x;
    const bool inRange = re < u.edgeCount;
    Top4 top = msInitTop4(u.queryRadiusSq);
#ifdef FCD_SPLIT
    top.filter = u.filter;
#endif
    const uint32_t first = re & ~31u;
    if (first >= u.edgeCount) return;
    const uint4 info = msEdgeInfo(__ldg(edges + (inRange ? re : first)));
    const uint32_t origE = info.z;
    const QueryEdge qe = msLoadQueryEdge(re, origE, info.x, info.y, pos4, 0u, false, true);
    const float4 end4 = __ldg(pos4 + info.y);
    const bool active = inRange && !f3_non_finite(qe.p0) && !f3_non_finite(make_float3(end4.x, end4.y, end4.z));
    if (inRange) revIn[re] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    if (active) {
        const uint4 old = __ldg(prior + re * MS_CAND_STRIDE4);
        msReverifyOwnEdges(old, qe, u.edgeCount, u.vertexCount, edges, pos4, top);
#if FCD_ST_KNN_SLOTS == 8
        const uint4 oldHi = __ldg(prior + re * 2u + 1u);
        msReverifyOwnEdges(oldHi, qe, u.edgeCount, u.vertexCount, edges, pos4, top);
#endif
    }

    // Each warp covers exactly two aligned leaves. The refit padded the last
    // block with empty boxes, so all lanes can vote even on a partial warp.
    const MsEdgeBound group = msUnionEdgeBound(leaves[first >> 4], leaves[(first >> 4) + 1u]);
    const uint32_t blockCount = (u.edgeCount + 255u) >> 8u;
    for (uint32_t base = 0u; base < blockCount; base += 32u) {
        const uint32_t id = base + (re & 31u);
        bool live = false;
        if (id < blockCount) {
            const MsEdgeBound box = blocks[id];
            live = fcd_box_dist_sq(group.lo, group.hi, box.lo, box.hi) <= u.queryRadiusSq * 1.005f + 1.0e-6f;
        }
        uint32_t sharedMask = __ballot_sync(0xffffffffu, live);
        uint32_t pending = 0u;
        while (sharedMask) {
            const uint32_t bit = __ffs(sharedMask) - 1;
            sharedMask &= sharedMask - 1u;
            if (active && msEdgeBoxNear(blocks + base + bit, qe, top.worst)) pending |= 1u << bit;
        }
        while (pending) {
            const uint32_t block = base + __ffs(pending) - 1;
            pending &= pending - 1u;
            uint32_t leafMask = msEdgeMask16(leaves + block * 16u, qe, top.worst);
            while (leafMask) {
                const uint32_t leaf = block * 16u + __ffs(leafMask) - 1;
                leafMask &= leafMask - 1u;
                uint32_t hits = msEdgeMask16(edgeBoxes + leaf * 16u, qe, top.worst);
                while (hits) {
                    const uint32_t other = leaf * 16u + __ffs(hits) - 1;
                    hits &= hits - 1u;
                    msTestEeCand<true>(qe, other, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                       edges, pos4, adj, nullptr, top);
                }
            }
        }
    }
    if (inRange) {
#if FCD_ST_KNN_SLOTS == 8
        msTop4PromoteTop4(top);
        winners[re * 2u] = top.packed4(0u);
        winners[re * 2u + 1u] = top.packed4(4u);
#else
        msTop4PromoteBest(top);
        winners[re] = make_uint4(top.b0, top.b1, top.b2, top.b3);
#endif
    }
    // Every warp lane reaches the cooperative pair reservation, including padding.
    msEmitEeTop4(active, origE, u.maxEePairs, top, edges, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Kernel 5: Discovery EE (runs on discovery & CFL-triggered steps)
// ============================================================================
// HIGH_RECALL is regular high recall here. The spatial preset runs ms_direct_ee_kernel instead.
template<bool HIGH_RECALL, bool HAS_VIRTUAL, typename Ring, typename Edge>
__global__ void MS_EE_LB(Ring::more) ms_query_ee_kernel(
    MeshletParams u,
    const float4* __restrict__ pos4,
    const Edge* __restrict__ reordEdgeInfo,
    const uint4* __restrict__ vtTop4Slot,
    const uint4* __restrict__ meshletFaceReordEdges4,
    const Ring* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint4* __restrict__ eeTop4In,
    uint4* __restrict__ eeTop4Out,
    uint4* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut,
    const uint4* __restrict__ reordEdgeAdj4,
    const uint4* __restrict__ reordEdgeAdjExtra4,
    uint32_t* __restrict__ doDiscFlag,
    const uint4* __restrict__ reordEdgeHop4,
    const uint4* __restrict__ reordEdgeCrease4,
    const uint32_t* __restrict__ origToReordE
) {
    if (HIGH_RECALL ? (doDiscFlag[u.flagSlot] != MS_MODE_FULL) : (doDiscFlag[u.flagSlot] == 0u)) return;
    const uint32_t re = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t readRev = 1u;
    if constexpr (!HIGH_RECALL) {
        if (re == 0u) doDiscFlag[2u + (u.flagSlot ^ 1u)] = 1u;
        readRev = doDiscFlag[2u + u.flagSlot];
    }
    const uint32_t curStep = doDiscFlag[5] - 1u;

    Top4 top = msInitTop4(u.queryRadiusSq);
#ifdef FCD_SPLIT
    top.filter = u.filter;
#endif
    bool doEmit = false;
    uint32_t origE = 0u;

    if (re < u.edgeCount) {
        const uint4 eInfo = msEdgeInfo(__ldg(reordEdgeInfo + re));
        const uint32_t u0 = eInfo.x, u1 = eInfo.y, vCnt = HAS_VIRTUAL ? (eInfo.w & 0xFFu) : 0u;
        origE = eInfo.z;
        const uint32_t vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            const uint32_t maxSlot = u.meshletCount * 32u;
            // Defer full vt0/vt1 loads until the face loop to keep register pressure low on sm_75.
            const uint32_t vt0x = __ldg(&vtTop4Slot[u0 * MS_CAND_STRIDE4].x) & MS_ID_MASK;
            const uint32_t vt1x = __ldg(&vtTop4Slot[u1 * MS_CAND_STRIDE4].x) & MS_ID_MASK;
            const uint4 own = __ldg(eeTop4In + re * MS_CAND_STRIDE4);
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev, curStep, !HIGH_RECALL);
            const bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);

            if (vt0x >= maxSlot && vt1x >= maxSlot && own.x == MS_INVALID_ID && !hasRev && !hasVirt) {
                eeTop4Out[re * MS_CAND_STRIDE4] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
                eeTop4Out[re * 2u + 1u] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#endif
            } else {
                const QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4, curStep, !HIGH_RECALL);
                const float r2 = u.queryRadiusSq;
                const float revGateSq = HIGH_RECALL ? r2 : (r2 * MS_EE_REVGATE_SCALE_SQ);
                const uint32_t revSlot = (HIGH_RECALL ? (origE + curStep) : ((re * 2654435761u) + curStep)) & 3u;

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
#if FCD_ST_KNN_SLOTS == 8
                const uint4 ownHi = __ldg(eeTop4In + re * 2u + 1u);
                if (ownHi.x != MS_INVALID_ID || ownHi.y != MS_INVALID_ID || ownHi.z != MS_INVALID_ID || ownHi.w != MS_INVALID_ID) {
                    msReverifyOwnEdges(ownHi, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                }
#endif
                if constexpr (HIGH_RECALL) {
                    if (hasRev) rev = msOrigToReordEdges(rev, u.edgeCount, origToReordE);
                }
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                if constexpr (HIGH_RECALL) {
                    msPullEdgeNeighbors<6u, true>(re, curStep, qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, top);
                }

                const uint4 rawVt0 = __ldg(vtTop4Slot + u0 * MS_CAND_STRIDE4);
                const uint4 vt0 = make_uint4(rawVt0.x & MS_ID_MASK, rawVt0.y & MS_ID_MASK, rawVt0.z & MS_ID_MASK, rawVt0.w & MS_ID_MASK);
                const uint32_t totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
                uint32_t prevF = MS_INVALID_ID;
#if FCD_ST_KNN_SLOTS == 8
                uint4 vt0Hi = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
                if (vt0.w < maxSlot) {
                    const uint4 raw0Hi = __ldg(vtTop4Slot + u0 * 2u + 1u);
                    vt0Hi = make_uint4(raw0Hi.x & MS_ID_MASK, raw0Hi.y & MS_ID_MASK, raw0Hi.z & MS_ID_MASK, raw0Hi.w & MS_ID_MASK);
                }
                for (uint32_t qi = 0u; qi < totalQ; ++qi) {
                    const uint32_t qv = (qi == 0u) ? u0 : ((qi == 1u) ? u1 : (vBase + (qi - 2u)));
                    if (qi >= 2u && qv >= u.totalQueryCount) break;
                    uint4 vts = vt0;
                    if (qi > 0u) {
                        const uint4 rvs = __ldg(vtTop4Slot + qv * 2u);
                        vts = make_uint4(rvs.x & MS_ID_MASK, rvs.y & MS_ID_MASK, rvs.z & MS_ID_MASK, rvs.w & MS_ID_MASK);
                    }
                    const uint32_t halves = (vts.w < maxSlot) ? 2u : 1u;
                    for (uint32_t hi = 0u; hi < halves; ++hi) {
                        uint4 curVts = vts;
                        if (hi == 1u) {
                            if (qi == 0u) {
                                curVts = vt0Hi;
                            } else {
                                const uint4 rhi = __ldg(vtTop4Slot + qv * 2u + 1u);
                                curVts = make_uint4(rhi.x & MS_ID_MASK, rhi.y & MS_ID_MASK, rhi.z & MS_ID_MASK, rhi.w & MS_ID_MASK);
                            }
                        }
                        MS_EE_UNROLL
                        for (uint32_t fj = 0u; fj < 4u; ++fj) {
                            const uint32_t fSlot = msLane4(curVts, fj);
                            if (fSlot >= maxSlot) continue;
                            if (qi == 1u && (msAnyEq4(vt0, fSlot) || msAnyEq4(vt0Hi, fSlot))) continue;
                            const bool doScat = (fj <= 1u);
                            // A repeated face has no new targets, but high recall still scatters it to other hint slots.
                            if (!(HIGH_RECALL && doScat) && qi >= 2u && (fSlot == prevF || fSlot == vt0x || fSlot == vt1x)) continue;
                            prevF = fSlot;
                            const uint4 fe4 = __ldg(meshletFaceReordEdges4 + fSlot);
                            if (!EE_BOTH_SIDES && fe4.w <= origE && !doScat) continue;
                            const uint32_t rs = revSlot + ((qi + fj + hi * 2u) & 3u);
                            msTestEeQuad(fe4, 3u, qe, u.edgeCount, u.vertexCount, revGateSq, rs, doScat, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                        }
                    }
                }
#else
                for (uint32_t qi = 0u; qi < totalQ; ++qi) {
                    uint4 vts;
                    if (qi == 0u) {
                        vts = vt0;
                    } else if (qi == 1u) {
                        const uint4 rawVt1 = __ldg(vtTop4Slot + u1 * MS_CAND_STRIDE4);
                        vts = make_uint4(rawVt1.x & MS_ID_MASK, rawVt1.y & MS_ID_MASK, rawVt1.z & MS_ID_MASK, rawVt1.w & MS_ID_MASK);
                    } else {
                        const uint32_t sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        const uint4 rvs = __ldg(vtTop4Slot + sv * MS_CAND_STRIDE4);
                        vts = make_uint4(rvs.x & MS_ID_MASK, rvs.y & MS_ID_MASK, rvs.z & MS_ID_MASK, rvs.w & MS_ID_MASK);
                    }
                    MS_EE_UNROLL
                    for (uint32_t fj = 0u; fj < 4u; ++fj) {
                        const uint32_t fSlot = msLane4(vts, fj);
                        if (fSlot >= maxSlot) continue;
                        if (qi == 1u && msAnyEq4(vt0, fSlot)) continue;
                        const bool doScat = (fj <= 1u);
                        // A repeated face has no new targets, but high recall still scatters it to other hint slots.
                        if (!(HIGH_RECALL && doScat) && qi >= 2u && (fSlot == prevF || fSlot == vt0x || fSlot == vt1x)) continue;
                        prevF = fSlot;
                        const uint4 fe4 = __ldg(meshletFaceReordEdges4 + fSlot);
                        if (!EE_BOTH_SIDES && fe4.w <= origE && !doScat) continue;
                        const uint32_t rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe4, 3u, qe, u.edgeCount, u.vertexCount, revGateSq, rs, doScat, reordEdgeInfo, pos4, reordVertAdj8, eeRevOut, top);
                    }
                }
#endif

                if constexpr (HIGH_RECALL) {
                    const uint4 crease4 = __ldg(reordEdgeCrease4 + re);
                    if (crease4.x < u.edgeCount) {
                        msTestEeCreaseQuad(crease4, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                    }
                }

                if (top.worst == r2) {
                    const uint4 hop4 = __ldg(reordEdgeHop4 + re);
                    if (hop4.x < u.edgeCount) {
                        msTestEeQuad(hop4, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                    }
                }

                msTop4PromoteTop2(top);
                const uint32_t wingLim = (vCnt > 0u) ? 4u : 2u;
                msExpandEdgeWings(wingLim, curStep, revGateSq, revSlot, HIGH_RECALL, HIGH_RECALL, HIGH_RECALL,
                                  qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                  reordEdgeInfo, pos4, reordVertAdj8, HIGH_RECALL ? eeRevOut : nullptr, top);
                msTop4PromoteBest(top);
#if FCD_ST_KNN_SLOTS == 8
                eeTop4Out[re * 2u] = top.packed4(0u);
                eeTop4Out[re * 2u + 1u] = top.packed4(4u);
#else
                eeTop4Out[re * MS_CAND_STRIDE4] = make_uint4(top.b0, top.b1, top.b2, top.b3);
#endif
                doEmit = true;
            }
        } else {
            eeTop4Out[re * MS_CAND_STRIDE4] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
            eeTop4Out[re * 2u + 1u] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#endif
        }
    }

    msEmitEeTop4(doEmit, origE, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Kernel 6: Amortized Reuse EE (clean CFL steps, and VT-only refreshes in regular high recall)
// ============================================================================
template<bool HIGH_RECALL, bool HAS_VIRTUAL, bool SPATIAL, typename Ring, typename Edge>
__global__ void MS_EE_LB(Ring::more) ms_reuse_ee_kernel(
    MeshletParams u,
    const float4* __restrict__ pos4,
    const Edge* __restrict__ reordEdgeInfo,
    const uint4* __restrict__ vtTop4Slot,
    const uint4* __restrict__ meshletFaceReordEdges4,
    const Ring* __restrict__ reordVertAdj8,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint4* __restrict__ eeTop4In,
    uint4* __restrict__ eeTop4Out,
    uint4* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut,
    const uint4* __restrict__ reordEdgeAdj4,
    const uint4* __restrict__ reordEdgeAdjExtra4,
    const uint32_t* __restrict__ doDiscFlag,
    const uint32_t* __restrict__ origToReordE
) {
    constexpr bool REGULAR_HIGH = HIGH_RECALL && !SPATIAL;
    if (REGULAR_HIGH ? (doDiscFlag[u.flagSlot] == MS_MODE_FULL) : (doDiscFlag[u.flagSlot] != 0u)) return;
    const uint32_t readRev = HIGH_RECALL ? 1u : doDiscFlag[2u + u.flagSlot];
    const uint32_t curStep = doDiscFlag[5] - 1u;

    const uint32_t re = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (re < u.edgeCount);
    const uint4 own = active ? __ldg(eeTop4In + re * MS_CAND_STRIDE4) : make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
    const uint32_t own0Id = (own.x != MS_INVALID_ID) ? (own.x & MS_ID_MASK) : MS_INVALID_ID;
    const uint32_t simdN1 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 1);

    Top4 top = msInitTop4(u.queryRadiusSq);
#ifdef FCD_SPLIT
    top.filter = u.filter;
#endif
    bool doEmit = false;
    uint32_t origE = 0u;

    if (active) {
        const uint4 eInfo = msEdgeInfo(__ldg(reordEdgeInfo + re));
        const uint32_t u0 = eInfo.x, u1 = eInfo.y, vCnt = HAS_VIRTUAL ? (eInfo.w & 0xFFu) : 0u;
        origE = eInfo.z;
        const uint32_t vBase = u.vertexCount + (eInfo.w >> 8u);
        if (u0 < u.vertexCount && u1 < u.vertexCount) {
            bool hasRev = false;
            uint4 rev = msConsumeRev(readRev, re, eeRevIn, hasRev, curStep, !HIGH_RECALL);
            const uint32_t maxSlot = u.meshletCount * 32u;
            // Defer full vt/fe loads until the face loop to keep register pressure low on sm_75.
            const uint32_t vt0x = __ldg(&vtTop4Slot[u0 * MS_CAND_STRIDE4].x) & MS_ID_MASK;
            const uint32_t vt1x = __ldg(&vtTop4Slot[u1 * MS_CAND_STRIDE4].x) & MS_ID_MASK;
            const bool fe0Ok = (vt0x < maxSlot) && (EE_BOTH_SIDES || (__ldg(&meshletFaceReordEdges4[vt0x].w) > origE));
            const bool fe1Ok = (vt1x < maxSlot && vt1x != vt0x) && (EE_BOTH_SIDES || (__ldg(&meshletFaceReordEdges4[vt1x].w) > origE));
            const bool hasVirt = (vCnt > 0u) && msHasVirtSeed(vCnt, vBase, u.totalQueryCount, maxSlot, vtTop4Slot);
            const bool evenStep = ((curStep & 1u) == 0u);

            // Regular high recall must also visit faces with lower edge IDs only, to scatter hints to them.
            const bool seed0 = REGULAR_HIGH ? (vt0x < maxSlot) : fe0Ok;
            const bool seed1 = REGULAR_HIGH ? (vt1x < maxSlot) : fe1Ok;
            bool skip = own.x == MS_INVALID_ID && !hasRev && simdN1 >= u.edgeCount && !seed0 && !seed1 && !hasVirt;
            if (!REGULAR_HIGH && skip && (vt0x < maxSlot || vt1x < maxSlot)) {
                const uint4 rawVt0 = __ldg(vtTop4Slot + u0 * MS_CAND_STRIDE4), rawVt1 = __ldg(vtTop4Slot + u1 * MS_CAND_STRIDE4);
                const uint32_t vt0y = rawVt0.y & MS_ID_MASK;
                const uint32_t vt1y = rawVt1.y & MS_ID_MASK;
                const auto noTargets = [&](uint32_t slot) {
                    return slot >= maxSlot || (!EE_BOTH_SIDES && __ldg(meshletFaceReordEdges4 + slot).w <= origE);
                };
                skip = noTargets(vt0y) && noTargets(vt1y);
                if (skip) {
                    const uint32_t vt0z = rawVt0.z & MS_ID_MASK, vt0w = rawVt0.w & MS_ID_MASK;
                    const uint32_t vt1z = rawVt1.z & MS_ID_MASK, vt1w = rawVt1.w & MS_ID_MASK;
                    skip = noTargets(vt0z) && noTargets(vt0w) && noTargets(vt1z) && noTargets(vt1w);
#if FCD_ST_KNN_SLOTS == 8
                    if (skip && vt0w < maxSlot) {
                        const uint4 r0Hi = __ldg(vtTop4Slot + u0 * 2u + 1u);
                        skip = noTargets(r0Hi.x & MS_ID_MASK) && noTargets(r0Hi.y & MS_ID_MASK)
                            && noTargets(r0Hi.z & MS_ID_MASK) && noTargets(r0Hi.w & MS_ID_MASK);
                    }
                    if (skip && vt1w < maxSlot) {
                        const uint4 r1Hi = __ldg(vtTop4Slot + u1 * 2u + 1u);
                        skip = noTargets(r1Hi.x & MS_ID_MASK) && noTargets(r1Hi.y & MS_ID_MASK)
                            && noTargets(r1Hi.z & MS_ID_MASK) && noTargets(r1Hi.w & MS_ID_MASK);
                    }
#endif
                }
            }
            if (skip) {
                eeTop4Out[re * MS_CAND_STRIDE4] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
                eeTop4Out[re * 2u + 1u] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#endif
            } else {
                const QueryEdge qe = msLoadQueryEdge(re, origE, u0, u1, pos4, curStep, !HIGH_RECALL, SPATIAL);
                const float r2 = u.queryRadiusSq;
                const uint32_t revSlot = (REGULAR_HIGH ? (origE + curStep) : ((re * 2654435761u) + curStep)) & 3u;

                msReverifyOwnEdges(own, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
#if FCD_ST_KNN_SLOTS == 8
                const uint4 ownHi = __ldg(eeTop4In + re * 2u + 1u);
                if (ownHi.x != MS_INVALID_ID || ownHi.y != MS_INVALID_ID || ownHi.z != MS_INVALID_ID || ownHi.w != MS_INVALID_ID) {
                    msReverifyOwnEdges(ownHi, qe, u.edgeCount, u.vertexCount, reordEdgeInfo, pos4, top);
                }
#endif
                if constexpr (REGULAR_HIGH) {
                    if (hasRev) rev = msOrigToReordEdges(rev, u.edgeCount, origToReordE);
                }
                if (hasRev) msTestEeQuad(rev, 4u, qe, u.edgeCount, u.vertexCount, 0.0f, 0u, false, reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);

                const uint32_t totalQ = 2u + (hasVirt ? min(vCnt, 32u) : 0u);
                uint32_t prevF = MS_INVALID_ID;
#if FCD_ST_KNN_SLOTS == 8
                const uint4 rawVt0 = __ldg(vtTop4Slot + u0 * 2u);
                const uint4 vt0 = make_uint4(rawVt0.x & MS_ID_MASK, rawVt0.y & MS_ID_MASK, rawVt0.z & MS_ID_MASK, rawVt0.w & MS_ID_MASK);
                uint4 vt0Hi = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
                if (vt0.w < maxSlot) {
                    const uint4 r0Hi = __ldg(vtTop4Slot + u0 * 2u + 1u);
                    vt0Hi = make_uint4(r0Hi.x & MS_ID_MASK, r0Hi.y & MS_ID_MASK, r0Hi.z & MS_ID_MASK, r0Hi.w & MS_ID_MASK);
                }
                for (uint32_t qi = 0u; qi < totalQ; ++qi) {
                    const uint32_t qv = (qi == 0u) ? u0 : ((qi == 1u) ? u1 : (vBase + (qi - 2u)));
                    if (qi >= 2u && qv >= u.totalQueryCount) break;
                    uint4 vts = vt0;
                    if (qi > 0u) {
                        const uint4 rvs = __ldg(vtTop4Slot + qv * 2u);
                        vts = make_uint4(rvs.x & MS_ID_MASK, rvs.y & MS_ID_MASK, rvs.z & MS_ID_MASK, rvs.w & MS_ID_MASK);
                    }
                    const uint32_t halves = (vts.w < maxSlot) ? 2u : 1u;
                    for (uint32_t hi = 0u; hi < halves; ++hi) {
                        uint4 curVts = vts;
                        if (hi == 1u) {
                            if (qi == 0u) {
                                curVts = vt0Hi;
                            } else {
                                const uint4 rhi = __ldg(vtTop4Slot + qv * 2u + 1u);
                                curVts = make_uint4(rhi.x & MS_ID_MASK, rhi.y & MS_ID_MASK, rhi.z & MS_ID_MASK, rhi.w & MS_ID_MASK);
                            }
                        }
                        MS_EE_UNROLL
                        for (uint32_t fj = 0u; fj < 4u; ++fj) {
                            const uint32_t fSlot = msLane4(curVts, fj);
                            if (fSlot >= maxSlot) continue;
                            // A repeated face has no new targets, but regular high recall still scatters a
                            // virtual sample's faces to other hint slots.
                            if (!(REGULAR_HIGH && qi >= 2u && fj <= 1u) &&
                                (fSlot == prevF || (qi >= 1u && fSlot == vt0x) || (qi >= 2u && fSlot == vt1x))) continue;
                            if ((!HIGH_RECALL || REGULAR_HIGH) && qi == 1u && (msAnyEq4(vt0, fSlot) || msAnyEq4(vt0Hi, fSlot))) continue;
                            prevF = fSlot;
                            const bool doScat = HIGH_RECALL && ((fj == 0u) || (fj == 1u && (REGULAR_HIGH || evenStep)));
                            const uint4 fe = __ldg(meshletFaceReordEdges4 + fSlot);
                            if (!EE_BOTH_SIDES && fe.w <= origE && !doScat) continue;
                            const uint32_t rs = revSlot + ((qi + fj + hi * 2u) & 3u);
                            msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, HIGH_RECALL ? r2 : 0.0f, rs, doScat,
                                         reordEdgeInfo, pos4, reordVertAdj8, HIGH_RECALL ? eeRevOut : nullptr, top);
                        }
                    }
                }
#else
                // Regular high recall compares the second endpoint with every face of the first.
                uint4 vt0 = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
                for (uint32_t qi = 0u; qi < totalQ; ++qi) {
                    uint4 raw;
                    if (qi == 0u)      raw = __ldg(vtTop4Slot + u0 * MS_CAND_STRIDE4);
                    else if (qi == 1u) raw = __ldg(vtTop4Slot + u1 * MS_CAND_STRIDE4);
                    else {
                        const uint32_t sv = vBase + (qi - 2u);
                        if (sv >= u.totalQueryCount) break;
                        raw = __ldg(vtTop4Slot + sv * MS_CAND_STRIDE4);
                    }
                    if (REGULAR_HIGH && qi == 0u) {
                        vt0 = make_uint4(raw.x & MS_ID_MASK, raw.y & MS_ID_MASK, raw.z & MS_ID_MASK, raw.w & MS_ID_MASK);
                    }
                    // Consume all four cached faces (only the top two of a virtual sample in the spatial preset).
                    const uint32_t fLim = (SPATIAL && qi >= 2u) ? 2u : 4u;
                    for (uint32_t fj = 0u; fj < fLim; ++fj) {
                        const uint32_t fSlot = msLane4(raw, fj) & MS_ID_MASK;
                        if (fSlot >= maxSlot) continue;
                        // A repeated face has no new targets, but regular high recall still scatters a
                        // virtual sample's faces to other hint slots.
                        if (!(REGULAR_HIGH && qi >= 2u && fj <= 1u) &&
                            (fSlot == prevF || (qi >= 1u && fSlot == vt0x) || (qi >= 2u && fSlot == vt1x))) continue;
                        if (REGULAR_HIGH && qi == 1u && msAnyEq4(vt0, fSlot)) continue;
                        prevF = fSlot;
                        const bool doScat = HIGH_RECALL && ((fj == 0u) || (fj == 1u && (REGULAR_HIGH || evenStep)));
                        uint4 fe = __ldg(meshletFaceReordEdges4 + fSlot);
                        if (!EE_BOTH_SIDES && fe.w <= origE && !doScat) continue;
                        // Dropping shared edges would also drop their reverse hints.
                        if (!REGULAR_HIGH && qi == 1u && fj == 0u && fe0Ok) {
                            const uint4 fe0 = __ldg(meshletFaceReordEdges4 + vt0x);
                            if (fe.x == fe0.x || fe.x == fe0.y || fe.x == fe0.z) fe.x = MS_INVALID_ID;
                            if (fe.y == fe0.x || fe.y == fe0.y || fe.y == fe0.z) fe.y = MS_INVALID_ID;
                            if (fe.z == fe0.x || fe.z == fe0.y || fe.z == fe0.z) fe.z = MS_INVALID_ID;
                        }
                        const uint32_t rs = revSlot + ((qi + fj) & 3u);
                        msTestEeQuad(fe, 3u, qe, u.edgeCount, u.vertexCount, HIGH_RECALL ? r2 : 0.0f, rs, doScat,
                                     reordEdgeInfo, pos4, reordVertAdj8, HIGH_RECALL ? eeRevOut : nullptr, top);
                    }
                }
#endif

                msPullEdgeNeighbors<4u, HIGH_RECALL>(re, curStep, qe, u.edgeCount, u.vertexCount,
                                    reordEdgeAdj4, reordEdgeAdjExtra4, eeTop4In, reordEdgeInfo, pos4, reordVertAdj8, top);

                msTop4PromoteTop2(top);
#if FCD_ST_KNN_SLOTS == 8
                if (simdN1 < u.edgeCount && (vCnt > 0u || top.worst == r2 || top.distance(0u) < 0.72f * r2)) {
#else
                if (simdN1 < u.edgeCount && (vCnt > 0u || top.worst == r2 || top.d0 < 0.72f * r2)) {
#endif
                    msTestEeCand(qe, simdN1, u.edgeCount, u.vertexCount, 0.0f, 0u, false,
                                 reordEdgeInfo, pos4, reordVertAdj8, nullptr, top);
                }
#if FCD_ST_KNN_SLOTS == 8
                if (HIGH_RECALL ? (top.id(0u) != MS_INVALID_ID) : (vCnt > 0u || top.distance(0u) < 0.72f * r2)) {
#else
                if (HIGH_RECALL ? (top.b0 != MS_INVALID_ID) : (vCnt > 0u || top.d0 < 0.72f * r2)) {
#endif
                    msExpandEdgeWings((vCnt > 0u) ? 4u : 2u, curStep, HIGH_RECALL ? r2 : 0.0f, revSlot,
                                      false, HIGH_RECALL && evenStep, false,
                                      qe, u.edgeCount, u.vertexCount, reordEdgeAdj4, reordEdgeAdjExtra4,
                                      reordEdgeInfo, pos4, reordVertAdj8, HIGH_RECALL ? eeRevOut : nullptr, top);
                }

                msTop4PromoteBest(top);
#if FCD_ST_KNN_SLOTS == 8
                if constexpr (SPATIAL) msTop4PromoteTop4(top);
                eeTop4Out[re * 2u] = top.packed4(0u);
                eeTop4Out[re * 2u + 1u] = top.packed4(4u);
#else
                eeTop4Out[re * MS_CAND_STRIDE4] = make_uint4(top.b0, top.b1, top.b2, top.b3);
#endif
                doEmit = true;
            }
        } else {
            eeTop4Out[re * MS_CAND_STRIDE4] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
            eeTop4Out[re * 2u + 1u] = make_uint4(MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID);
#endif
        }
    }

    msEmitEeTop4(doEmit, origE, u.maxEePairs, top, reordEdgeInfo, pairCounts, eePair0, eePair1);
}

// ============================================================================
// Host helpers
// ============================================================================
template <typename T>
static T* msAllocDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16u, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

template <typename T>
static T* msAllocZeroDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16u, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemset(ptr, 0, bytes) != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

template <typename T>
static T* msUploadDevice(const void* data, size_t count) {
    T* ptr = msAllocDevice<T>(count);
    if (!ptr) return nullptr;
    if (count > 0u && data) {
        if (cudaMemcpy(ptr, data, count * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            return nullptr;
        }
    }
    return ptr;
}

} // namespace

struct MeshletParityGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t nGather = nullptr;
    const float* lastPos = nullptr;
    uint32_t* lastVtV = nullptr;
    uint32_t* lastVtF = nullptr;
    uint32_t* lastEe0 = nullptr;
    uint32_t* lastEe1 = nullptr;
    uint32_t* lastCounters = nullptr;
    float lastRadius = 0.0f;
    float lastRadiusSq = 0.0f;
    uint32_t lastMaxVt = 0u;
    uint32_t lastMaxEe = 0u;
};

struct MeshletKnnCuda::Impl {
    MeshletParams params{};
#ifdef FCD_SPLIT
    uint32_t* d_bodyIds = nullptr;
#endif
    uint32_t parity = 0u;
    uint32_t stepIdx = 0u;
    bool compact = false;
    bool ringMore = false;
    bool spatial = false;
    bool regularHigh = false;   // high recall without the spatial preset
    bool useSerialDag = false;
    cudaStream_t auxStream = nullptr;
    cudaEvent_t evFork = nullptr;
    cudaEvent_t evJoin = nullptr;
    cudaEvent_t evVt = nullptr;  // regular high recall: VT discovery done, EE reuse may read vtOut
    uint32_t stateWords = MS_STATE_WORDS;
    MeshletParityGraph graphs[2]{};
    size_t totalQueryCount = 0u;
    size_t edgeCount = 0u;

    uint32_t* d_reordToOrigV = nullptr;
    uint32_t* d_meshletReordVerts = nullptr;
    uint32_t* d_meshletFaceCount = nullptr;
    uint32_t* d_meshletFacesLocal = nullptr;
    void*     d_meshletFaceReordVerts = nullptr;
    uint4*    d_meshletFaceReordEdges = nullptr;
    uint2*    d_clusterSpan = nullptr;
    void*     d_reordVertAdj8 = nullptr;
    uint4*    d_faceAdj4 = nullptr;
    void*     d_reordEdgeInfo = nullptr;
    uint4*    d_reordEdgeAdj4 = nullptr;
    uint4*    d_reordEdgeAdjExtra4 = nullptr;
    uint4*    d_reordEdgeHop4 = nullptr;
    uint4*    d_reordEdgeCrease4 = nullptr;
    uint32_t* d_reordVertCrease8 = nullptr;  // regular high recall: [8][vertexCount]
    uint32_t* d_origToReordE = nullptr;      // regular high recall
    MeshletVertLocalMask* d_vertLocalMask = nullptr;
    uint4*    d_virtSampleInfo = nullptr;

    float4*   d_pos4 = nullptr;
    float4*   d_prevPos4 = nullptr;
    MeshletTriBox4* d_triBoxes = nullptr;
    MeshletBox32*   d_meshletBoxes32 = nullptr;
    MeshletBox32*   d_superBoxes = nullptr;
    MsEdgeBound* d_edgeBoxes = nullptr;
    MsEdgeBound* d_edgeLeaves = nullptr;
    MsEdgeBound* d_edgeBlocks = nullptr;
    uint32_t* d_doDiscFlag = nullptr;
    uint4*    d_vtTop4SlotA = nullptr;
    uint4*    d_vtTop4SlotB = nullptr;
    uint4*    d_eeTop4A = nullptr;
    uint4*    d_eeTop4B = nullptr;
    uint4*    d_eeRevA = nullptr;
    uint4*    d_eeRevB = nullptr;

    ~Impl() {
#ifdef FCD_SPLIT
        cudaFree(d_bodyIds);
#endif
        for (int i = 0; i < 2; ++i) {
            if (graphs[i].exec)  cudaGraphExecDestroy(graphs[i].exec);
            if (graphs[i].graph) cudaGraphDestroy(graphs[i].graph);
        }
        if (evFork)    cudaEventDestroy(evFork);
        if (evJoin)    cudaEventDestroy(evJoin);
        if (evVt)      cudaEventDestroy(evVt);
        if (auxStream) cudaStreamDestroy(auxStream);
        cudaFree(d_reordToOrigV);
        cudaFree(d_meshletReordVerts);
        cudaFree(d_meshletFaceCount);
        cudaFree(d_meshletFacesLocal);
        cudaFree(d_meshletFaceReordVerts);
        cudaFree(d_meshletFaceReordEdges);
        cudaFree(d_clusterSpan);
        cudaFree(d_reordVertAdj8);
        cudaFree(d_faceAdj4);
        cudaFree(d_reordEdgeInfo);
        cudaFree(d_reordEdgeAdj4);
        cudaFree(d_reordEdgeAdjExtra4);
        cudaFree(d_reordEdgeHop4);
        cudaFree(d_reordEdgeCrease4);
        cudaFree(d_reordVertCrease8);
        cudaFree(d_origToReordE);
        cudaFree(d_vertLocalMask);
        cudaFree(d_virtSampleInfo);
        cudaFree(d_pos4);
        cudaFree(d_prevPos4);
        cudaFree(d_triBoxes);
        cudaFree(d_meshletBoxes32);
        cudaFree(d_superBoxes);
        cudaFree(d_edgeBoxes);
        cudaFree(d_edgeLeaves);
        cudaFree(d_edgeBlocks);
        cudaFree(d_doDiscFlag);
        cudaFree(d_vtTop4SlotA);
        cudaFree(d_vtTop4SlotB);
        cudaFree(d_eeTop4A);
        cudaFree(d_eeTop4B);
        cudaFree(d_eeRevA);
        cudaFree(d_eeRevB);
    }

    void* gatherKernel() const {
        return regularHigh ? reinterpret_cast<void*>(ms_gather_pos_cfl_kernel<true>)
                           : reinterpret_cast<void*>(ms_gather_pos_cfl_kernel<false>);
    }

    template<bool HAS_VIRTUAL, typename Index4, typename Edge, bool RING_MORE = false>
    void launchDagImpl(
        bool highRecall, uint32_t p, MeshletParams u, const float* d_pos,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1, uint32_t* d_counters,
        cudaStream_t stream
    ) {
        const uint4* vtIn     = (p == 0u) ? d_vtTop4SlotA : d_vtTop4SlotB;
        uint4*       vtOut    = (p == 0u) ? d_vtTop4SlotB : d_vtTop4SlotA;
        const uint4* eeIn     = (p == 0u) ? d_eeTop4A     : d_eeTop4B;
        uint4*       eeOut    = (p == 0u) ? d_eeTop4B     : d_eeTop4A;
        uint4*       eeRevIn  = (p == 0u) ? d_eeRevA      : d_eeRevB;
        uint32_t*    eeRevOut = reinterpret_cast<uint32_t*>((p == 0u) ? d_eeRevB : d_eeRevA);

        const uint32_t vTg       = std::max<uint32_t>(1u, (u.totalQueryCount + 255u) / 256u);
        const uint32_t leafTg    = std::max<uint32_t>(1u, (u.meshletCount + 31u) / 32u);
        const uint32_t vtTg      = std::max<uint32_t>(1u, (u.queryClusterCount + MS_VT_SG_PER_TG - 1u) / MS_VT_SG_PER_TG);
        const uint32_t reuseVtTg = std::max<uint32_t>(1u, (u.totalQueryCount + MS_REUSE_VT_TG_SIZE - 1u) / MS_REUSE_VT_TG_SIZE);
        const uint32_t eeTg      = std::max<uint32_t>(1u, (u.edgeCount + MS_EE_TG_SIZE - 1u) / MS_EE_TG_SIZE);

        // Discovery and reuse branches are mutually exclusive on doDiscFlag;
        // on cc < 8 (e.g. T4), running serially avoids auxStream fork-join
        // contention between early-exit and active blocks across 40 SMs.
        const cudaStream_t reuseStream = useSerialDag ? stream : auxStream;
        if (regularHigh) {
            ms_gather_pos_cfl_kernel<true><<<vTg, 256, 0, stream>>>(
                u, d_pos, d_reordToOrigV, d_pos4, d_prevPos4,
                d_doDiscFlag, d_counters, d_virtSampleInfo
            );
            // Before evFork: both branches read the final mode.
            ms_finalize_vt_budget_kernel<<<1, 1, 0, stream>>>(u, d_doDiscFlag);
        } else {
            ms_gather_pos_cfl_kernel<false><<<vTg, 256, 0, stream>>>(
                u, d_pos, d_reordToOrigV, d_pos4, d_prevPos4,
                d_doDiscFlag, d_counters, d_virtSampleInfo
            );
        }
        if (!useSerialDag) {
            cudaEventRecord(evFork, stream);
            cudaStreamWaitEvent(auxStream, evFork, 0);
        }

        ms_build_boxes_kernel<<<leafTg, 256, 0, stream>>>(
            u, d_meshletReordVerts, d_pos4, d_superBoxes, d_meshletFaceCount,
            d_meshletFacesLocal, d_triBoxes, d_meshletBoxes32, d_doDiscFlag
        );
        const auto faces = static_cast<const Index4*>(d_meshletFaceReordVerts);
        const auto adj = static_cast<const MeshletRingRow<Index4, RING_MORE>*>(d_reordVertAdj8);
        const auto edges = static_cast<const Edge*>(d_reordEdgeInfo);
        if (regularHigh) {
            ms_query_vt_kernel<HAS_VIRTUAL, true><<<vtTg, MS_VT_SG_PER_TG * 32u, 0, stream>>>(
                u, d_pos4, d_clusterSpan, d_reordToOrigV, adj, vtIn,
                d_counters, d_vtV, d_vtF, d_triBoxes, faces, d_vertLocalMask,
                d_meshletBoxes32, d_superBoxes, vtOut, d_prevPos4, d_faceAdj4,
                d_doDiscFlag, d_virtSampleInfo
            );
            // A VT-only refresh runs EE reuse on auxStream, which reads this kernel's vtOut and step index.
            if (!useSerialDag) cudaEventRecord(evVt, stream);
        } else {
            ms_query_vt_kernel<HAS_VIRTUAL, false><<<vtTg, MS_VT_SG_PER_TG * 32u, 0, stream>>>(
                u, d_pos4, d_clusterSpan, d_reordToOrigV, adj, vtIn,
                d_counters, d_vtV, d_vtF, d_triBoxes, faces, d_vertLocalMask,
                d_meshletBoxes32, d_superBoxes, vtOut, d_prevPos4, d_faceAdj4,
                d_doDiscFlag, d_virtSampleInfo
            );
        }
        if (spatial) {
            const uint32_t edgeRefitTg = std::max<uint32_t>(1u, (u.edgeCount + 255u) / 256u);
            ms_refit_edges_kernel<<<edgeRefitTg, 256, 0, stream>>>(
                u, d_pos4, edges, d_edgeBoxes, d_edgeLeaves, d_edgeBlocks, d_doDiscFlag
            );
            ms_direct_ee_kernel<<<eeTg, MS_EE_TG_SIZE, 0, stream>>>(
                u, d_pos4, edges, adj, d_edgeBoxes, d_edgeLeaves, d_edgeBlocks,
                eeIn, eeOut, eeRevIn, d_counters, d_ee0, d_ee1, d_doDiscFlag
            );
        } else if (highRecall) {
            ms_query_ee_kernel<true, HAS_VIRTUAL><<<eeTg, MS_EE_TG_SIZE, 0, stream>>>(
                u, d_pos4, edges, vtOut, d_meshletFaceReordEdges, adj,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdjExtra4, d_doDiscFlag,
                d_reordEdgeHop4, d_reordEdgeCrease4, d_origToReordE
            );
        } else {
            ms_query_ee_kernel<false, HAS_VIRTUAL><<<eeTg, MS_EE_TG_SIZE, 0, stream>>>(
                u, d_pos4, edges, vtOut, d_meshletFaceReordEdges, adj,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdj4, d_doDiscFlag,
                d_reordEdgeHop4, d_reordEdgeHop4, nullptr
            );
        }

        if (regularHigh) {
            ms_reuse_vt_kernel<HAS_VIRTUAL, true><<<reuseVtTg, MS_REUSE_VT_TG_SIZE, 0, reuseStream>>>(
                u, d_pos4, d_reordToOrigV, adj, vtIn, vtOut,
                faces, d_faceAdj4, d_counters, d_vtV, d_vtF,
                d_doDiscFlag, d_virtSampleInfo, d_reordVertCrease8
            );
            if (!useSerialDag) cudaStreamWaitEvent(auxStream, evVt, 0);
        } else {
            ms_reuse_vt_kernel<HAS_VIRTUAL, false><<<reuseVtTg, MS_REUSE_VT_TG_SIZE, 0, reuseStream>>>(
                u, d_pos4, d_reordToOrigV, adj, vtIn, vtOut,
                faces, d_faceAdj4, d_counters, d_vtV, d_vtF,
                d_doDiscFlag, d_virtSampleInfo, nullptr
            );
        }
        // Keep spatial ranking and deterministic reverse hints out of the
        // standard kernels. A per-candidate runtime branch increases register use.
        if (spatial) {
            ms_reuse_ee_kernel<true, HAS_VIRTUAL, true><<<eeTg, MS_EE_TG_SIZE, 0, reuseStream>>>(
                u, d_pos4, edges, vtOut, d_meshletFaceReordEdges, adj,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdjExtra4, d_doDiscFlag, nullptr
            );
        } else if (highRecall) {
            ms_reuse_ee_kernel<true, HAS_VIRTUAL, false><<<eeTg, MS_EE_TG_SIZE, 0, reuseStream>>>(
                u, d_pos4, edges, vtOut, d_meshletFaceReordEdges, adj,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdjExtra4, d_doDiscFlag, d_origToReordE
            );
        } else {
            ms_reuse_ee_kernel<false, HAS_VIRTUAL, false><<<eeTg, MS_EE_TG_SIZE, 0, reuseStream>>>(
                u, d_pos4, edges, vtOut, d_meshletFaceReordEdges, adj,
                d_counters, d_ee0, d_ee1, eeIn, eeOut, eeRevIn, eeRevOut,
                d_reordEdgeAdj4, d_reordEdgeAdj4, d_doDiscFlag, nullptr
            );
        }
        if (!useSerialDag) {
            cudaEventRecord(evJoin, auxStream);
            cudaStreamWaitEvent(stream, evJoin, 0);
        }
    }

    void launchDag(
        bool highRecall, uint32_t p, MeshletParams u, const float* d_pos,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1, uint32_t* d_counters,
        cudaStream_t stream
    ) {
        // Match the upload layout. Wide high-recall meshes keep their generic kernels.
        const bool virt = u.totalQueryCount != u.vertexCount;
        if (ringMore) {
            // One full-width variant handles both populated and empty virtual spans.
            launchDagImpl<true, uint4, uint4, true>(highRecall, p, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, stream);
        } else if (compact) {
            if (virt) launchDagImpl<true, ushort4, uint4>(highRecall, p, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, stream);
            else      launchDagImpl<false, ushort4, uint2>(highRecall, p, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, stream);
        } else {
            if (virt || highRecall) launchDagImpl<true, uint4, uint4>(highRecall, p, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, stream);
            else                    launchDagImpl<false, uint4, uint4>(highRecall, p, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, stream);
        }
    }

    cudaError_t ensureParityGraph(
        bool highRecall, uint32_t p, MeshletParams u, const float* d_pos,
        uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1, uint32_t* d_counters
    ) {
        MeshletParityGraph& pg = graphs[p];
        const bool sameMeta = (pg.exec != nullptr &&
                               pg.lastVtV == d_vtV && pg.lastVtF == d_vtF &&
                               pg.lastEe0 == d_ee0 && pg.lastEe1 == d_ee1 &&
                               pg.lastCounters == d_counters &&
                               pg.lastRadius == u.queryRadius && pg.lastRadiusSq == u.queryRadiusSq &&
                               pg.lastMaxVt == u.maxVtPairs && pg.lastMaxEe == u.maxEePairs);
        if (sameMeta && pg.lastPos == d_pos) return cudaSuccess;

        if (sameMeta && pg.nGather) {
            const uint32_t vTg = std::max<uint32_t>(1u, (u.totalQueryCount + 255u) / 256u);
            void* gArgs[] = {
                &u, &d_pos, &d_reordToOrigV, &d_pos4, &d_prevPos4,
                &d_doDiscFlag, &d_counters, &d_virtSampleInfo
            };
            cudaKernelNodeParams kp{};
            kp.func = gatherKernel();
            kp.gridDim = dim3(vTg);
            kp.blockDim = dim3(256u);
            kp.kernelParams = gArgs;
            cudaError_t err = cudaGraphExecKernelNodeSetParams(pg.exec, pg.nGather, &kp);
            if (err != cudaSuccess) return err;
            pg.lastPos = d_pos;
            return cudaSuccess;
        }

        if (pg.exec)  { cudaGraphExecDestroy(pg.exec); pg.exec = nullptr; }
        if (pg.graph) { cudaGraphDestroy(pg.graph);    pg.graph = nullptr; }
        pg.nGather = nullptr;

        cudaStream_t capStream = nullptr;
        cudaError_t err = cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking);
        if (err != cudaSuccess) return err;
        err = cudaStreamBeginCapture(capStream, cudaStreamCaptureModeThreadLocal);
        if (err == cudaSuccess) {
            launchDag(highRecall, p, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, capStream);
            err = cudaStreamEndCapture(capStream, &pg.graph);
        }
        cudaStreamDestroy(capStream);
        if (err != cudaSuccess) return err;

        size_t numNodes = 0;
        if (cudaGraphGetNodes(pg.graph, nullptr, &numNodes) == cudaSuccess && numNodes > 0) {
            std::vector<cudaGraphNode_t> nodes(numNodes);
            if (cudaGraphGetNodes(pg.graph, nodes.data(), &numNodes) == cudaSuccess) {
                for (size_t i = 0; i < numNodes; ++i) {
                    cudaGraphNodeType type{};
                    cudaKernelNodeParams kp{};
                    if (cudaGraphNodeGetType(nodes[i], &type) == cudaSuccess && type == cudaGraphNodeTypeKernel &&
                        cudaGraphKernelNodeGetParams(nodes[i], &kp) == cudaSuccess &&
                        kp.func == gatherKernel()) {
                        pg.nGather = nodes[i];
                        break;
                    }
                }
            }
        }
#if CUDART_VERSION >= 12000
        err = cudaGraphInstantiate(&pg.exec, pg.graph, 0);
#else
        err = cudaGraphInstantiate(&pg.exec, pg.graph, nullptr, nullptr, 0);
#endif
        if (err != cudaSuccess) {
            cudaGraphDestroy(pg.graph);
            pg.graph = nullptr;
            pg.nGather = nullptr;
            return err;
        }

        pg.lastPos = d_pos;
        pg.lastVtV = d_vtV;
        pg.lastVtF = d_vtF;
        pg.lastEe0 = d_ee0;
        pg.lastEe1 = d_ee1;
        pg.lastCounters = d_counters;
        pg.lastRadius = u.queryRadius;
        pg.lastRadiusSq = u.queryRadiusSq;
        pg.lastMaxVt = u.maxVtPairs;
        pg.lastMaxEe = u.maxEePairs;
        return cudaSuccess;
    }
};

MeshletKnnCuda::MeshletKnnCuda(
    const CollisionMesh& mesh,
    float queryRadius,
    bool highRecall,
    bool spatial,
    cudaStream_t initStream
#ifdef FCD_SPLIT
    , const uint32_t* bodyIds, bool external, uint32_t stride
#endif
) : builtRadius(queryRadius), lastRadius(queryRadius), builtHighRecall(highRecall || spatial), builtSpatial(spatial), impl(new Impl()) {
    highRecall = highRecall || spatial;
    const uint32_t v = mesh.vertexCount;
    const uint32_t f = mesh.faceCount;
    const uint32_t e = mesh.edgeCount;
    impl->edgeCount = e;

#ifdef FCD_SPLIT
    std::vector<uint32_t> ordered(v);
#endif
    FcdCoreMeshletData* built = fcd_core_meshlet_build(
        mesh.restPositions.empty() ? nullptr : mesh.restPositions.data(), v,
        mesh.faces.empty() ? nullptr : mesh.faces.data(), f,
        mesh.edges.empty() ? nullptr : mesh.edges.data(), e,
        mesh.faceEdges.empty() ? nullptr : mesh.faceEdges.data(),
        mesh.vertAdj8.empty() ? nullptr : mesh.vertAdj8.data(),
        mesh.edgeAdj8.empty() ? nullptr : mesh.edgeAdj8.data(),
        mesh.compIds.empty() ? nullptr : mesh.compIds.data(),
        mesh.avgEdgeLen, queryRadius, spatial ? FCD_MESHLET_HIGH_RECALL_SPATIAL : (highRecall ? 1 : 0), EE_BOTH_SIDES ? 1 : 0
    );
    if (!built) {
        valid = false;
        return;
    }
    const FcdCoreMeshletView view = fcd_core_meshlet_view(built);
#ifdef FCD_SPLIT
    for (uint32_t i = 0; i < v; ++i) ordered[i] = bodyIds[view.reord_to_orig_v[i]];
    impl->d_bodyIds = msUploadDevice<uint32_t>(ordered.data(), v);
    impl->params.filter = {impl->d_bodyIds, external};
    impl->params.stride = stride;
    if (!impl->params.filter.ids) {
        fcd_core_meshlet_destroy(built);
        return;
    }
#elif defined(BODY_CROSS)
    if (!uploadReordered(v, view.reord_to_orig_v)) {
        fcd_core_meshlet_destroy(built);
        valid = false;
        return;
    }
#endif
    const uint32_t mCount = view.meshlet_count;
    const uint32_t slotCount = view.slot_count;
    const uint32_t totalQ = view.total_query_count;
    const uint32_t clusterCount = view.query_cluster_count;
    impl->totalQueryCount = totalQ;
    impl->spatial = spatial;
    impl->regularHigh = highRecall && !spatial;
    impl->stateWords = impl->regularHigh ? MS_STATE_WORDS_HIGH : MS_STATE_WORDS;
#ifdef FCD_SPLIT
    const bool useCrease = impl->regularHigh && !external;
#else
    const bool useCrease = impl->regularHigh && !BodyFilter::external;
#endif

    // Upload & allocate GPU buffers
    const uint32_t numBox32 = std::max<uint32_t>(1u, (mCount + 31u) / 32u);
    const uint32_t numSuper32 = std::max<uint32_t>(1u, (numBox32 + 31u) / 32u);
    const uint32_t edgeAlloc = std::max<uint32_t>(1u, e);
    impl->d_reordToOrigV          = msUploadDevice<uint32_t>(view.reord_to_orig_v, v);
    impl->d_meshletReordVerts     = msUploadDevice<uint32_t>(view.meshlet_reord_verts, slotCount);
    impl->d_meshletFaceCount      = msUploadDevice<uint32_t>(view.meshlet_face_count, std::max<uint32_t>(1u, mCount));
    impl->d_meshletFacesLocal     = msUploadDevice<uint32_t>(view.meshlet_faces_local, slotCount);
    impl->d_meshletFaceReordEdges = msUploadDevice<uint4>(view.meshlet_face_reord_edges, slotCount);
    impl->d_clusterSpan           = msUploadDevice<uint2>(view.cluster_spans, clusterCount);
    // Overflow markers and their offsets need all 32 bits, even on a small mesh.
    impl->ringMore = mesh.vertAdjFull.size() > mesh.vertAdj8.size();
    impl->compact = !impl->ringMore && v <= 65535u && f <= 65535u;
    if (impl->compact) {
        auto uploadIndices = [](const uint32_t* src, size_t n) {
            std::vector<uint16_t> dst(n);
            if (src) {
                for (size_t i = 0; i < n; ++i) dst[i] = uint16_t(std::min(src[i], 65535u));
            }
            return msUploadDevice<ushort4>(dst.data(), n / 4);
        };
        impl->d_meshletFaceReordVerts = uploadIndices(view.meshlet_face_reord_verts, size_t(slotCount) * 4);
        impl->d_reordVertAdj8 = uploadIndices(view.reord_vert_adj8, size_t(std::max(1u, v)) * 8);
    } else {
        impl->d_meshletFaceReordVerts = msUploadDevice<uint4>(view.meshlet_face_reord_verts, slotCount);
        if (impl->ringMore) {
            // Core already reordered the short rows. Keep each list at its original word
            // offset, move its marker with the row and remap the remaining neighbors.
            std::vector<uint32_t> inverse(v);
            for (uint32_t rv = 0; rv < v; ++rv) inverse[view.reord_to_orig_v[rv]] = rv;
            std::vector<uint32_t> rows(mesh.vertAdjFull.size(), MS_INVALID_ID);
            std::copy_n(view.reord_vert_adj8, size_t(v) * 8u, rows.begin());
            for (uint32_t rv = 0; rv < v; ++rv) {
                const uint32_t marker = mesh.vertAdjFull[size_t(view.reord_to_orig_v[rv]) * 8u + 7u];
                if (marker == MS_INVALID_ID || (marker & 0x80000000u) == 0u) continue;
                rows[size_t(rv) * 8u + 7u] = marker;
                const size_t offset = marker & 0x7fffffffu;
                const uint32_t count = mesh.vertAdjFull[offset];
                rows[offset] = count;
                for (uint32_t i = 1; i <= count; ++i) rows[offset + i] = inverse[mesh.vertAdjFull[offset + i]];
            }
            impl->d_reordVertAdj8 = msUploadDevice<uint32_t>(rows.data(), rows.size());
        } else {
            impl->d_reordVertAdj8 = msUploadDevice<MeshletDirectNeighbors>(view.reord_vert_adj8, std::max(1u, v));
        }
    }
    // Without virtual samples the edge span is unused. Pack the endpoints,
    // leaving the original edge ID at full width.
    if (impl->compact && totalQ == v) {
        std::vector<uint2> edges(edgeAlloc);
        for (size_t i = 0; i < e; ++i) {
            const auto* src = view.reord_edge_info + i * 4;
            edges[i] = make_uint2(std::min(src[0], 65535u) | (std::min(src[1], 65535u) << 16), src[2]);
        }
        impl->d_reordEdgeInfo = msUploadDevice<uint2>(edges.data(), edgeAlloc);
    } else {
        impl->d_reordEdgeInfo = msUploadDevice<uint4>(view.reord_edge_info, edgeAlloc);
    }
    impl->d_reordEdgeAdj4         = msUploadDevice<uint4>(view.reord_edge_adj4, edgeAlloc);
    impl->d_reordEdgeAdjExtra4    = highRecall ? msUploadDevice<uint4>(view.reord_edge_adj_extra4, edgeAlloc) : nullptr;
    impl->d_reordEdgeHop4         = msUploadDevice<uint4>(view.reord_edge_hop4, edgeAlloc);
    impl->d_reordEdgeCrease4      = highRecall ? msUploadDevice<uint4>(view.reord_edge_crease4, edgeAlloc) : nullptr;
    if (useCrease) {
        // Transpose to one column per slot, so that neighboring threads read neighboring words. Face slots
        // can exceed 65535 on a compact mesh and stay 32-bit.
        const size_t rows = std::max<size_t>(1u, v);
        std::vector<uint32_t> columns(rows * 8u);
        for (size_t rv = 0; rv < rows; ++rv) {
            for (size_t j = 0; j < 8u; ++j) columns[j * rows + rv] = view.reord_vert_crease8[rv * 8u + j];
        }
        impl->d_reordVertCrease8 = msUploadDevice<uint32_t>(columns.data(), columns.size());
    }
    if (impl->regularHigh) {
        std::vector<uint32_t> origToReordE(edgeAlloc, MS_INVALID_ID);
        for (uint32_t re = 0u; re < e; ++re) origToReordE[view.reord_edge_info[size_t(re) * 4u + 2u]] = re;
        impl->d_origToReordE = msUploadDevice<uint32_t>(origToReordE.data(), edgeAlloc);
    }
    impl->d_vertLocalMask         = msUploadDevice<MeshletVertLocalMask>(view.vert_local_mask, std::max<uint32_t>(1u, totalQ));
    impl->d_virtSampleInfo        = msUploadDevice<uint4>(view.virt_sample_info, view.virt_sample_count);
    impl->d_faceAdj4              = msUploadDevice<uint4>(view.face_adj4, slotCount);
    fcd_core_meshlet_destroy(built);

    impl->d_pos4           = msAllocZeroDevice<float4>(std::max<uint32_t>(1u, totalQ));
    impl->d_prevPos4       = msAllocZeroDevice<float4>(std::max<uint32_t>(1u, v));
    impl->d_triBoxes       = msAllocZeroDevice<MeshletTriBox4>(std::max<uint32_t>(1u, mCount) * 8u);
    impl->d_meshletBoxes32 = msAllocZeroDevice<MeshletBox32>(numBox32);
    impl->d_superBoxes     = msAllocZeroDevice<MeshletBox32>(numSuper32);
    if (spatial) {
        const uint32_t edgeBlocks = std::max<uint32_t>(1u, (e + 255u) / 256u);
        impl->d_edgeBoxes = msAllocDevice<MsEdgeBound>(size_t(edgeBlocks) * 256u);
        impl->d_edgeLeaves = msAllocDevice<MsEdgeBound>(size_t(edgeBlocks) * 16u);
        impl->d_edgeBlocks = msAllocDevice<MsEdgeBound>(edgeBlocks);
    }
    impl->d_doDiscFlag     = msAllocZeroDevice<uint32_t>(impl->stateWords);
    impl->d_vtTop4SlotA    = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, totalQ) * MS_CAND_STRIDE4);
    impl->d_vtTop4SlotB    = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, totalQ) * MS_CAND_STRIDE4);
    impl->d_eeTop4A        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e) * MS_CAND_STRIDE4);
    impl->d_eeTop4B        = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e) * MS_CAND_STRIDE4);
    impl->d_eeRevA         = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));
    impl->d_eeRevB         = msAllocZeroDevice<uint4>(std::max<uint32_t>(1u, e));

    impl->params.vertexCount = v;
    impl->params.totalQueryCount = totalQ;
    impl->params.faceCount = f;
    impl->params.edgeCount = e;
    impl->params.meshletCount = mCount;
    impl->params.queryClusterCount = clusterCount;
    impl->params.anchorRv = view.anchor_rv;
    impl->params.spatial = spatial ? 1u : 0u;

    valid = impl->d_reordToOrigV && impl->d_meshletReordVerts && impl->d_meshletFaceCount &&
            impl->d_meshletFacesLocal && impl->d_meshletFaceReordVerts && impl->d_meshletFaceReordEdges &&
            impl->d_clusterSpan && impl->d_reordVertAdj8 && impl->d_reordEdgeInfo &&
            impl->d_reordEdgeAdj4 && (!highRecall || impl->d_reordEdgeAdjExtra4) &&
            impl->d_reordEdgeHop4 && (!highRecall || impl->d_reordEdgeCrease4) &&
            impl->d_vertLocalMask && impl->d_virtSampleInfo && impl->d_faceAdj4 &&
            impl->d_pos4 && impl->d_prevPos4 &&
            impl->d_triBoxes && impl->d_meshletBoxes32 && impl->d_superBoxes && impl->d_doDiscFlag &&
            impl->d_vtTop4SlotA && impl->d_vtTop4SlotB && impl->d_eeTop4A && impl->d_eeTop4B &&
            impl->d_eeRevA && impl->d_eeRevB;
    valid = valid && (!spatial || (impl->d_edgeBoxes && impl->d_edgeLeaves && impl->d_edgeBlocks));
    valid = valid && (!useCrease || impl->d_reordVertCrease8) && (!impl->regularHigh || impl->d_origToReordE);

    if (valid) {
        int dev = 0, ccMajor = 8;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&ccMajor, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            impl->useSerialDag = (ccMajor < 8);
        }
        valid = (cudaStreamCreateWithFlags(&impl->auxStream, cudaStreamNonBlocking) == cudaSuccess)
             && (cudaEventCreateWithFlags(&impl->evFork, cudaEventDisableTiming) == cudaSuccess)
             && (cudaEventCreateWithFlags(&impl->evJoin, cudaEventDisableTiming) == cudaSuccess)
             && (!impl->regularHigh || impl->useSerialDag ||
                 cudaEventCreateWithFlags(&impl->evVt, cudaEventDisableTiming) == cudaSuccess);
    }

    if (valid) {
        // The buffers above were filled on the default stream, which a nonblocking initStream does not wait for.
        valid = cudaStreamSynchronize(nullptr) == cudaSuccess && reset(initStream) == cudaSuccess;
    }
}

MeshletKnnCuda::~MeshletKnnCuda() {
    delete impl;
}

uint32_t MeshletKnnCuda::stepIndex() const {
    return impl ? impl->stepIdx : 0u;
}

cudaError_t MeshletKnnCuda::reset(cudaStream_t stream) {
    if (!valid || !impl) return cudaErrorInvalidValue;
    const size_t vtBytes = std::max<size_t>(1u, impl->totalQueryCount) * MS_CAND_STRIDE4 * sizeof(uint4);
    const size_t eeBytes = std::max<size_t>(1u, impl->edgeCount) * MS_CAND_STRIDE4 * sizeof(uint4);
    const size_t eeRevBytes = std::max<size_t>(1u, impl->edgeCount) * sizeof(uint4);
    cudaError_t err = cudaMemsetAsync(impl->d_vtTop4SlotA, 0xFF, vtBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_vtTop4SlotB, 0xFF, vtBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeTop4A, 0xFF, eeBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeTop4B, 0xFF, eeBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeRevA, 0xFF, eeRevBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_eeRevB, 0xFF, eeRevBytes, stream);
    if (err != cudaSuccess) return err;
    err = cudaMemsetAsync(impl->d_doDiscFlag, 0, impl->stateWords * sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    impl->parity = 0u;
    impl->stepIdx = 0u;
    return cudaSuccess;
}

cudaError_t MeshletKnnCuda::encodeDetect(
    const float* d_pos,
    float queryRadius,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    uint32_t* d_counters,
    uint32_t maxVtPairs,
    uint32_t maxEePairs,
    cudaStream_t stream
) {
    if (!valid) return cudaErrorInvalidValue;
    lastRadius = queryRadius;
    const uint32_t parity = impl->parity;
    impl->parity ^= 1u;
    ++impl->stepIdx;

    MeshletParams u = impl->params;
    u.queryRadius = queryRadius;
    u.queryRadiusSq = queryRadius * queryRadius;
    u.maxVtPairs = maxVtPairs;
    u.maxEePairs = maxEePairs;
    u.flagSlot = parity;

    cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capStatus) == cudaSuccess && capStatus == cudaStreamCaptureStatusNone) {
        if (impl->ensureParityGraph(builtHighRecall, parity, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters) == cudaSuccess) {
            return cudaGraphLaunch(impl->graphs[parity].exec, stream);
        }
        (void)cudaGetLastError();
    }
    impl->launchDag(builtHighRecall, parity, u, d_pos, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, stream);
    return cudaGetLastError();
}

#ifdef FCD_TEST_HOOKS
bool MeshletKnnCuda::testState(uint32_t out[6]) const {
    uint32_t words[MS_STATE_WORDS_HIGH] = {};
    if (!valid || cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(words, impl->d_doDiscFlag, impl->stateWords * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    out[0] = words[impl->parity ^ 1u];  // the slot the last step used
    out[1] = words[4];
    out[2] = words[5];
    out[3] = words[MS_BUDGET_WORD];
    out[4] = impl->stateWords;
    out[5] = static_cast<uint32_t>(impl->totalQueryCount) - impl->params.vertexCount;
    return true;
}

bool MeshletKnnCuda::testAnchors(float* xyz) const {
    const size_t n = impl ? impl->params.vertexCount : 0u;
    std::vector<float4> anchors(n);
    std::vector<uint32_t> order(n);
    if (!valid || cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(anchors.data(), impl->d_prevPos4, n * sizeof(float4), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(order.data(), impl->d_reordToOrigV, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        float* p = xyz + size_t(order[i]) * 3u;
        p[0] = anchors[i].x; p[1] = anchors[i].y; p[2] = anchors[i].z;
    }
    return true;
}

bool MeshletKnnCuda::testSetSerialDag(bool serial) {
    if (!valid || cudaDeviceSynchronize() != cudaSuccess) return false;
    if (!serial && impl->regularHigh && !impl->evVt &&
        cudaEventCreateWithFlags(&impl->evVt, cudaEventDisableTiming) != cudaSuccess) return false;
    for (MeshletParityGraph& g : impl->graphs) {
        if (g.exec)  cudaGraphExecDestroy(g.exec);
        if (g.graph) cudaGraphDestroy(g.graph);
        g = MeshletParityGraph{};
    }
    impl->useSerialDag = serial;
    return true;
}

bool MeshletKnnCuda::testSeedVt(uint32_t vertex, uint32_t face) {
    if (!valid || !impl->regularHigh || vertex >= impl->params.vertexCount || face >= impl->params.faceCount ||
        cudaDeviceSynchronize() != cudaSuccess) return false;
    std::vector<uint32_t> order(impl->params.vertexCount);
    if (cudaMemcpy(order.data(), impl->d_reordToOrigV, order.size() * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const auto it = std::find(order.begin(), order.end(), vertex);
    if (it == order.end()) return false;
    const size_t rv = it - order.begin();
    uint4* next = impl->parity == 0u ? impl->d_vtTop4SlotA : impl->d_vtTop4SlotB;
    const auto seed = [&](auto index4) {
        using Index4 = decltype(index4);
        std::vector<Index4> slots(size_t(impl->params.meshletCount) * 32u);
        if (cudaMemcpy(slots.data(), impl->d_meshletFaceReordVerts, slots.size() * sizeof(Index4),
                       cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        for (uint32_t s = 0; s < slots.size(); ++s) {
            if (slots[s].w == face) {
                return cudaMemcpy(&next[rv * MS_CAND_STRIDE4].x, &s, sizeof(s), cudaMemcpyHostToDevice) == cudaSuccess
                    && cudaDeviceSynchronize() == cudaSuccess;
            }
        }
        return false;
    };
    return impl->compact ? seed(ushort4{}) : seed(uint4{});
}

bool MeshletKnnCuda::testReverseHints(uint32_t edge, int32_t keep, uint32_t hints[4], uint32_t* reordered) {
    if (!valid || !impl->regularHigh || edge >= impl->edgeCount || keep > 3 ||
        cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(reordered, impl->d_origToReordE + edge, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    // The next step reads the buffer that the last step wrote.
    uint4* next = impl->parity == 0u ? impl->d_eeRevA : impl->d_eeRevB;
    if (cudaMemcpy(hints, next + *reordered, sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (keep < -1) return true;
    const size_t vtBytes = impl->totalQueryCount * MS_CAND_STRIDE4 * sizeof(uint4);
    const size_t eeBytes = impl->edgeCount * MS_CAND_STRIDE4 * sizeof(uint4);
    uint32_t row[4] = { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID };
    if (keep >= 0) row[keep] = hints[keep];
    return cudaMemset(impl->d_vtTop4SlotA, 0xFF, vtBytes) == cudaSuccess
        && cudaMemset(impl->d_vtTop4SlotB, 0xFF, vtBytes) == cudaSuccess
        && cudaMemset(impl->d_eeTop4A, 0xFF, eeBytes) == cudaSuccess
        && cudaMemset(impl->d_eeTop4B, 0xFF, eeBytes) == cudaSuccess
        && cudaMemset(next, 0xFF, impl->edgeCount * sizeof(uint4)) == cudaSuccess
        && cudaMemcpy(next + *reordered, row, sizeof(row), cudaMemcpyHostToDevice) == cudaSuccess
        && cudaDeviceSynchronize() == cudaSuccess;
}
#endif

} // namespace fcd
