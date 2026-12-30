#include <metal_stdlib>
using namespace metal;

#include "fcd_gpu_common.h"

constant float BVH_CREASE_R2 = FCD_LOCAL_CREASE_R2;

inline float3 bvhReadV3(device const float* a, uint i) {
    uint o = i * 3u;
    return float3(a[o], a[o + 1u], a[o + 2u]);
}


// =================================================================================================
// Newton/Warp-Style Hierarchical 4-Wide GPU BVH (BVH4) for Self-Collision (VT + EE)
// Conservative FP16 Bvh4Node (48 bytes = 2x less bandwidth!) + Direct-Descent + SIMD-Coalesced Emit
// =================================================================================================

typedef FcdBvh8UpperParams Bvh4BothUpperParams;

inline half4 bvh4RoundDownHalf4(float4 v) {
    half4 h = half4(v);
    ushort4 bits = as_type<ushort4>(h);
    ushort4 step = select(bits - ushort4(1u), bits + ushort4(1u), (bits & ushort4(0x8000u)) != ushort4(0u));
    step = select(step, ushort4(0x8001u), (bits & ushort4(0x7FFFu)) == ushort4(0u));
    return select(h, as_type<half4>(step), float4(h) > v);
}

inline half4 bvh4RoundUpHalf4(float4 v) {
    half4 h = half4(v);
    ushort4 bits = as_type<ushort4>(h);
    ushort4 step = select(bits + ushort4(1u), bits - ushort4(1u), (bits & ushort4(0x8000u)) != ushort4(0u));
    step = select(step, ushort4(0x0001u), (bits & ushort4(0x7FFFu)) == ushort4(0u));
    return select(h, as_type<half4>(step), float4(h) < v);
}

inline bool bvh8NonFinite3(float3 a) { return any((as_type<uint3>(a) & 0x7f800000u) == 0x7f800000u); }

inline float bvhTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float r2) {
    return fcd_tri_dist_sq_bounded(a, b, c, p, r2);
}

inline float bvhEdgeDistSqFast(float3 p1, float3 d1, float a, float invA, float3 p2, float3 q2) {
    return fcd_edge_dist_sq_bvh(p1, d1, a, invA, p2, q2);
}

inline half3 bvh4RoundDownHalf3(float3 v) {
    half3 h = half3(v);
    ushort3 bits = as_type<ushort3>(h);
    ushort3 step = select(bits - ushort3(1u), bits + ushort3(1u), (bits & ushort3(0x8000u)) != ushort3(0u));
    step = select(step, ushort3(0x8001u), (bits & ushort3(0x7FFFu)) == ushort3(0u));
    return select(h, as_type<half3>(step), float3(h) > v);
}

inline half3 bvh4RoundUpHalf3(float3 v) {
    half3 h = half3(v);
    ushort3 bits = as_type<ushort3>(h);
    ushort3 step = select(bits + ushort3(1u), bits - ushort3(1u), (bits & ushort3(0x8000u)) != ushort3(0u));
    step = select(step, ushort3(0x0001u), (bits & ushort3(0x7FFFu)) == ushort3(0u));
    return select(h, as_type<half3>(step), float3(h) < v);
}

// Nearest candidates kept per query. The engine sets it at compile time:
// 4 for exact (bvhStride 1), 4 * bvhStride when amortized, so the reused pair
// list still covers contacts that become nearest before the next detection.
#ifndef BVH8_TOP_K
#define BVH8_TOP_K 4
#endif

#ifndef BVH8_SWEPT
#define BVH8_SWEPT 0
#endif

inline uint bvh8WorstIdx(thread const float* d, thread float& worst) {
#if BVH8_TOP_K == 4
    return fcd_bvh8_worst_idx_4(d, worst);
#else
    return fcd_bvh8_worst_idx_k(d, BVH8_TOP_K, worst);
#endif
}

struct Bvh8Node {
    half4 minX0; half4 minX1;
    half4 minY0; half4 minY1;
    half4 minZ0; half4 minZ1;
    half4 maxX0; half4 maxX1;
    half4 maxY0; half4 maxY1;
    half4 maxZ0; half4 maxZ1;
}; // 96 bytes (< 1 single 128-byte M5 cache line!)

// FP32 child bounds for internal nodes. Leaves use the ordinary FP16 layout.
struct Bvh8WideChildren {
    float4 minX0, minX1, minY0, minY1, minZ0, minZ1;
    float4 maxX0, maxX1, maxY0, maxY1, maxZ0, maxZ1;
};

static_assert(sizeof(Bvh8Node) == 96 && sizeof(Bvh8WideChildren) == 192, "BVH8 node buffer layout");

typedef FcdBvh8Params Bvh8Params;

struct Bvh8CflIndirectParams {
    uint bottomTg;
    uint upper0Tg;
    uint upper1Tg;
    uint queryTg;
};

inline uint bvh8NodeCount(constant Bvh8Params& u) {
    uint root = u.numLevels - 1u;
    return u.levelOffset[root] + u.levelCount[root];
}

inline void bvh8StoreCompact(device Bvh8Node& dst, thread const Bvh8WideChildren& children, float3 origin) {
    dst.minX0 = bvh4RoundDownHalf4(children.minX0 - origin.x);
    dst.minX1 = bvh4RoundDownHalf4(children.minX1 - origin.x);
    dst.minY0 = bvh4RoundDownHalf4(children.minY0 - origin.y);
    dst.minY1 = bvh4RoundDownHalf4(children.minY1 - origin.y);
    dst.minZ0 = bvh4RoundDownHalf4(children.minZ0 - origin.z);
    dst.minZ1 = bvh4RoundDownHalf4(children.minZ1 - origin.z);
    dst.maxX0 = bvh4RoundUpHalf4(children.maxX0 - origin.x);
    dst.maxX1 = bvh4RoundUpHalf4(children.maxX1 - origin.x);
    dst.maxY0 = bvh4RoundUpHalf4(children.maxY0 - origin.y);
    dst.maxY1 = bvh4RoundUpHalf4(children.maxY1 - origin.y);
    dst.maxZ0 = bvh4RoundUpHalf4(children.maxZ0 - origin.z);
    dst.maxZ1 = bvh4RoundUpHalf4(children.maxZ1 - origin.z);
}

inline void bvh8PackNodeP(device Bvh8Node& dst, device Bvh8WideChildren* wide,
                          threadgroup const packed_float3* lo, threadgroup const packed_float3* hi,
                          uint base, thread float3& outLo, thread float3& outHi, float3 origin = float3(0.0f), device Bvh8Node* local = nullptr) {
    float3 lo0 = float3(lo[base + 0u]), hi0 = float3(hi[base + 0u]);
    float3 lo1 = float3(lo[base + 1u]), hi1 = float3(hi[base + 1u]);
    float3 lo2 = float3(lo[base + 2u]), hi2 = float3(hi[base + 2u]);
    float3 lo3 = float3(lo[base + 3u]), hi3 = float3(hi[base + 3u]);
    float3 lo4 = float3(lo[base + 4u]), hi4 = float3(hi[base + 4u]);
    float3 lo5 = float3(lo[base + 5u]), hi5 = float3(hi[base + 5u]);
    float3 lo6 = float3(lo[base + 6u]), hi6 = float3(hi[base + 6u]);
    float3 lo7 = float3(lo[base + 7u]), hi7 = float3(hi[base + 7u]);
    Bvh8WideChildren children;
    children.minX0 = float4(lo0.x, lo1.x, lo2.x, lo3.x);
    children.minX1 = float4(lo4.x, lo5.x, lo6.x, lo7.x);
    children.minY0 = float4(lo0.y, lo1.y, lo2.y, lo3.y);
    children.minY1 = float4(lo4.y, lo5.y, lo6.y, lo7.y);
    children.minZ0 = float4(lo0.z, lo1.z, lo2.z, lo3.z);
    children.minZ1 = float4(lo4.z, lo5.z, lo6.z, lo7.z);
    children.maxX0 = float4(hi0.x, hi1.x, hi2.x, hi3.x);
    children.maxX1 = float4(hi4.x, hi5.x, hi6.x, hi7.x);
    children.maxY0 = float4(hi0.y, hi1.y, hi2.y, hi3.y);
    children.maxY1 = float4(hi4.y, hi5.y, hi6.y, hi7.y);
    children.maxZ0 = float4(hi0.z, hi1.z, hi2.z, hi3.z);
    children.maxZ1 = float4(hi4.z, hi5.z, hi6.z, hi7.z);
    if (wide) *wide = children;
    bvh8StoreCompact(dst, children, float3(0.0f));
    if (local) bvh8StoreCompact(*local, children, origin);
    float3 aLo = min(min(lo0, lo1), min(lo2, lo3));
    float3 bLo = min(min(lo4, lo5), min(lo6, lo7));
    float3 aHi = max(max(hi0, hi1), max(hi2, hi3));
    float3 bHi = max(max(hi4, hi5), max(hi6, hi7));
    outLo = min(aLo, bLo);
    outHi = max(aHi, bHi);
}

// Frame origin and origin-relative compact tree follow the ordinary compact and wide trees.
inline size_t bvh8FrameSlot(constant Bvh8Params& u) {
    size_t total = bvh8NodeCount(u);
    return (total * sizeof(Bvh8Node) + (total - u.levelCount[0]) * sizeof(Bvh8WideChildren)) / sizeof(float4);
}

// 512 threads/tg: builds L0 (64 nodes) + L1 (8 nodes) + L2 (1 node) + packs pos4 in 1 single dispatch!
kernel void bvh8_refit_both_bottom(
    constant Bvh8Params& faceU [[buffer(0)]],
    constant Bvh8Params& edgeU [[buffer(1)]],
    device const float* pos [[buffer(2)]],
    device const uint4* faceVertsOrdered [[buffer(3)]],
    device const uint4* edgeVertsOrdered [[buffer(4)]],
    device Bvh8Node* faceNodes [[buffer(5)]],
    device Bvh8Node* edgeNodes [[buffer(6)]],
    device FcdBvhBounds* faceScratchOut [[buffer(7)]],
    device FcdBvhBounds* edgeScratchOut [[buffer(8)]],
    device float4* pos4Out [[buffer(9)]],
    device atomic_uint* pairCounts [[buffer(10)]],
    device const float4* prevPos4 [[buffer(11)]],
    device float4* predPos4Out [[buffer(12)]],
    device atomic_uint* fastFlag [[buffer(13)]],
    constant uint& refitFlags [[buffer(14)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    bool isSecondPass = (faceU.predictScale < 0.0f);
    bool skipPos4 = isSecondPass || ((refitFlags & FCD_BVH8_REFIT_SKIP_POS4) != 0u);
    bool preserveCnt = (refitFlags & FCD_BVH8_REFIT_PRESERVE_COUNTERS) != 0u;
    if (!isSecondPass && !preserveCnt && tgId == 0u && lid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }

    uint fTg = (faceU.primCount + 511u) >> 9u;
    uint eTg = (edgeU.primCount + 511u) >> 9u;

    if (tgId >= fTg + eTg) {
        uint v = (tgId - fTg - eTg) * 512u + lid;
        if (v < faceU.vertexCount) {
            uint o = v * 3u;
            float3 p = float3(pos[o], pos[o + 1u], pos[o + 2u]);
            if (!skipPos4) {
                pos4Out[v] = float4(p, 0.0f);
            }
#if BVH8_SWEPT
            bool currentPoseSecondPass = isSecondPass && (abs(faceU.predictScale) < 1.0e-20f);
            float pScale = currentPoseSecondPass ? 0.0f : abs(faceU.predictScale);
            if (pScale > 0.0f) {
                float3 dv = p - prevPos4[v].xyz;
                predPos4Out[v] = float4(p + dv * pScale, 0.0f);
                if (!isSecondPass) {
                    float fullMul = ((refitFlags & FCD_BVH8_REFIT_FULL_LOOKAHEAD) != 0u) ? pScale : (2.0f * pScale);
                    float3 dpFull = dv * fullMul;
                    if (dot(dpFull, dpFull) > 0.25f * faceU.queryRadiusSq) {
                        atomic_store_explicit(&fastFlag[0], 1u, memory_order_relaxed);
                    }
                }
            } else if (!currentPoseSecondPass) {
                predPos4Out[v] = float4(p, 0.0f);
            }
#endif
        }
        return;
    }

    threadgroup packed_float3 sLo[512];
    threadgroup packed_float3 sHi[512];
    threadgroup packed_float3 l0Lo[64];
    threadgroup packed_float3 l0Hi[64];
    threadgroup packed_float3 l1Lo[8];
    threadgroup packed_float3 l1Hi[8];

    bool isFace = (tgId < fTg);
    uint localTg = isFace ? tgId : (tgId - fTg);
    constant Bvh8Params& u = isFace ? faceU : edgeU;
    device Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    device Bvh8WideChildren* wide = reinterpret_cast<device Bvh8WideChildren*>(nodes + bvh8NodeCount(u));
    device FcdBvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    device float4* frame = reinterpret_cast<device float4*>(nodes) + bvh8FrameSlot(u);
    float3 reference = bvhReadV3(pos, 0u);
    // A non-finite vertex 0 leaves the frame at zero, which selects the world bounds. The bit test
    // is needed because fast math may assume that comparisons never see a NaN.
    bool farReference = !bvh8NonFinite3(reference) && any(abs(reference) * 0x1p-10f >= u.queryRadius);
    float3 origin = farReference ? rint(reference) : float3(0.0f);
    if (localTg == 0u && lid == 0u) frame[0] = float4(origin, 0.0f);
    device Bvh8Node* localNodes = any(origin != 0.0f) ? reinterpret_cast<device Bvh8Node*>(frame + 1) : nullptr;
    uint idx = localTg * 512u + lid;
    float3 lo(INFINITY), hi(-INFINITY);
    if (idx < u.primCount) {
        if (isFace) {
            uint4 fv = faceVertsOrdered[idx];
            float3 a = bvhReadV3(pos, fv.x);
            float3 b = bvhReadV3(pos, fv.y);
            float3 c = bvhReadV3(pos, fv.z);
#if BVH8_SWEPT
            float pScale = (isSecondPass && abs(u.predictScale) < 1.0e-20f) ? 0.0f : abs(u.predictScale);
            if (pScale > 0.0f) {
                a += (a - prevPos4[fv.x].xyz) * pScale;
                b += (b - prevPos4[fv.y].xyz) * pScale;
                c += (c - prevPos4[fv.z].xyz) * pScale;
            }
#endif
            lo = min(a, min(b, c));
            hi = max(a, max(b, c));
            // An inverted box hides a face with a non-finite vertex from every query.
            if (bvh8NonFinite3(a) || bvh8NonFinite3(b) || bvh8NonFinite3(c)) { lo = float3(INFINITY); hi = float3(-INFINITY); }
        } else {
            uint4 ev = edgeVertsOrdered[idx];
            float3 a = bvhReadV3(pos, ev.x);
            float3 b = bvhReadV3(pos, ev.y);
#if BVH8_SWEPT
            float pScale = (isSecondPass && abs(u.predictScale) < 1.0e-20f) ? 0.0f : abs(u.predictScale);
            if (pScale > 0.0f) {
                a += (a - prevPos4[ev.x].xyz) * pScale;
                b += (b - prevPos4[ev.y].xyz) * pScale;
            }
#endif
            lo = min(a, b);
            hi = max(a, b);
            if (bvh8NonFinite3(a) || bvh8NonFinite3(b)) { lo = float3(INFINITY); hi = float3(-INFINITY); }
        }
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < 64u) {
        uint n0 = localTg * 64u + lid;
        float3 uLo(INFINITY), uHi(-INFINITY);
        if (n0 < u.levelCount[0]) {
            uint node = u.levelOffset[0] + n0;
            bvh8PackNodeP(nodes[node], nullptr, sLo, sHi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (u.numLevels > 1u && lid < 8u) {
        uint n1 = localTg * 8u + lid;
        float3 uLo(INFINITY), uHi(-INFINITY);
        if (n1 < u.levelCount[1]) {
            uint node = u.levelOffset[1] + n1;
            bvh8PackNodeP(nodes[node], wide + (node - u.levelCount[0]), l0Lo, l0Hi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (u.numLevels > 2u && lid == 0u) {
        if (localTg < u.levelCount[2]) {
            float3 rLo, rHi;
            uint node = u.levelOffset[2] + localTg;
            bvh8PackNodeP(nodes[node], wide + (node - u.levelCount[0]), l1Lo, l1Hi, 0u, rLo, rHi, origin, localNodes ? localNodes + node : nullptr);
            scratchOut[localTg].loX = rLo.x; scratchOut[localTg].loY = rLo.y; scratchOut[localTg].loZ = rLo.z;
            scratchOut[localTg].hiX = rHi.x; scratchOut[localTg].hiY = rHi.y; scratchOut[localTg].hiZ = rHi.z;
        }
    }
}

// 512 threads/tg: each group builds one complete 512 -> 64 -> 8 -> 1 subtree (L3 + L4 + L5) in 1 pass.
kernel void bvh8_refit_both_upper(
    constant Bvh8Params& faceU [[buffer(0)]],
    constant Bvh8Params& edgeU [[buffer(1)]],
    constant Bvh4BothUpperParams& up [[buffer(2)]],
    device const FcdBvhBounds* faceScratchIn [[buffer(3)]],
    device const FcdBvhBounds* edgeScratchIn [[buffer(4)]],
    device Bvh8Node* faceNodes [[buffer(5)]],
    device Bvh8Node* edgeNodes [[buffer(6)]],
    device FcdBvhBounds* faceScratchOut [[buffer(7)]],
    device FcdBvhBounds* edgeScratchOut [[buffer(8)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    bool isFace = (tgId < up.faceTgCount);
    uint localTg = isFace ? tgId : (tgId - up.faceTgCount);
    uint inCount = isFace ? up.faceInCount : up.edgeInCount;
    constant Bvh8Params& u = isFace ? faceU : edgeU;
    device const FcdBvhBounds* scratchIn = isFace ? faceScratchIn : edgeScratchIn;
    device Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    device Bvh8WideChildren* wide = reinterpret_cast<device Bvh8WideChildren*>(nodes + bvh8NodeCount(u));
    device FcdBvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    threadgroup packed_float3 sLo[512];
    threadgroup packed_float3 sHi[512];
    threadgroup packed_float3 l0Lo[64];
    threadgroup packed_float3 l0Hi[64];
    threadgroup packed_float3 l1Lo[8];
    threadgroup packed_float3 l1Hi[8];

    device float4* frame = reinterpret_cast<device float4*>(nodes) + bvh8FrameSlot(u);
    float3 origin = frame[0].xyz;
    device Bvh8Node* localNodes = any(origin != 0.0f) ? reinterpret_cast<device Bvh8Node*>(frame + 1) : nullptr;
    uint idx = localTg * 512u + lid;
    float3 lo(INFINITY), hi(-INFINITY);
    if (idx < inCount) {
        FcdBvhBounds b = scratchIn[idx];
        lo = float3(b.loX, b.loY, b.loZ);
        hi = float3(b.hiX, b.hiY, b.hiZ);
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lvl0 = up.startLevel;
    if (lvl0 < u.numLevels && lid < 64u) {
        uint n0 = localTg * 64u + lid;
        float3 uLo(INFINITY), uHi(-INFINITY);
        if (n0 < u.levelCount[lvl0]) {
            uint node = u.levelOffset[lvl0] + n0;
            bvh8PackNodeP(nodes[node], wide + (node - u.levelCount[0]), sLo, sHi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lvl1 = lvl0 + 1u;
    if (lvl1 < u.numLevels && lid < 8u) {
        uint n1 = localTg * 8u + lid;
        float3 uLo(INFINITY), uHi(-INFINITY);
        if (n1 < u.levelCount[lvl1]) {
            uint node = u.levelOffset[lvl1] + n1;
            bvh8PackNodeP(nodes[node], wide + (node - u.levelCount[0]), l0Lo, l0Hi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lvl2 = lvl0 + 2u;
    if (lvl2 < u.numLevels && lid == 0u) {
        if (localTg < u.levelCount[lvl2]) {
            float3 rLo, rHi;
            uint node = u.levelOffset[lvl2] + localTg;
            bvh8PackNodeP(nodes[node], wide + (node - u.levelCount[0]), l1Lo, l1Hi, 0u, rLo, rHi, origin, localNodes ? localNodes + node : nullptr);
            scratchOut[localTg].loX = rLo.x; scratchOut[localTg].loY = rLo.y; scratchOut[localTg].loZ = rLo.z;
            scratchOut[localTg].hiX = rHi.x; scratchOut[localTg].hiY = rHi.y; scratchOut[localTg].hiZ = rHi.z;
        }
    }
}

kernel void bvh8_check_pred_cfl(
    constant Bvh8Params& faceU [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const float4* predPos4 [[buffer(2)]],
    device atomic_uint* fastFlag [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= faceU.vertexCount) return;
    float3 p = bvhReadV3(pos, tid);
    float3 pred = predPos4[tid].xyz;
    float3 err = p - pred;
    if (bvh8NonFinite3(p) || bvh8NonFinite3(pred) ||
        dot(err, err) > FCD_BVH8_PRED_CFL_R2_SCALE * faceU.queryRadiusSq) {
        atomic_store_explicit(&fastFlag[0], 1u, memory_order_relaxed);
    }
}

kernel void bvh8_prepare_cfl_indirect(
    constant Bvh8CflIndirectParams& cflU [[buffer(0)]],
    device atomic_uint* fastFlag [[buffer(1)]],
    device uint4* indirectArgs [[buffer(2)]]
) {
    uint fast = atomic_load_explicit(&fastFlag[0], memory_order_relaxed);
    atomic_store_explicit(&fastFlag[0], 0u, memory_order_relaxed);
    indirectArgs[0] = uint4(fast ? cflU.bottomTg : 0u, 1u, 1u, 0u);
    indirectArgs[1] = uint4(fast ? cflU.upper0Tg : 0u, 1u, 1u, 0u);
    indirectArgs[2] = uint4(fast ? cflU.upper1Tg : 0u, 1u, 1u, 0u);
    indirectArgs[3] = uint4(fast ? cflU.queryTg  : 0u, 1u, 1u, 0u);
}

// At large world coordinates a half-precision ULP can exceed the query radius.
struct Bvh8WideQuery {
    float3 lo, hi;
};

inline Bvh8WideQuery bvh8WideQuery(float3 lo, float3 hi, float radius) {
    float3 magnitude = max(abs(lo), abs(hi));
    float scale = max(magnitude.x, max(magnitude.y, magnitude.z));
    // Allow for FP32 roundoff in the query bounds and the narrow phase.
    float pad = radius + scale * (8.0f * 0x1p-23f);
    return {lo - pad, hi + pad};
}

inline uint bvh8FilterChildren(uint mask, Bvh8WideQuery query, device const Bvh8Node* nodes,
                               constant Bvh8Params& u, uint level, uint index) {
    if (mask == 0u) return 0u;
    device const Bvh8WideChildren* wide = reinterpret_cast<device const Bvh8WideChildren*>(nodes + bvh8NodeCount(u));
    device const Bvh8WideChildren& n = wide[u.levelOffset[level] + index - u.levelCount[0]];
    bool4 a = (n.minX0 <= query.hi.x) & (n.maxX0 >= query.lo.x) &
              (n.minY0 <= query.hi.y) & (n.maxY0 >= query.lo.y) &
              (n.minZ0 <= query.hi.z) & (n.maxZ0 >= query.lo.z);
    bool4 b = (n.minX1 <= query.hi.x) & (n.maxX1 >= query.lo.x) &
              (n.minY1 <= query.hi.y) & (n.maxY1 >= query.lo.y) &
              (n.minZ1 <= query.hi.z) & (n.maxZ1 >= query.lo.z);
    uint4 bits = select(uint4(0), uint4(1, 2, 4, 8), a) | select(uint4(0), uint4(16, 32, 64, 128), b);
    return mask & (bits.x | bits.y | bits.z | bits.w);
}

// The compact traversal visits its lowest hit first, then its remaining hits in
// descending order. Removing that first hit must not promote the next-lowest one.
template<bool filtered>
inline uint bvh8TakeFirstChild(thread uint& mask, uint original) {
    uint first = ctz(mask);
    if (filtered && first != ctz(original)) {
        first = 31u - clz(mask);
        mask ^= 1u << first;
    } else {
        mask &= mask - 1u;
    }
    return first;
}

constant bool BVH8_BOX_TEST [[function_constant(0)]];

inline float3 bvh8BoxPad(float3 lo, float3 hi, float radius) {
    float3 m = max(max(abs(lo), abs(hi)), float3(radius));
    return float3(radius) + max(m * 1.0e-6f, float3(1.0e-12f));
}

inline void bvh8SetBoxBounds(float3 lo, float3 hi, float radius, thread half3& loH, thread half3& hiH) {
    float3 pad = bvh8BoxPad(lo, hi, radius);
    loH = bvh4RoundDownHalf3(lo - pad);
    hiH = bvh4RoundUpHalf3(hi + pad);
}

inline void bvh8UpdateBox(
    bool useLocal, float3 loE, float3 hiE, float3 loL, float3 hiL, float radius,
    thread half3& worldLo, thread half3& worldHi, thread half3& loH, thread half3& hiH
) {
    bvh8SetBoxBounds(loE, hiE, radius, worldLo, worldHi);
    if (useLocal) {
        bvh8SetBoxBounds(loL, hiL, radius, loH, hiH);
    } else {
        loH = worldLo;
        hiH = worldHi;
    }
}

inline uint bvh8BoxHitsStream(device const Bvh8Node* nd, half3 loH, half3 hiH) {
    bool4 h0 = (nd->minX0 <= hiH.x) & (nd->maxX0 >= loH.x)
             & (nd->minY0 <= hiH.y) & (nd->maxY0 >= loH.y)
             & (nd->minZ0 <= hiH.z) & (nd->maxZ0 >= loH.z);
    bool4 h1 = (nd->minX1 <= hiH.x) & (nd->maxX1 >= loH.x)
             & (nd->minY1 <= hiH.y) & (nd->maxY1 >= loH.y)
             & (nd->minZ1 <= hiH.z) & (nd->maxZ1 >= loH.z);
    return uint(h0.x) | (uint(h0.y) << 1u) | (uint(h0.z) << 2u) | (uint(h0.w) << 3u)
         | (uint(h1.x) << 4u) | (uint(h1.y) << 5u) | (uint(h1.z) << 6u) | (uint(h1.w) << 7u);
}

inline uint bvh8CompactHitsStream(device const Bvh8Node* nd, half3 loH, half3 hiH, half r2H) {
    half4 g = max(max(nd->minX0 - hiH.x, loH.x - nd->maxX0), half4(0.0h));
    half4 d2 = g * g;
    g = max(max(nd->minY0 - hiH.y, loH.y - nd->maxY0), half4(0.0h));
    d2 = fma(g, g, d2);
    g = max(max(nd->minZ0 - hiH.z, loH.z - nd->maxZ0), half4(0.0h));
    d2 = fma(g, g, d2);
    // A padded child (min=+inf, max=-inf) or one with NaN bounds is never a candidate: max() has
    // turned its gap to 0 for a NaN query, and descending into it walks past the node array.
    bool4 ok = nd->minX0 <= nd->maxX0;
    uint mask = uint(ok.x && d2.x <= r2H) | (uint(ok.y && d2.y <= r2H) << 1u) | (uint(ok.z && d2.z <= r2H) << 2u) | (uint(ok.w && d2.w <= r2H) << 3u);

    g = max(max(nd->minX1 - hiH.x, loH.x - nd->maxX1), half4(0.0h));
    d2 = g * g;
    g = max(max(nd->minY1 - hiH.y, loH.y - nd->maxY1), half4(0.0h));
    d2 = fma(g, g, d2);
    g = max(max(nd->minZ1 - hiH.z, loH.z - nd->maxZ1), half4(0.0h));
    d2 = fma(g, g, d2);
    ok = nd->minX1 <= nd->maxX1;
    mask |= (uint(ok.x && d2.x <= r2H) << 4u) | (uint(ok.y && d2.y <= r2H) << 5u) | (uint(ok.z && d2.z <= r2H) << 6u) | (uint(ok.w && d2.w <= r2H) << 7u);
    return mask;
}

// Same FP16 test (Apple GPUs run half at full rate), also returning each child's lower-bound
// box distance for closest-child-first descent and the leaf crease reject.
inline uint bvh8CompactHitsStreamD2(device const Bvh8Node* nd, half3 loH, half3 hiH, half r2H, thread float* cd2) {
    half4 g = max(max(nd->minX0 - hiH.x, loH.x - nd->maxX0), half4(0.0h));
    half4 d2 = g * g;
    g = max(max(nd->minY0 - hiH.y, loH.y - nd->maxY0), half4(0.0h));
    d2 = fma(g, g, d2);
    g = max(max(nd->minZ0 - hiH.z, loH.z - nd->maxZ0), half4(0.0h));
    d2 = fma(g, g, d2);
    // A padded child (min=+inf, max=-inf) or one with NaN bounds is never a candidate: max() has
    // turned its gap to 0 for a NaN query, and descending into it walks past the node array.
    bool4 ok = nd->minX0 <= nd->maxX0;
    uint mask = uint(ok.x && d2.x <= r2H) | (uint(ok.y && d2.y <= r2H) << 1u) | (uint(ok.z && d2.z <= r2H) << 2u) | (uint(ok.w && d2.w <= r2H) << 3u);
    cd2[0] = float(d2.x); cd2[1] = float(d2.y); cd2[2] = float(d2.z); cd2[3] = float(d2.w);

    g = max(max(nd->minX1 - hiH.x, loH.x - nd->maxX1), half4(0.0h));
    d2 = g * g;
    g = max(max(nd->minY1 - hiH.y, loH.y - nd->maxY1), half4(0.0h));
    d2 = fma(g, g, d2);
    g = max(max(nd->minZ1 - hiH.z, loH.z - nd->maxZ1), half4(0.0h));
    d2 = fma(g, g, d2);
    ok = nd->minX1 <= nd->maxX1;
    mask |= (uint(ok.x && d2.x <= r2H) << 4u) | (uint(ok.y && d2.y <= r2H) << 5u) | (uint(ok.z && d2.z <= r2H) << 6u) | (uint(ok.w && d2.w <= r2H) << 7u);
    cd2[4] = float(d2.x); cd2[5] = float(d2.y); cd2[6] = float(d2.z); cd2[7] = float(d2.w);
    return mask;
}

// Closest-child-first: the set bit with the smallest box distance (ties -> lowest index).
inline uint bvh8ArgMinChild(uint mask, thread const float* cd2) {
    uint best = ctz(mask);
    float bestD2 = INFINITY;
    for (uint c = 0u; c < 8u; c++) {
        bool take = ((mask >> c) & 1u) != 0u && cd2[c] < bestD2;
        bestD2 = take ? cd2[c] : bestD2;
        best = take ? c : best;
    }
    return best;
}

// Clear leaf bits for primitives already seeded into topSlot during warm start.
inline void bvh8ClearWarmSlots(thread uint& mask, uint pBase, thread const uint* topSlot) {
    #pragma unroll
    for (uint k = 0u; k < BVH8_TOP_K; k++) {
        uint diff = topSlot[k] - pBase;
        mask &= ~((diff < 8u) ? (1u << diff) : 0u);
    }
}

#if BVH8_SWEPT
// Each pose already has unique partners for this owner. The midpoint output
// survives the refit, so only endpoint partners absent from its span need slots.
inline uint bvh8RemoveMidpointPartners(thread uint* ids, uint count, device const uint* partners, uint2 span) {
    if (count == 0u || span.y == 0u) return count;
    uint previous[BVH8_TOP_K];
    for (uint i = 0; i < span.y; ++i) previous[i] = partners[span.x + i];
    uint kept = 0u;
    for (uint i = 0; i < count; ++i) {
        uint id = ids[i];
        bool found = false;
        for (uint j = 0; j < span.y; ++j) found |= (previous[j] == id);
        if (!found) ids[kept++] = id;
    }
    return kept;
}
#endif

// Match the original stack's sibling order while keeping one byte per level.
// The implicit eight-way tree stores the ancestor path in the node index.
inline void bvh8PopTrail(thread ulong& trail, thread uint& level, thread uint& index) {
    uint nextLevel = uint(ctz(trail)) >> 3u;
    uint siblings = uint(trail >> (nextLevel * 8u)) & 0xFFu;
    uint child = 31u - clz(siblings);
    trail &= ~(1ul << (nextLevel * 8u + child));
    index = ((index >> (3u * (nextLevel - level))) & ~7u) | child;
    level = nextLevel;
}

// After visiting a leaf, bvh8PopTrail would take the highest pending sibling
// from the low byte. Take just that sibling now, leaving all ancestors intact.
inline bool bvh8TakeSibling(thread ulong& trail, uint leaf, thread uint& sibling) {
    uint pending = uint(trail) & 0xffu;
    if (pending == 0u) return false;
    uint child = 31u - clz(pending);
    trail ^= ulong(1u << child);
    sibling = (leaf & ~7u) | child;
    return true;
}

template<bool boxTest>
inline uint bvh8VtLeafMask(device const Bvh8Node* node, half3 loH, half3 hiH, half r2H, thread uint& creaseFar) {
    creaseFar = 0u;
    if (boxTest) return bvh8BoxHitsStream(node, loH, hiH);
    float cd2[8];
    uint mask = bvh8CompactHitsStreamD2(node, loH, hiH, r2H, cd2);
    // Box distance lower-bounds triangle distance. The margin covers FP16 subnormal
    // rounding near the crease radius and the rounding of a relative query point.
    for (uint c = 0u; c < 8u; c++) {
        creaseFar |= (cd2[c] > BVH_CREASE_R2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS) ? (1u << c) : 0u;
    }
    return mask;
}

template<bool boxTest>
inline uint bvh8EeLeafMask(device const Bvh8Node* node, device const uint4* ids, uint origE,
                           half3 loH, half3 hiH, half r2H) {
    uint mask = boxTest ? bvh8BoxHitsStream(node, loH, hiH)
                        : bvh8CompactHitsStream(node, loH, hiH, r2H);
    // Leaf IDs are zero-padded. Strict ownership also rejects every slot
    // before firstCandidate, including on the relative-coordinate path.
    uint4 bits = select(uint4(0), uint4(1, 2, 4, 8), ids[0] > origE)
               | select(uint4(0), uint4(16, 32, 64, 128), ids[1] > origE);
    return mask & (bits.x | bits.y | bits.z | bits.w);
}

template<bool filterWide, bool localEdges = false, bool boxTest = false>
inline void bvh8QueryBoth(
    constant Bvh8Params& faceU,
    constant Bvh8Params& edgeU,
    constant uint& vtTgCount,
    device const float4* pos4,
    device const uint* vertOrder,
    device const uint4* faceVertsOrdered,
    device const uint4* edgeVertsOrdered,
    device const Bvh8Node* faceNodes,
    device const Bvh8Node* edgeNodes,
    device atomic_uint* pairCounts,
    device uint* vtPairV,
    device uint* vtPairF,
    device uint* eePair0,
    device uint* eePair1,
    device const uint4* vertAdj8,
    device const uint4* edgeChildMaxIDs,
    device uint* prevVt,
    device uint* prevEe,
    uint warmStart,
    device uint2* sweptRanges,
    device atomic_uint* fastFlag,
    uint tgId,
    uint lid,
    uint tgSize, float3 origin = float3(0.0f)
) {
    constexpr uint TOP_K = BVH8_TOP_K;
    ulong trail = 0ul;
    uint topId[TOP_K];
    uint topSlot[TOP_K];
    float topD2[TOP_K];
    uint topCnt = 0u;
    uint worstIdx = 0u;
#if BVH8_SWEPT
    bool midpoint = faceU.predictScale > 0.0f && atomic_load_explicit(fastFlag, memory_order_relaxed) != 0u;
    bool endpoint = faceU.predictScale < 0.0f;
#endif

    if (!localEdges && tgId < vtTgCount) {
        uint tid = tgId * tgSize + lid;
        bool active = (tid < faceU.vertexCount);
        uint v = active ? vertOrder[tid] : 0u;
        float3 p = active ? pos4[v].xyz : float3(0.0f);
        bool finiteQuery = !bvh8NonFinite3(p);
        float r2 = faceU.queryRadiusSq;
        half3 loH, hiH, leafLo, leafHi;
        half r2H = half(0.0h);
        // Far from zero the FP32 filter keeps internal nodes tight, but FP16 leaf bounds are coarse.
        // Test leaves in the frame of the relative tree when the vertex fits its resolution. Within 512
        // of the frame the subtraction rounds by at most 2^-16, which the search margins cover.
        device const Bvh8Node* leafNodes = faceNodes;
        float3 pLeaf = p;
        bool localFaces = false;
        if (filterWide) {
            device const float4* faceFrame = reinterpret_cast<device const float4*>(faceNodes) + bvh8FrameSlot(faceU);
            float3 faceOrigin = faceFrame[0].xyz;
            localFaces = any(faceOrigin != 0.0f)
                      && all(abs(p - faceOrigin) < min(faceU.queryRadius * 1024.0f, 512.0f))
                      && any(abs(p) * 0x1p-10f >= faceU.queryRadius);
            if (localFaces) {
                leafNodes = reinterpret_cast<device const Bvh8Node*>(faceFrame + 1);
                pLeaf = p - faceOrigin;
            }
        }
        if (boxTest) {
            bvh8UpdateBox(localFaces, p, p, pLeaf, pLeaf, faceU.queryRadius, loH, hiH, leafLo, leafHi);
        } else {
            loH = bvh4RoundDownHalf3(p);
            hiH = bvh4RoundUpHalf3(p);
            leafLo = bvh4RoundDownHalf3(pLeaf);
            leafHi = bvh4RoundUpHalf3(pLeaf);
            r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
        }

        Bvh8WideQuery wideQuery = bvh8WideQuery(p, p, faceU.queryRadius);
        uint curLvl = faceU.numLevels - 1u;
        uint curIdx = 0u;
        // Without faces no refit runs, and the zero-filled root would accept every slot.
        bool hasNode = active && finiteQuery && faceU.primCount != 0u;
        bool hasWarm = false;
        uint prevCnt = 0u;
        bool topChanged = false;

        if (active && finiteQuery && warmStart != 0u) {
            size_t vtStride = size_t(faceU.vertexCount);
            for (uint i = 0u; i < TOP_K; i++) {
                uint sl = prevVt[size_t(i) * vtStride + tid];
                if (sl == 0xFFFFFFFFu) break;
                prevCnt++;
                uint4 fv = faceVertsOrdered[sl];
                uint a = fv.x, b = fv.y, cc = fv.z;
                if (v == a || v == b || v == cc) continue;
                uint4 adj0 = vertAdj8[v * 2u];
                uint4 adj1 = vertAdj8[v * 2u + 1u];
                bool isAdj = any(adj0 == a) || any(adj1 == a) || any(adj0 == b) || any(adj1 == b) || any(adj0 == cc) || any(adj1 == cc);
                float d2 = bvhTriDistSqBounded(pos4[a].xyz, pos4[b].xyz, pos4[cc].xyz, p, r2);
                if (isAdj && d2 >= BVH_CREASE_R2) continue;
                if (d2 < r2) {
                    // Warm slots skip the refit boxes, which hide faces with a non-finite vertex.
                    if (bvh8NonFinite3(pos4[a].xyz) || bvh8NonFinite3(pos4[b].xyz) || bvh8NonFinite3(pos4[cc].xyz)) continue;
                    topId[topCnt] = fv.w;
                    topSlot[topCnt] = sl;
                    topD2[topCnt] = d2;
                    topCnt++;
                }
            }
            hasWarm = (topCnt > 0u);
            if (hasWarm) {
                for (uint i = topCnt; i < TOP_K; i++) topSlot[i] = 0xFFFFFFFFu;
            }
            if (topCnt == TOP_K) {
                worstIdx = bvh8WorstIdx(topD2, r2);
                if (r2 == 0.0f) {
                    hasNode = false;
                } else {
                    if (boxTest) {
                        float r = sqrt(r2);
                        bvh8UpdateBox(localFaces, p, p, pLeaf, pLeaf, r, loH, hiH, leafLo, leafHi);
                        if (filterWide) wideQuery = bvh8WideQuery(p, p, r);
                    } else {
                        r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
                        if (filterWide) wideQuery = bvh8WideQuery(p, p, sqrt(r2));
                    }
                }
            }
        }

        // A query vertex has the same one-ring across all visited leaves.
        bool adjLoaded = false;
        uint4 adj0 = uint4(0xFFFFFFFFu), adj1 = uint4(0xFFFFFFFFu);
        // As in EE, park lanes at leaves until the SIMD group finishes descent.
        while (simd_any(hasNode)) {
            while (simd_any(hasNode && curLvl != 0u)) {
                if (hasNode && curLvl != 0u) {
                    uint idx = faceU.levelOffset[curLvl] + curIdx;
                    float cd2[8];
                    uint mask = boxTest
                        ? bvh8BoxHitsStream(faceNodes + idx, loH, hiH)
                        : bvh8CompactHitsStreamD2(faceNodes + idx, loH, hiH, r2H, cd2);
                    uint original = mask;
                    if (filterWide) mask = bvh8FilterChildren(mask, wideQuery, faceNodes, faceU, curLvl, curIdx);
                    if (mask != 0u) {
                        uint nextLvl = curLvl - 1u;
                        uint cBase = curIdx << 3u;
                        uint firstC;
                        if (!filterWide && !boxTest) {
                            // Unfiltered distance test: descend into the nearest child first so the
                            // Top-K radius shrinks early. Filtered/box paths keep the first-child rule.
                            firstC = bvh8ArgMinChild(mask, cd2);
                            mask &= ~(1u << firstC);
                        } else {
                            firstC = bvh8TakeFirstChild<filterWide>(mask, original);
                        }
                        if (mask != 0u) {
                            trail |= ulong(mask) << (nextLvl * 8u);
                        }
                        curLvl = nextLvl;
                        curIdx = cBase + firstC;
                    } else if (trail != 0ul) {
                        bvh8PopTrail(trail, curLvl, curIdx);
                    } else {
                        hasNode = false;
                    }
                }
            }
            if (hasNode) {
                // Pack two consecutive leaf masks in visit order. The second
                // mask may be wider if the first shrinks r2. Each exact test
                // below still uses the current cutoff and the original tie order.
                uint sibling = 0u, far0, far1 = 0u;
                uint mask = bvh8VtLeafMask<boxTest>(leafNodes + curIdx, leafLo, leafHi, r2H, far0);
                if (hasWarm && mask != 0u) bvh8ClearWarmSlots(mask, curIdx << 3u, topSlot);
                if (bvh8TakeSibling(trail, curIdx, sibling)) {
                    uint extra = bvh8VtLeafMask<boxTest>(leafNodes + sibling, leafLo, leafHi, r2H, far1);
                    if (hasWarm && extra != 0u) bvh8ClearWarmSlots(extra, sibling << 3u, topSlot);
                    mask |= extra << 8u;
                }
                if (mask != 0u) {
                    while (mask != 0u) {
                        uint bit = ctz(mask);
                        mask &= mask - 1u;
                        uint c = bit & 7u;
                        uint pBase = (bit < 8u ? curIdx : sibling) << 3u;
                        uint creaseFar = bit < 8u ? far0 : far1;
                        uint4 fv = faceVertsOrdered[pBase + c];
                        uint a = fv.x, b = fv.y, cc = fv.z;
                        if (v == a || v == b || v == cc) continue;
                        if (!adjLoaded) {
                            adj0 = vertAdj8[v * 2u];
                            adj1 = vertAdj8[v * 2u + 1u];
                            adjLoaded = true;
                        }
                        bool isAdj = any(adj0 == a) || any(adj1 == a) || any(adj0 == b) || any(adj1 == b) || any(adj0 == cc) || any(adj1 == cc);
                        if (isAdj && ((creaseFar >> c) & 1u) != 0u) continue;
                        float d2 = bvhTriDistSqBounded(pos4[a].xyz, pos4[b].xyz, pos4[cc].xyz, p, r2);
                        // Keep 1-ring pairs inside the crease radius, as StKnn.metal and the oracle do.
                        if (isAdj && d2 >= BVH_CREASE_R2) continue;
                        if (d2 < r2) {
                            topChanged = true;
                            if (topCnt < TOP_K) {
                                topId[topCnt] = fv.w;
                                topSlot[topCnt] = pBase + c;
                                topD2[topCnt] = d2;
                                topCnt++;
                                if (topCnt == TOP_K) {
                                    worstIdx = bvh8WorstIdx(topD2, r2);
                                    if (boxTest) {
                                        float r = sqrt(r2);
                                        bvh8UpdateBox(localFaces, p, p, pLeaf, pLeaf, r, loH, hiH, leafLo, leafHi);
                                        if (filterWide) wideQuery = bvh8WideQuery(p, p, r);
                                    } else {
                                        r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
                                        if (filterWide) wideQuery = bvh8WideQuery(p, p, sqrt(r2));
                                    }
                                }
                            } else {
                                topId[worstIdx] = fv.w;
                                topSlot[worstIdx] = pBase + c;
                                topD2[worstIdx] = d2;
                                worstIdx = bvh8WorstIdx(topD2, r2);
                                if (boxTest) {
                                    float r = sqrt(r2);
                                    bvh8UpdateBox(localFaces, p, p, pLeaf, pLeaf, r, loH, hiH, leafLo, leafHi);
                                    if (filterWide) wideQuery = bvh8WideQuery(p, p, r);
                                } else {
                                    r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
                                    if (filterWide) wideQuery = bvh8WideQuery(p, p, sqrt(r2));
                                }
                            }
                        }
                    }
                }
                if (trail != 0ul) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }

        if (active && warmStart != 0u && (topChanged || topCnt != prevCnt)) {
            size_t vtStride = size_t(faceU.vertexCount);
            for (uint i = 0u; i < topCnt; i++) prevVt[size_t(i) * vtStride + tid] = topSlot[i];
            if (topCnt < TOP_K) prevVt[size_t(topCnt) * vtStride + tid] = 0xFFFFFFFFu;
        }

#if BVH8_SWEPT
        if (active && endpoint) {
            topCnt = bvh8RemoveMidpointPartners(topId, topCnt, vtPairF, sweptRanges[tid]);
        }
#endif
        uint simdTotal = simd_sum(topCnt);
        uint baseSlot = 0u;
        if (simdTotal > 0u) {
            if (simd_is_first()) {
                baseSlot = atomic_fetch_add_explicit(&pairCounts[0], simdTotal, memory_order_relaxed);
            }
            baseSlot = simd_broadcast_first(baseSlot) + simd_prefix_exclusive_sum(topCnt);
            for (uint i = 0u; i < topCnt; i++) {
                uint s = baseSlot + i;
                if (s < faceU.maxPairs) { vtPairV[s] = v; vtPairF[s] = topId[i]; }
            }
        }
#if BVH8_SWEPT
        if (active && midpoint) {
            uint begin = min(baseSlot, faceU.maxPairs);
            sweptRanges[tid] = uint2(begin, min(topCnt, faceU.maxPairs - begin));
        }
#endif
    } else {
        uint qIdx = (tgId - vtTgCount) * tgSize + lid;
        bool active = (qIdx < edgeU.primCount);
        uint4 ev = active ? edgeVertsOrdered[qIdx] : uint4(0u);
        uint u0 = ev.x, u1 = ev.y, origE = ev.z;
        float3 p0 = active ? pos4[u0].xyz : float3(0.0f);
        float3 p1 = active ? pos4[u1].xyz : float3(0.0f);
        uint firstCandidate = ev.w;
        float3 d1 = p1 - p0;
        float aLen2 = dot(d1, d1);
        float invA = fcd_edge_inv_len_sq(aLen2);
        float3 loE = min(p0, p1);
        float3 hiE = max(p0, p1);
        float3 loL = localEdges ? (loE - origin) : loE;
        float3 hiL = localEdges ? (hiE - origin) : hiE;
        half3 worldLo, worldHi, loH, hiH;
        float r2 = edgeU.queryRadiusSq;
        half r2H = half(0.0h);
        if (boxTest) {
            bvh8UpdateBox(localEdges, loE, hiE, loL, hiL, edgeU.queryRadius, worldLo, worldHi, loH, hiH);
        } else {
            worldLo = bvh4RoundDownHalf3(loE);
            worldHi = bvh4RoundUpHalf3(hiE);
            loH = localEdges ? bvh4RoundDownHalf3(loL) : worldLo;
            hiH = localEdges ? bvh4RoundUpHalf3(hiL) : worldHi;
            r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
        }

        Bvh8WideQuery wideQuery = bvh8WideQuery(loE, hiE, edgeU.queryRadius);
        uint curLvl = edgeU.numLevels - 1u;
        uint curIdx = 0u;
        // A non-finite endpoint yields no pairs and never traverses.
        bool finiteQuery = !bvh8NonFinite3(p0) && !bvh8NonFinite3(p1);
        bool hasNode = active && finiteQuery;

        // The query endpoints and their one-ring neighbors are fixed across all leaves.
        uint4 adj00 = vertAdj8[u0 * 2u], adj01 = vertAdj8[u0 * 2u + 1u];
        uint4 adj10 = vertAdj8[u1 * 2u], adj11 = vertAdj8[u1 * 2u + 1u];

        bool hasWarm = false;
        uint prevCnt = 0u;
        bool topChanged = false;

        if (active && finiteQuery && warmStart != 0u) {
            size_t eeStride = size_t(edgeU.primCount);
            for (uint i = 0u; i < TOP_K; i++) {
                uint sl = prevEe[size_t(i) * eeStride + qIdx];
                if (sl == 0xFFFFFFFFu) break;
                prevCnt++;
                uint4 ov = edgeVertsOrdered[sl];
                if (ov.z <= origE) continue;
                uint v0 = ov.x, v1 = ov.y;
                if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                float d2 = bvhEdgeDistSqFast(p0, d1, aLen2, invA, pos4[v0].xyz, pos4[v1].xyz);
                if (d2 >= BVH_CREASE_R2) {
                    bool4 nearV0 = (adj00 == v0) | (adj01 == v0) | (adj10 == v0) | (adj11 == v0);
                    bool4 nearV1 = (adj00 == v1) | (adj01 == v1) | (adj10 == v1) | (adj11 == v1);
                    if (any(nearV0 | nearV1)) continue;
                }
                if (d2 < r2) {
                    // Warm slots skip the refit boxes, which hide edges with a non-finite vertex.
                    if (bvh8NonFinite3(pos4[v0].xyz) || bvh8NonFinite3(pos4[v1].xyz)) continue;
                    topId[topCnt] = ov.z;
                    topSlot[topCnt] = sl;
                    topD2[topCnt] = d2;
                    topCnt++;
                }
            }
            hasWarm = (topCnt > 0u);
            if (hasWarm) {
                for (uint i = topCnt; i < TOP_K; i++) topSlot[i] = 0xFFFFFFFFu;
            }
            if (topCnt == TOP_K) {
                worstIdx = bvh8WorstIdx(topD2, r2);
                if (r2 == 0.0f) {
                    hasNode = false;
                } else {
                    if (boxTest) {
                        float r = sqrt(r2);
                        bvh8UpdateBox(localEdges, loE, hiE, loL, hiL, r, worldLo, worldHi, loH, hiH);
                        if (filterWide) wideQuery = bvh8WideQuery(loE, hiE, r);
                    } else {
                        r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
                        if (filterWide) wideQuery = bvh8WideQuery(loE, hiE, sqrt(r2));
                    }
                }
            }
        }

        device const float4* edgeFrame = reinterpret_cast<device const float4*>(edgeNodes) + bvh8FrameSlot(edgeU);
        device const Bvh8Node* queryNodes = localEdges ? reinterpret_cast<device const Bvh8Node*>(edgeFrame + 1) : edgeNodes;
        // Park lanes at leaves while their neighbors finish internal traversal.
        // Every lane participates in the votes, including inactive owners.
        while (simd_any(hasNode)) {
            while (simd_any(hasNode && curLvl != 0u)) {
                if (hasNode && curLvl != 0u) {
                    uint idx = edgeU.levelOffset[curLvl] + curIdx;
                    uint mask = boxTest
                        ? bvh8BoxHitsStream(queryNodes + idx, loH, hiH)
                        : bvh8CompactHitsStream(queryNodes + idx, loH, hiH, r2H);
                    uint cBase = curIdx << 3u;
                    uint minChild = firstCandidate >> (3u * curLvl);
                    if (minChild > cBase) {
                        uint skip = min(8u, minChild - cBase);
                        mask &= (0xFFu << skip);
                    }
                    uint original = mask;
                    if (localEdges && mask != 0u) {
                        // Preserve the original first child when the tighter mask removes siblings.
                        original = boxTest
                            ? bvh8BoxHitsStream(edgeNodes + idx, worldLo, worldHi)
                            : bvh8CompactHitsStream(edgeNodes + idx, worldLo, worldHi, r2H);
                        if (minChild > cBase) original &= 0xFFu << min(8u, minChild - cBase);
                        mask &= original;
                    } else if (!localEdges && filterWide) {
                        mask = bvh8FilterChildren(mask, wideQuery, edgeNodes, edgeU, curLvl, curIdx);
                    }
                    // All edges in an ineligible child would fail the leaf's ownership test.
                    uint internal = edgeU.levelOffset[curLvl] + curIdx - edgeU.levelCount[0];
                    uint4 m0 = edgeChildMaxIDs[internal * 2u];
                    uint4 m1 = edgeChildMaxIDs[internal * 2u + 1u];
                    uint4 bits = select(uint4(0), uint4(1, 2, 4, 8), m0 > origE)
                               | select(uint4(0), uint4(16, 32, 64, 128), m1 > origE);
                    mask &= bits.x | bits.y | bits.z | bits.w;
                    if (mask != 0u) {
                        uint nextLvl = curLvl - 1u;
                        uint firstC = bvh8TakeFirstChild<true>(mask, original);
                        if (mask != 0u) {
                            trail |= ulong(mask) << (nextLvl * 8u);
                        }
                        curLvl = nextLvl;
                        curIdx = cBase + firstC;
                    } else if (trail != 0ul) {
                        bvh8PopTrail(trail, curLvl, curIdx);
                    } else {
                        hasNode = false;
                    }
                }
            }
            if (hasNode) {
                // Batch siblings in the same order as the VT traversal.
                device const uint4* leafIDs = edgeVertsOrdered + edgeU.primCount;
                uint sibling = 0u;
                uint mask = bvh8EeLeafMask<boxTest>(queryNodes + curIdx, leafIDs + curIdx * 2u, origE, loH, hiH, r2H);
                if (hasWarm && mask != 0u) bvh8ClearWarmSlots(mask, curIdx << 3u, topSlot);
                if (bvh8TakeSibling(trail, curIdx, sibling)) {
                    uint extra = bvh8EeLeafMask<boxTest>(queryNodes + sibling, leafIDs + sibling * 2u, origE, loH, hiH, r2H);
                    if (hasWarm && extra != 0u) bvh8ClearWarmSlots(extra, sibling << 3u, topSlot);
                    mask |= extra << 8u;
                }
                if (mask != 0u) {
                    while (mask != 0u) {
                        uint bit = ctz(mask);
                        mask &= mask - 1u;
                        uint c = bit & 7u;
                        uint pBase = (bit < 8u ? curIdx : sibling) << 3u;
                        uint4 ov = edgeVertsOrdered[pBase + c];
                        uint v0 = ov.x, v1 = ov.y;
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                        float d2 = bvhEdgeDistSqFast(p0, d1, aLen2, invA, pos4[v0].xyz, pos4[v1].xyz);
                        if (d2 < r2) {
                            if (d2 >= BVH_CREASE_R2) {
                                bool4 nearV0 = (adj00 == v0) | (adj01 == v0) | (adj10 == v0) | (adj11 == v0);
                                bool4 nearV1 = (adj00 == v1) | (adj01 == v1) | (adj10 == v1) | (adj11 == v1);
                                if (any(nearV0 | nearV1)) continue;
                            }
                            topChanged = true;
                            if (topCnt < TOP_K) {
                                topId[topCnt] = ov.z;
                                topSlot[topCnt] = pBase + c;
                                topD2[topCnt] = d2;
                                topCnt++;
                                if (topCnt == TOP_K) {
                                    worstIdx = bvh8WorstIdx(topD2, r2);
                                    if (boxTest) {
                                        float r = sqrt(r2);
                                        bvh8UpdateBox(localEdges, loE, hiE, loL, hiL, r, worldLo, worldHi, loH, hiH);
                                        if (filterWide) wideQuery = bvh8WideQuery(loE, hiE, r);
                                    } else {
                                        r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
                                        if (filterWide) wideQuery = bvh8WideQuery(loE, hiE, sqrt(r2));
                                    }
                                }
                            } else {
                                topId[worstIdx] = ov.z;
                                topSlot[worstIdx] = pBase + c;
                                topD2[worstIdx] = d2;
                                worstIdx = bvh8WorstIdx(topD2, r2);
                                if (boxTest) {
                                    float r = sqrt(r2);
                                    bvh8UpdateBox(localEdges, loE, hiE, loL, hiL, r, worldLo, worldHi, loH, hiH);
                                    if (filterWide) wideQuery = bvh8WideQuery(loE, hiE, r);
                                } else {
                                    r2H = half(r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS);
                                    if (filterWide) wideQuery = bvh8WideQuery(loE, hiE, sqrt(r2));
                                }
                            }
                        }
                    }
                }
                if (trail != 0ul) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }

        if (active && warmStart != 0u && (topChanged || topCnt != prevCnt)) {
            size_t eeStride = size_t(edgeU.primCount);
            for (uint i = 0u; i < topCnt; i++) prevEe[size_t(i) * eeStride + qIdx] = topSlot[i];
            if (topCnt < TOP_K) prevEe[size_t(topCnt) * eeStride + qIdx] = 0xFFFFFFFFu;
        }

#if BVH8_SWEPT
        if (active && endpoint) {
            topCnt = bvh8RemoveMidpointPartners(topId, topCnt, eePair1, sweptRanges[faceU.vertexCount + qIdx]);
        }
#endif
        uint simdTotal = simd_sum(topCnt);
        uint baseSlot = 0u;
        if (simdTotal > 0u) {
            if (simd_is_first()) {
                baseSlot = atomic_fetch_add_explicit(&pairCounts[1], simdTotal, memory_order_relaxed);
            }
            baseSlot = simd_broadcast_first(baseSlot) + simd_prefix_exclusive_sum(topCnt);
            for (uint i = 0u; i < topCnt; i++) {
                uint s = baseSlot + i;
                if (s < edgeU.maxPairs) { eePair0[s] = origE; eePair1[s] = topId[i]; }
            }
        }
#if BVH8_SWEPT
        if (active && midpoint) {
            uint begin = min(baseSlot, edgeU.maxPairs);
            sweptRanges[faceU.vertexCount + qIdx] = uint2(begin, min(topCnt, edgeU.maxPairs - begin));
        }
#endif
    }
}


kernel void bvh8_query_both(
    constant Bvh8Params& faceU [[buffer(0)]],
    constant Bvh8Params& edgeU [[buffer(1)]],
    constant uint& vtTgCount [[buffer(2)]],
    device const float4* pos4 [[buffer(3)]],
    device const uint* vertOrder [[buffer(4)]],
    device const uint4* faceVertsOrdered [[buffer(5)]],
    device const uint4* edgeVertsOrdered [[buffer(6)]],
    device const Bvh8Node* faceNodes [[buffer(7)]],
    device const Bvh8Node* edgeNodes [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device uint* eePair0 [[buffer(12)]],
    device uint* eePair1 [[buffer(13)]],
    device const uint4* vertAdj8 [[buffer(14)]],
    device const uint4* edgeChildMaxIDs [[buffer(15)]],
    device uint* prevVt [[buffer(16)]],
    device uint* prevEe [[buffer(17)]],
    constant uint& warmStart [[buffer(18)]],
    device uint2* sweptRanges [[buffer(19)]],
    device atomic_uint* fastFlag [[buffer(20)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    float3 magnitude;
    if (tgId < vtTgCount) {
        uint tid = tgId * tgSize + lid;
        uint vertexID = tid < faceU.vertexCount ? vertOrder[tid] : 0u;
        magnitude = abs(pos4[vertexID].xyz);
    } else {
        uint tid = (tgId - vtTgCount) * tgSize + lid;
        uint4 edge = tid < edgeU.primCount ? edgeVertsOrdered[tid] : uint4(0u);
        float3 p0 = pos4[edge.x].xyz, p1 = pos4[edge.y].xyz;
        magnitude = max(abs(p0), abs(p1));
        device const float4* edgeFrame = reinterpret_cast<device const float4*>(edgeNodes) + bvh8FrameSlot(edgeU);
        float3 origin = edgeFrame[0].xyz;
        // Distant or disconnected components may be less precise in the local frame.
        // Use it only if the whole group fits and its world bounds are representable.
        float3 extent = max(abs(p0 - origin), abs(p1 - origin));
        bool fits = all(extent * 0x1p-10f < edgeU.queryRadius) && all(magnitude + edgeU.queryRadius < 65504.0f);
        if (any(origin != 0.0f) && simd_all(fits) && simd_any(any(magnitude * 0x1p-10f >= edgeU.queryRadius))) {
            if (BVH8_BOX_TEST) {
                bvh8QueryBoth<true, true, true>(faceU, edgeU, vtTgCount, pos4, vertOrder, faceVertsOrdered, edgeVertsOrdered,
                                                faceNodes, edgeNodes, pairCounts, vtPairV, vtPairF, eePair0, eePair1,
                                                vertAdj8, edgeChildMaxIDs, prevVt, prevEe, warmStart, sweptRanges, fastFlag, tgId, lid, tgSize, origin);
            } else {
                bvh8QueryBoth<true, true, false>(faceU, edgeU, vtTgCount, pos4, vertOrder, faceVertsOrdered, edgeVertsOrdered,
                                                 faceNodes, edgeNodes, pairCounts, vtPairV, vtPairF, eePair0, eePair1,
                                                 vertAdj8, edgeChildMaxIDs, prevVt, prevEe, warmStart, sweptRanges, fastFlag, tgId, lid, tgSize, origin);
            }
            return;
        }
    }
    if (simd_any(any(magnitude * 0x1p-10f >= faceU.queryRadius))) {
        if (BVH8_BOX_TEST) {
            bvh8QueryBoth<true, false, true>(faceU, edgeU, vtTgCount, pos4, vertOrder, faceVertsOrdered, edgeVertsOrdered,
                                             faceNodes, edgeNodes, pairCounts, vtPairV, vtPairF, eePair0, eePair1, vertAdj8, edgeChildMaxIDs, prevVt, prevEe, warmStart, sweptRanges, fastFlag, tgId, lid, tgSize);
        } else {
            bvh8QueryBoth<true, false, false>(faceU, edgeU, vtTgCount, pos4, vertOrder, faceVertsOrdered, edgeVertsOrdered,
                                              faceNodes, edgeNodes, pairCounts, vtPairV, vtPairF, eePair0, eePair1, vertAdj8, edgeChildMaxIDs, prevVt, prevEe, warmStart, sweptRanges, fastFlag, tgId, lid, tgSize);
        }
    } else {
        if (BVH8_BOX_TEST) {
            bvh8QueryBoth<false, false, true>(faceU, edgeU, vtTgCount, pos4, vertOrder, faceVertsOrdered, edgeVertsOrdered,
                                              faceNodes, edgeNodes, pairCounts, vtPairV, vtPairF, eePair0, eePair1, vertAdj8, edgeChildMaxIDs, prevVt, prevEe, warmStart, sweptRanges, fastFlag, tgId, lid, tgSize);
        } else {
            bvh8QueryBoth<false, false, false>(faceU, edgeU, vtTgCount, pos4, vertOrder, faceVertsOrdered, edgeVertsOrdered,
                                               faceNodes, edgeNodes, pairCounts, vtPairV, vtPairF, eePair0, eePair1, vertAdj8, edgeChildMaxIDs, prevVt, prevEe, warmStart, sweptRanges, fastFlag, tgId, lid, tgSize);
        }
    }
}
