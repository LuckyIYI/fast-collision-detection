#include "meshlet_ccd.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <set>
#include <vector>

namespace fcd {

namespace {

#include "fcd_ccd_common.h"

struct alignas(16) CcdBox32 {
    __half minX[32], minY[32], minZ[32];
    __half maxX[32], maxY[32], maxZ[32];
};

__device__ __forceinline__ float3 f3_neg(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float  f3_len(float3 a) { return sqrtf(f3_dot(a, a)); }

__device__ __forceinline__ float warpMinF(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ float warpMaxF(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}
__device__ __forceinline__ float warpSumF(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float3 warpMinF3(float3 v) { return make_float3(warpMinF(v.x), warpMinF(v.y), warpMinF(v.z)); }
__device__ __forceinline__ float3 warpMaxF3(float3 v) { return make_float3(warpMaxF(v.x), warpMaxF(v.y), warpMaxF(v.z)); }
__device__ __forceinline__ float3 warpSumF3(float3 v) { return make_float3(warpSumF(v.x), warpSumF(v.y), warpSumF(v.z)); }

__device__ __forceinline__ void ccdStoreBox32(CcdBox32* __restrict__ boxes, uint32_t idx, float3 lo, float3 hi) {
    const uint32_t blk = idx >> 5u, sl = idx & 31u;
    boxes[blk].minX[sl] = __float2half_rd(lo.x);
    boxes[blk].minY[sl] = __float2half_rd(lo.y);
    boxes[blk].minZ[sl] = __float2half_rd(lo.z);
    boxes[blk].maxX[sl] = __float2half_ru(hi.x);
    boxes[blk].maxY[sl] = __float2half_ru(hi.y);
    boxes[blk].maxZ[sl] = __float2half_ru(hi.z);
}

__device__ __forceinline__ bool ccdIs1RingCSR(
    uint32_t v, uint32_t target,
    const uint32_t* __restrict__ ringOffsets,
    const uint32_t* __restrict__ ringNeighbors
) {
    uint32_t lo = ringOffsets[v], hi = ringOffsets[v + 1u];
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        uint32_t val = ringNeighbors[mid];
        if (val == target) return true;
        if (val < target) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

__device__ __forceinline__ bool ccdIsAdjMeshlet(
    uint32_t mA, uint32_t mB,
    const uint32_t* __restrict__ adjOffsets,
    const uint32_t* __restrict__ adjIds
) {
    uint32_t lo = adjOffsets[mA], hi = adjOffsets[mA + 1u];
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        uint32_t val = adjIds[mid];
        if (val == mB) return true;
        if (val < mB) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

// IEEE-754 round-to-nearest helpers immune to --use_fast_math approx div/sqrt/FTZ
__global__ void ccd_build_meshlets_kernel(
    MeshletCcdParams u,
    const uint32_t* __restrict__ meshletVerts,
    const uint32_t* __restrict__ meshletVertCount,
    const float* __restrict__ pos0,
    const float* __restrict__ pos1,
    CcdBox32* __restrict__ meshletBoxes32,
    CcdBox32* __restrict__ superBoxes,
    float4* __restrict__ meshletMeanDisp,
    uint32_t* __restrict__ counters
) {
    const uint32_t blk = blockIdx.x, lid = threadIdx.x;
    const uint32_t sgId = lid >> 5u, lane = lid & 31u;
    if (blk == 0u && lid == 0u) {
        counters[0] = 0u; counters[1] = 0u; counters[2] = 0u;
    }
    const uint32_t numBlk = (u.meshletCount + 31u) >> 5u;
    if (blk >= numBlk) return;

    __shared__ float3 sLo[8], sHi[8];
    float3 sgLo = make_float3(1e10f, 1e10f, 1e10f), sgHi = make_float3(-1e10f, -1e10f, -1e10f);

    for (uint32_t it = 0u; it < 4u; ++it) {
        uint32_t m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            uint32_t vCnt = meshletVertCount[m];
            bool actV = (lane < vCnt);
            uint32_t ov = meshletVerts[m * 32u + (actV ? lane : 0u)];
            float3 p0 = (ov < u.vertexCount) ? readV3(pos0, ov) : make_float3(0, 0, 0);
            float3 p1 = (ov < u.vertexCount) ? readV3(pos1, ov) : make_float3(0, 0, 0);

            float3 lo = warpMinF3(f3_min(p0, p1)), hi = warpMaxF3(f3_max(p0, p1));
            float3 dMean = f3_mul(warpSumF3(actV ? f3_sub(p1, p0) : make_float3(0, 0, 0)), 1.0f / float(max(vCnt, 1u)));
            if (lane == 0u) {
                ccdStoreBox32(meshletBoxes32, m, lo, hi);
                meshletMeanDisp[m] = make_float4(dMean.x, dMean.y, dMean.z, 0.0f);
                sgLo = f3_min(sgLo, lo); sgHi = f3_max(sgHi, hi);
            }
        }
    }
    if (lane == 0u) { sLo[sgId] = sgLo; sHi[sgId] = sgHi; }
    __syncthreads();
    if (lid == 0u) {
        float3 outLo = sLo[0], outHi = sHi[0];
        for (uint32_t i = 1u; i < 8u; ++i) { outLo = f3_min(outLo, sLo[i]); outHi = f3_max(outHi, sHi[i]); }
        ccdStoreBox32(superBoxes, blk, outLo, outHi);
    }
}

__device__ __forceinline__ float ccdWarpSyncSupport(
    bool actA, float3 a0, float3 a1,
    bool actB, float3 b0, float3 b1,
    float ta, float tb, float3 dir, float3& outPt
) {
    float3 aa = ccd_mix(a0, a1, ta), ab = ccd_mix(a0, a1, tb);
    float3 ba = ccd_mix(b0, b1, ta), bb = ccd_mix(b0, b1, tb);
    float da = actA ? f3_dot(dir, aa) : -1e30f;
    float db = actA ? f3_dot(dir, ab) : -1e30f;
    float ea = actB ? f3_dot(dir, ba) :  1e30f;
    float eb = actB ? f3_dot(dir, bb) :  1e30f;

    float maxAa = warpMaxF(da), minBa = warpMinF(ea);
    float maxAb = warpMaxF(db), minBb = warpMinF(eb);

    if (maxAa - minBa >= maxAb - minBb) {
        int winA = __ffs(__ballot_sync(0xFFFFFFFFu, actA && (da == maxAa))) - 1;
        int winB = __ffs(__ballot_sync(0xFFFFFFFFu, actB && (ea == minBa))) - 1;
        float3 pa = make_float3(__shfl_sync(0xFFFFFFFFu, aa.x, winA), __shfl_sync(0xFFFFFFFFu, aa.y, winA), __shfl_sync(0xFFFFFFFFu, aa.z, winA));
        float3 pb = make_float3(__shfl_sync(0xFFFFFFFFu, ba.x, winB), __shfl_sync(0xFFFFFFFFu, ba.y, winB), __shfl_sync(0xFFFFFFFFu, ba.z, winB));
        outPt = f3_sub(pa, pb);
        return maxAa - minBa;
    } else {
        int winA = __ffs(__ballot_sync(0xFFFFFFFFu, actA && (db == maxAb))) - 1;
        int winB = __ffs(__ballot_sync(0xFFFFFFFFu, actB && (eb == minBb))) - 1;
        float3 pa = make_float3(__shfl_sync(0xFFFFFFFFu, ab.x, winA), __shfl_sync(0xFFFFFFFFu, ab.y, winA), __shfl_sync(0xFFFFFFFFu, ab.z, winA));
        float3 pb = make_float3(__shfl_sync(0xFFFFFFFFu, bb.x, winB), __shfl_sync(0xFFFFFFFFu, bb.y, winB), __shfl_sync(0xFFFFFFFFu, bb.z, winB));
        outPt = f3_sub(pa, pb);
        return maxAb - minBb;
    }
}

__device__ __forceinline__ bool ccdWarpStHullSepIv(
    bool actA, float3 a0, float3 a1,
    bool actB, float3 b0, float3 b1,
    float ta, float tb, float rSafe, float fpSep, float pairSpan,
    bool tryW, bool axisOnly, float3& inoutW
) {
    float3 supPt;
    if (tryW) {
        if (ccdWarpSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, inoutW, supPt) < -rSafe) return true;
        if (ccdWarpSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, f3_neg(inoutW), supPt) < -rSafe) {
            inoutW = f3_neg(inoutW);
            return true;
        }
    }
    if (axisOnly) return false;

    float3 simplex[4];
    uint32_t sz = 1u;
    float3 initDir = tryW ? inoutW : make_float3(0.0f, 1.0f, 0.0f);
    if (ccd_dot(initDir, initDir) < 1e-12f) initDir = make_float3(0.0f, 1.0f, 0.0f);
    if (ccdWarpSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, initDir, simplex[0]) < -rSafe) {
        inoutW = initDir; return true;
    }
    float rClose = rSafe + fpSep;
    float dupTol2 = 1e-14f * fmaxf(pairSpan * pairSpan, 1e-24f);
    for (uint32_t iter = 0u; iter < 18u; ++iter) {
        float3 v = ccdSimplexClosestToOrigin(simplex, sz);
        float vl2 = ccd_dot(v, v);
        if (vl2 <= rClose * rClose) return false;
        float3 dir = ccd_vmul(f3_neg(v), ccd_inv_sqrt(vl2));
        float maxProj = ccdWarpSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, dir, supPt);
        if (maxProj < -rSafe) { inoutW = dir; return true; }
        if (maxProj - ccd_dot(dir, v) <= 1e-6f * fmaxf(pairSpan, ccd_sqrt(vl2))) return false;
        bool dup = false;
        for (uint32_t i = 0u; i < sz; ++i) {
            float3 d = ccd_vsub(simplex[i], supPt);
            if (ccd_dot(d, d) <= dupTol2) { dup = true; break; }
        }
        if (dup || sz >= 4u) return false;
        simplex[sz++] = supPt;
    }
    return false;
}

__global__ void ccd_midphase_cull_kernel(
    MeshletCcdParams u,
    const uint32_t* __restrict__ meshletVerts,
    const uint32_t* __restrict__ meshletVertCount,
    const float* __restrict__ pos0,
    const float* __restrict__ pos1,
    const CcdBox32* __restrict__ meshletBoxes32,
    const CcdBox32* __restrict__ superBoxes,
    const float4* __restrict__ meshletMeanDisp,
    const uint32_t* __restrict__ adjOffsets,
    const uint32_t* __restrict__ adjIds,
    float4* __restrict__ witnessCache,
    CcdActivePair* __restrict__ activePairs,
    uint32_t* __restrict__ counters
) {
    const uint32_t sgId = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t mA = blockIdx.x * 4u + sgId;
    if (mA >= u.meshletCount) return;

    uint32_t vCntA = meshletVertCount[mA];
    bool actA = (lane < vCntA);
    uint32_t ovA = meshletVerts[mA * 32u + (actA ? lane : 0u)];
    float3 a0 = (ovA < u.vertexCount) ? readV3(pos0, ovA) : make_float3(0, 0, 0);
    float3 a1 = (ovA < u.vertexCount) ? readV3(pos1, ovA) : make_float3(0, 0, 0);
    float4 meanA4 = meshletMeanDisp[mA];

    // Always emit intra-meshlet self-pair (mA, mA) conservatively
    if (lane == 0u) {
        uint32_t slot = atomicAdd(&counters[2], 1u);
        if (slot < u.maxActivePairs) activePairs[slot] = {mA, mA | FCD_CCD_ADJ_PAIR_BIT, 0.0f, 1.0f, 0.0f, 0.0f};
    }

    float3 aSweptLo = warpMinF3(f3_min(a0, a1));
    float3 aSweptHi = warpMaxF3(f3_max(a0, a1));
    float aScale = fmaxf(fmaxf(ccdMaxAbs3(aSweptLo), ccdMaxAbs3(aSweptHi)), u.queryRadius);
    float rPad = u.queryRadius + 2.0e-6f * aScale + 1.0e-12f;
    float3 aLo = f3_sub(aSweptLo, make_float3(rPad, rPad, rPad));
    float3 aHi = f3_add(aSweptHi, make_float3(rPad, rPad, rPad));

    uint32_t numBlk = (u.meshletCount + 31u) >> 5u;
    uint32_t numSuperBlk = (numBlk + 31u) >> 5u;

    for (uint32_t sb = 0u; sb < numSuperBlk; ++sb) {
        uint32_t s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < numBlk && ((s + 1u) << 5u) > mA) {
            float3 sLo = make_float3(__half2float(superBoxes[sb].minX[lane]), __half2float(superBoxes[sb].minY[lane]), __half2float(superBoxes[sb].minZ[lane]));
            float3 sHi = make_float3(__half2float(superBoxes[sb].maxX[lane]), __half2float(superBoxes[sb].maxY[lane]), __half2float(superBoxes[sb].maxZ[lane]));
            sHit = (aHi.x >= sLo.x && sHi.x >= aLo.x && aHi.y >= sLo.y && sHi.y >= aLo.y && aHi.z >= sLo.z && sHi.z >= aLo.z);
        }
        uint32_t sMask = __ballot_sync(0xFFFFFFFFu, sHit);
        while (sMask != 0u) {
            uint32_t subS = __ffs(sMask) - 1;
            sMask &= (sMask - 1u);
            uint32_t blk = (sb << 5u) + subS;
            uint32_t mB = (blk << 5u) + lane;
            bool mHit = false;
            if (mB > mA && mB < u.meshletCount) {
                float3 bLo = make_float3(__half2float(meshletBoxes32[blk].minX[lane]), __half2float(meshletBoxes32[blk].minY[lane]), __half2float(meshletBoxes32[blk].minZ[lane]));
                float3 bHi = make_float3(__half2float(meshletBoxes32[blk].maxX[lane]), __half2float(meshletBoxes32[blk].maxY[lane]), __half2float(meshletBoxes32[blk].maxZ[lane]));
                mHit = (aHi.x >= bLo.x && bHi.x >= aLo.x && aHi.y >= bLo.y && bHi.y >= aLo.y && aHi.z >= bLo.z && bHi.z >= aLo.z);
            }
            uint32_t mMask = __ballot_sync(0xFFFFFFFFu, mHit);
            while (mMask != 0u) {
                uint32_t subM = __ffs(mMask) - 1;
                mMask &= (mMask - 1u);
                uint32_t candB = (blk << 5u) + subM;
                bool isAdj = ccdIsAdjMeshlet(mA, candB, adjOffsets, adjIds);

                uint32_t vCntB = meshletVertCount[candB];
                bool actB = (lane < vCntB);
                uint32_t ovB = meshletVerts[candB * 32u + (actB ? lane : 0u)];
                float3 b0 = (ovB < u.vertexCount) ? readV3(pos0, ovB) : make_float3(0, 0, 0);
                float3 b1 = (ovB < u.vertexCount) ? readV3(pos1, ovB) : make_float3(0, 0, 0);

                if (isAdj) {
                    float4 meanB4 = meshletMeanDisp[candB];
                    float3 dMean = make_float3(0.5f * (meanA4.x + meanB4.x), 0.5f * (meanA4.y + meanB4.y), 0.5f * (meanA4.z + meanB4.z));
                    float3 loARaw = warpMinF3(f3_min(a0, f3_sub(a1, dMean)));
                    float3 hiARaw = warpMaxF3(f3_max(a0, f3_sub(a1, dMean)));
                    float3 loB = warpMinF3(f3_min(b0, f3_sub(b1, dMean)));
                    float3 hiB = warpMaxF3(f3_max(b0, f3_sub(b1, dMean)));
                    float pScale = fmaxf(fmaxf(ccdMaxAbs3(loARaw), ccdMaxAbs3(hiARaw)), fmaxf(fmaxf(ccdMaxAbs3(loB), ccdMaxAbs3(hiB)), u.queryRadius));
                    float rPadAdj = u.queryRadius + 2.0e-6f * pScale + 1.0e-12f;
                    float3 loA = f3_sub(loARaw, make_float3(rPadAdj, rPadAdj, rPadAdj));
                    float3 hiA = f3_add(hiARaw, make_float3(rPadAdj, rPadAdj, rPadAdj));
                    if (hiA.x >= loB.x && hiB.x >= loA.x && hiA.y >= loB.y && hiB.y >= loA.y && hiA.z >= loB.z && hiB.z >= loA.z && lane == 0u) {
                        uint32_t slot = atomicAdd(&counters[2], 1u);
                        if (slot < u.maxActivePairs) activePairs[slot] = {mA, candB | FCD_CCD_ADJ_PAIR_BIT, 0.0f, 1.0f, 0.0f, 0.0f};
                    }
                    continue;
                }

                uint32_t wSlot = mA * FCD_CCD_WITNESS_WAYS + ((candB * 2654435761u) >> 29u);
                float4 wEntry = witnessCache[wSlot];
                bool hasW = (__float_as_uint(wEntry.w) == candB);
                float3 cenA = f3_mul(warpSumF3(actA ? a0 : make_float3(0, 0, 0)), 1.0f / float(max(vCntA, 1u)));
                float3 cenB = f3_mul(warpSumF3(actB ? b0 : make_float3(0, 0, 0)), 1.0f / float(max(vCntB, 1u)));
                float3 cenDiff = ccd_vsub(cenA, cenB);
                float cenL2 = ccd_dot(cenDiff, cenDiff);
                float3 w = hasW ? make_float3(wEntry.x, wEntry.y, wEntry.z)
                                : ((cenL2 > 0.0f) ? ccd_vmul(cenDiff, ccd_inv_sqrt(cenL2)) : make_float3(0.0f, 1.0f, 0.0f));

                float3 a0L = ccd_vsub(a0, cenA), a1L = ccd_vsub(a1, cenA);
                float3 b0L = ccd_vsub(b0, cenA), b1L = ccd_vsub(b1, cenA);
                float localMax = fmaxf(
                    fmaxf(actA ? ccdMaxAbs3(a0L) : 0.0f, actA ? ccdMaxAbs3(a1L) : 0.0f),
                    fmaxf(actB ? ccdMaxAbs3(b0L) : 0.0f, actB ? ccdMaxAbs3(b1L) : 0.0f));
                float pairSpan = warpMaxF(localMax);
                float fpSep = 6.0e-7f * fmaxf(pairSpan, u.queryRadius);
                float rSafe = u.queryRadius + fpSep;

                bool culled = false;
                if (ccdWarpStHullSepIv(actA, a0L, a1L, actB, b0L, b1L, 0.0f, 1.0f, rSafe, fpSep, pairSpan, true, false, w)) {
                    culled = true;
                } else {
                    uint32_t maxDepth = (u.mode == FCD_CCD_KERNEL_MODE_ST_HULL) ? 2u : 0u;

                    if (maxDepth > 0u) {
                        float2 ivS[6]; float3 wS[6]; uint32_t dS[6];
                        uint32_t sp = 0u;
                        ivS[sp] = make_float2(0.5f, 1.0f); wS[sp] = w; dS[sp++] = 1u;
                        ivS[sp] = make_float2(0.0f, 0.5f); wS[sp] = w; dS[sp++] = 1u;
                        culled = true;
                        bool savedW = false;
                        while (sp > 0u) {
                            --sp;
                            float2 iv = ivS[sp]; float3 cw = wS[sp]; uint32_t dep = dS[sp];
                            if (ccdWarpStHullSepIv(actA, a0L, a1L, actB, b0L, b1L, iv.x, iv.y, rSafe, fpSep, pairSpan, true, false, cw)) {
                                if (!savedW) { w = cw; savedW = true; }
                                continue;
                            }
                            if (dep >= maxDepth) { culled = false; break; }
                            float tm = 0.5f * (iv.x + iv.y);
                            ivS[sp] = make_float2(tm, iv.y); wS[sp] = cw; dS[sp++] = dep + 1u;
                            ivS[sp] = make_float2(iv.x, tm); wS[sp] = cw; dS[sp++] = dep + 1u;
                        }
                    }
                }
                if (culled) {
                    if (lane == 0u) witnessCache[wSlot] = make_float4(w.x, w.y, w.z, __uint_as_float(candB));
                } else if (lane == 0u) {
                    uint32_t slot = atomicAdd(&counters[2], 1u);
                    if (slot < u.maxActivePairs) activePairs[slot] = {mA, candB, w.x, w.y, w.z, 0.0f};
                }
            }
        }
    }
}

// Grid-stride persistent worker narrowphase (100% CUDA Graph capturable, zero host sync)
__global__ void ccd_narrowphase_kernel(
    MeshletCcdParams u,
    const CcdActivePair* __restrict__ activePairs,
    uint32_t* __restrict__ counters,
    const uint32_t* __restrict__ meshletVerts,
    const uint32_t* __restrict__ meshletVertCount,
    const uint32_t* __restrict__ meshletOwnedVMask,
    const uint32_t* __restrict__ meshletFaceCount,
    const uint32_t* __restrict__ meshletFacesLocal,
    const uint32_t* __restrict__ meshletFacesOrig,
    const uint32_t* __restrict__ meshletEdgeCount,
    const uint16_t* __restrict__ meshletEdgesLocal,
    const uint32_t* __restrict__ meshletEdgesOrig,
    const float* __restrict__ pos0,
    const float* __restrict__ pos1,
    const float4* __restrict__ meshletMeanDisp,
    const uint32_t* __restrict__ ringOffsets,
    const uint32_t* __restrict__ ringNeighbors,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1
) {
    const uint32_t sgId = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t totalPairs = min(counters[2], u.maxActivePairs);
    const uint32_t stride = gridDim.x * 4u;

    __shared__ uint32_t sOrigVA[4][32], sOrigVB[4][32];
    __shared__ float3   sA0[4][32], sA1[4][32], sB0[4][32], sB1[4][32];
    __shared__ float3   sBoxLo[4][64], sBoxHi[4][64];
    __shared__ uint32_t sTargetOrig[4][64];
    __shared__ uint3    sTargetVerts[4][64];

    for (uint32_t pairIdx = blockIdx.x * 4u + sgId; pairIdx < totalPairs; pairIdx += stride) {
        CcdActivePair ap = activePairs[pairIdx];
        uint32_t mA = ap.mA, mB = ap.mB_flags & FCD_CCD_PAIR_ID_MASK;
        bool sameM = (mA == mB);
        float3 hintW = make_float3(ap.wx, ap.wy, ap.wz);

        uint32_t vCntA = meshletVertCount[mA], vCntB = meshletVertCount[mB];
        uint32_t ovA = (lane < vCntA) ? meshletVerts[mA * 32u + lane] : 0u;
        uint32_t ovB = (lane < vCntB) ? meshletVerts[mB * 32u + lane] : 0u;
        sOrigVA[sgId][lane] = ovA; sOrigVB[sgId][lane] = ovB;
        sA0[sgId][lane] = (lane < vCntA && ovA < u.vertexCount) ? readV3(pos0, ovA) : make_float3(0, 0, 0);
        sA1[sgId][lane] = (lane < vCntA && ovA < u.vertexCount) ? readV3(pos1, ovA) : make_float3(0, 0, 0);
        sB0[sgId][lane] = (lane < vCntB && ovB < u.vertexCount) ? readV3(pos0, ovB) : make_float3(0, 0, 0);
        sB1[sgId][lane] = (lane < vCntB && ovB < u.vertexCount) ? readV3(pos1, ovB) : make_float3(0, 0, 0);
        __syncwarp();

        float4 mA4 = meshletMeanDisp[mA], mB4 = meshletMeanDisp[mB];
        float3 dMean = sameM
            ? make_float3(mA4.x, mA4.y, mA4.z)
            : make_float3(0.5f*(mA4.x+mB4.x), 0.5f*(mA4.y+mB4.y), 0.5f*(mA4.z+mB4.z));
        float locMax = fmaxf(
            fmaxf((lane < vCntA) ? ccdMaxAbs3(sA0[sgId][lane]) : 0.0f, (lane < vCntA) ? ccdMaxAbs3(f3_sub(sA1[sgId][lane], dMean)) : 0.0f),
            fmaxf((lane < vCntB) ? ccdMaxAbs3(sB0[sgId][lane]) : 0.0f, (lane < vCntB) ? ccdMaxAbs3(f3_sub(sB1[sgId][lane], dMean)) : 0.0f));
        float rPad = u.queryRadius + 2.0e-6f * fmaxf(warpMaxF(locMax), u.queryRadius) + 1.0e-12f;

        uint32_t numPasses = sameM ? 1u : 2u;
        for (uint32_t pass = 0u; pass < numPasses; ++pass) {
            uint32_t srcM = (pass == 0u) ? mA : mB, dstM = (pass == 0u) ? mB : mA;
            uint32_t srcVCnt = (pass == 0u) ? vCntA : vCntB, dstFCnt = meshletFaceCount[dstM];
            uint32_t ownedMask = meshletOwnedVMask[srcM];
            float3 dirHint = (pass == 0u) ? hintW : f3_neg(hintW);

            float3 fLo = make_float3(1e30f, 1e30f, 1e30f), fHi = make_float3(-1e30f, -1e30f, -1e30f);
            if (lane < dstFCnt) {
                uint32_t fp = meshletFacesLocal[dstM * 32u + lane];
                uint32_t ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                float3 fa0 = (pass == 0u) ? sB0[sgId][ia] : sA0[sgId][ia];
                float3 fb0 = (pass == 0u) ? sB0[sgId][ib] : sA0[sgId][ib];
                float3 fc0 = (pass == 0u) ? sB0[sgId][ic] : sA0[sgId][ic];
                float3 fa1 = f3_sub((pass == 0u) ? sB1[sgId][ia] : sA1[sgId][ia], dMean);
                float3 fb1 = f3_sub((pass == 0u) ? sB1[sgId][ib] : sA1[sgId][ib], dMean);
                float3 fc1 = f3_sub((pass == 0u) ? sB1[sgId][ic] : sA1[sgId][ic], dMean);
                fLo = f3_min(f3_min(fa0, f3_min(fb0, fc0)), f3_min(fa1, f3_min(fb1, fc1)));
                fHi = f3_max(f3_max(fa0, f3_max(fb0, fc0)), f3_max(fa1, f3_max(fb1, fc1)));
                sBoxLo[sgId][lane] = fLo; sBoxHi[sgId][lane] = fHi;
                sTargetOrig[sgId][lane] = meshletFacesOrig[dstM * 32u + lane];
                sTargetVerts[sgId][lane] = make_uint3(
                    (pass == 0u) ? sOrigVB[sgId][ia] : sOrigVA[sgId][ia],
                    (pass == 0u) ? sOrigVB[sgId][ib] : sOrigVA[sgId][ib],
                    (pass == 0u) ? sOrigVB[sgId][ic] : sOrigVA[sgId][ic]);
            }
            float3 dstLo = warpMinF3(fLo), dstHi = warpMaxF3(fHi);
            __syncwarp();

            bool actV = (lane < srcVCnt) && (((ownedMask >> lane) & 1u) != 0u);
            uint32_t origV = actV ? ((pass == 0u) ? sOrigVA[sgId][lane] : sOrigVB[sgId][lane]) : 0u;
            float3 v0 = (pass == 0u) ? sA0[sgId][lane] : sB0[sgId][lane];
            float3 v1 = (pass == 0u) ? sA1[sgId][lane] : sB1[sgId][lane];
            float3 vLo = f3_sub(f3_min(v0, f3_sub(v1, dMean)), make_float3(rPad, rPad, rPad));
            float3 vHi = f3_add(f3_max(v0, f3_sub(v1, dMean)), make_float3(rPad, rPad, rPad));
            bool inTot = actV && vHi.x >= dstLo.x && dstHi.x >= vLo.x && vHi.y >= dstLo.y && dstHi.y >= vLo.y && vHi.z >= dstLo.z && dstHi.z >= vLo.z;
            if (__any_sync(0xFFFFFFFFu, inTot)) {
                for (uint32_t fi = 0u; fi < dstFCnt; ++fi) {
                    bool hit = false;
                    uint32_t origF = sTargetOrig[sgId][fi];
                    if (inTot && vHi.x >= sBoxLo[sgId][fi].x && sBoxHi[sgId][fi].x >= vLo.x &&
                        vHi.y >= sBoxLo[sgId][fi].y && sBoxHi[sgId][fi].y >= vLo.y &&
                        vHi.z >= sBoxLo[sgId][fi].z && sBoxHi[sgId][fi].z >= vLo.z) {
                        uint3 fv = sTargetVerts[sgId][fi];
                        if (origV != fv.x && origV != fv.y && origV != fv.z) {
                            bool isAdjV = ccdIs1RingCSR(origV, fv.x, ringOffsets, ringNeighbors) ||
                                          ccdIs1RingCSR(origV, fv.y, ringOffsets, ringNeighbors) ||
                                          ccdIs1RingCSR(origV, fv.z, ringOffsets, ringNeighbors);
                            float effR = isAdjV ? fminf(u.queryRadius, FCD_CCD_CREASE_R) : u.queryRadius;
                            uint32_t fp = meshletFacesLocal[dstM * 32u + fi];
                            uint32_t ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                            hit = ccdPrimVtHit(v0, v1,
                                (pass == 0u) ? sB0[sgId][ia] : sA0[sgId][ia],
                                (pass == 0u) ? sB0[sgId][ib] : sA0[sgId][ib],
                                (pass == 0u) ? sB0[sgId][ic] : sA0[sgId][ic],
                                (pass == 0u) ? sB1[sgId][ia] : sA1[sgId][ia],
                                (pass == 0u) ? sB1[sgId][ib] : sA1[sgId][ib],
                                (pass == 0u) ? sB1[sgId][ic] : sA1[sgId][ic],
                                effR, u.dtTol, dirHint);
                        }
                    }
                    if (__any_sync(0xFFFFFFFFu, hit)) {
                        uint32_t dst = 0u;
                        warpReserveSlots(hit ? 1u : 0u, &counters[0], dst);
                        if (hit && dst < u.maxVtPairs && vtPairV && vtPairF) { vtPairV[dst] = origV; vtPairF[dst] = origF; }
                    }
                }
            }
            __syncwarp();
        }

        // EE Narrow-Phase
        uint32_t eCntA = meshletEdgeCount[mA], eCntB = meshletEdgeCount[mB];
        if (eCntA == 0u || eCntB == 0u) continue;
        float3 eTotLo = make_float3(1e30f, 1e30f, 1e30f), eTotHi = make_float3(-1e30f, -1e30f, -1e30f);
        for (uint32_t blkE = 0u; blkE < 64u; blkE += 32u) {
            uint32_t idxB = blkE + lane;
            float3 elo = make_float3(1e30f, 1e30f, 1e30f), ehi = make_float3(-1e30f, -1e30f, -1e30f);
            if (idxB < eCntB) {
                uint16_t el = meshletEdgesLocal[mB * 64u + idxB];
                uint32_t ia = el & 31u, ib = (el >> 8u) & 31u;
                float3 p0 = sB0[sgId][ia], q0 = sB0[sgId][ib];
                float3 p1 = f3_sub(sB1[sgId][ia], dMean), q1 = f3_sub(sB1[sgId][ib], dMean);
                elo = f3_min(f3_min(p0, q0), f3_min(p1, q1));
                ehi = f3_max(f3_max(p0, q0), f3_max(p1, q1));
                sBoxLo[sgId][idxB] = elo; sBoxHi[sgId][idxB] = ehi;
                sTargetOrig[sgId][idxB] = meshletEdgesOrig[mB * 64u + idxB];
                sTargetVerts[sgId][idxB] = make_uint3(sOrigVB[sgId][ia], sOrigVB[sgId][ib], ia | (ib << 8u));
            }
            eTotLo = f3_min(eTotLo, warpMinF3(elo));
            eTotHi = f3_max(eTotHi, warpMaxF3(ehi));
        }
        __syncwarp();

        for (uint32_t blkA = 0u; blkA < eCntA; blkA += 32u) {
            uint32_t idxA = blkA + lane;
            bool actE = (idxA < eCntA);
            uint32_t origEA = 0u, u0 = 0u, u1 = 0u;
            float3 a0_0 = make_float3(0,0,0), a1_0 = make_float3(0,0,0), a0_1 = make_float3(0,0,0), a1_1 = make_float3(0,0,0);
            float3 aLo = make_float3(1e30f,1e30f,1e30f), aHi = make_float3(-1e30f,-1e30f,-1e30f);
            if (actE) {
                uint16_t el = meshletEdgesLocal[mA * 64u + idxA];
                uint32_t ia = el & 31u, ib = (el >> 8u) & 31u;
                origEA = meshletEdgesOrig[mA * 64u + idxA];
                u0 = sOrigVA[sgId][ia]; u1 = sOrigVA[sgId][ib];
                a0_0 = sA0[sgId][ia]; a1_0 = sA0[sgId][ib]; a0_1 = sA1[sgId][ia]; a1_1 = sA1[sgId][ib];
                aLo = f3_sub(f3_min(f3_min(a0_0, a1_0), f3_min(f3_sub(a0_1, dMean), f3_sub(a1_1, dMean))), make_float3(rPad, rPad, rPad));
                aHi = f3_add(f3_max(f3_max(a0_0, a1_0), f3_max(f3_sub(a0_1, dMean), f3_sub(a1_1, dMean))), make_float3(rPad, rPad, rPad));
            }
            bool inETot = actE && aHi.x >= eTotLo.x && eTotHi.x >= aLo.x && aHi.y >= eTotLo.y && eTotHi.y >= aLo.y && aHi.z >= eTotLo.z && eTotHi.z >= aLo.z;
            if (__any_sync(0xFFFFFFFFu, inETot)) {
                uint32_t startB = sameM ? (blkA + 1u) : 0u;
                for (uint32_t idxB = startB; idxB < eCntB; ++idxB) {
                    bool hit = false;
                    uint32_t origEB = sTargetOrig[sgId][idxB];
                    if (inETot && (!sameM || idxB > idxA) &&
                        aHi.x >= sBoxLo[sgId][idxB].x && sBoxHi[sgId][idxB].x >= aLo.x &&
                        aHi.y >= sBoxLo[sgId][idxB].y && sBoxHi[sgId][idxB].y >= aLo.y &&
                        aHi.z >= sBoxLo[sgId][idxB].z && sBoxHi[sgId][idxB].z >= aLo.z) {
                        uint3 tv = sTargetVerts[sgId][idxB];
                        if (u0 != tv.x && u0 != tv.y && u1 != tv.x && u1 != tv.y) {
                            bool isAdjE = ccdIs1RingCSR(u0, tv.x, ringOffsets, ringNeighbors) ||
                                          ccdIs1RingCSR(u0, tv.y, ringOffsets, ringNeighbors) ||
                                          ccdIs1RingCSR(u1, tv.x, ringOffsets, ringNeighbors) ||
                                          ccdIs1RingCSR(u1, tv.y, ringOffsets, ringNeighbors);
                            float effR = isAdjE ? fminf(u.queryRadius, FCD_CCD_CREASE_R) : u.queryRadius;
                            uint32_t jb0 = tv.z & 31u, jb1 = (tv.z >> 8u) & 31u;
                            hit = ccdPrimEeHit(a0_0, a1_0, a0_1, a1_1, sB0[sgId][jb0], sB0[sgId][jb1], sB1[sgId][jb0], sB1[sgId][jb1], effR, u.dtTol, hintW);
                        }
                    }
                    if (__any_sync(0xFFFFFFFFu, hit)) {
                        uint32_t dst = 0u;
                        warpReserveSlots(hit ? 1u : 0u, &counters[1], dst);
                        if (hit && dst < u.maxEePairs && eePair0 && eePair1) {
                            eePair0[dst] = min(origEA, origEB);
                            eePair1[dst] = max(origEA, origEB);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

} // namespace

struct MeshletCcdCuda::Impl {
    MeshletCcdParams params{};
    uint32_t* d_meshletVerts = nullptr;
    uint32_t* d_meshletVertCount = nullptr;
    uint32_t* d_meshletOwnedVMask = nullptr;
    uint32_t* d_meshletFaceCount = nullptr;
    uint32_t* d_meshletFacesLocal = nullptr;
    uint32_t* d_meshletFacesOrig = nullptr;
    uint32_t* d_meshletEdgeCount = nullptr;
    uint16_t* d_meshletEdgesLocal = nullptr;
    uint32_t* d_meshletEdgesOrig = nullptr;
    uint32_t* d_adjOffsets = nullptr;
    uint32_t* d_adjIds = nullptr;
    uint32_t* d_ringOffsets = nullptr;
    uint32_t* d_ringNeighbors = nullptr;

    CcdBox32* d_meshletBoxes32 = nullptr;
    CcdBox32* d_superBoxes = nullptr;
    float4*   d_meshletMeanDisp = nullptr;
    float4*   d_witnessCache = nullptr;
    CcdActivePair* d_activePairs = nullptr;

    ~Impl() {
        cudaFree(d_meshletVerts); cudaFree(d_meshletVertCount); cudaFree(d_meshletOwnedVMask);
        cudaFree(d_meshletFaceCount); cudaFree(d_meshletFacesLocal); cudaFree(d_meshletFacesOrig);
        cudaFree(d_meshletEdgeCount); cudaFree(d_meshletEdgesLocal); cudaFree(d_meshletEdgesOrig);
        cudaFree(d_adjOffsets); cudaFree(d_adjIds); cudaFree(d_ringOffsets); cudaFree(d_ringNeighbors);
        cudaFree(d_meshletBoxes32); cudaFree(d_superBoxes); cudaFree(d_meshletMeanDisp);
        cudaFree(d_witnessCache); cudaFree(d_activePairs);
    }
};

MeshletCcdCuda::MeshletCcdCuda(const CollisionMesh& mesh) : impl(new Impl()) {
    const uint32_t vCnt = mesh.vertexCount, fCnt = mesh.faceCount, eCnt = mesh.edgeCount;
    std::vector<std::vector<uint32_t>> ringSets(vCnt);
    for (uint32_t e = 0; e < eCnt; ++e) {
        uint32_t u0 = mesh.edges[e * 2], u1 = mesh.edges[e * 2 + 1];
        ringSets[u0].push_back(u1); ringSets[u1].push_back(u0);
    }
    std::vector<uint32_t> ringOffsets(vCnt + 1, 0), ringNeighbors;
    for (uint32_t v = 0; v < vCnt; ++v) {
        auto& rs = ringSets[v];
        std::sort(rs.begin(), rs.end());
        rs.erase(std::unique(rs.begin(), rs.end()), rs.end());
        ringOffsets[v] = uint32_t(ringNeighbors.size());
        ringNeighbors.insert(ringNeighbors.end(), rs.begin(), rs.end());
    }
    ringOffsets[vCnt] = uint32_t(ringNeighbors.size());
    if (ringNeighbors.empty()) ringNeighbors.push_back(0);

    // Morton-sort face centroids in rest pose + greedy edge-sharing BFS meshlets
    // + explicit tail meshlets for loose edges and isolated vertices (1:1 parity with MeshletCcd.swift)
    std::vector<std::vector<uint32_t>> vertFaces(vCnt);
    std::vector<float3> fCentroids(fCnt, make_float3(0, 0, 0));
    float3 sLo = make_float3(1e30f, 1e30f, 1e30f), sHi = make_float3(-1e30f, -1e30f, -1e30f);
    for (uint32_t f = 0; f < fCnt; ++f) {
        uint32_t a = mesh.faces[f*3], b = mesh.faces[f*3+1], c = mesh.faces[f*3+2];
        vertFaces[a].push_back(f);
        vertFaces[b].push_back(f);
        vertFaces[c].push_back(f);
        float3 cen = make_float3(
            (mesh.restPositions[a*3 + 0] + mesh.restPositions[b*3 + 0] + mesh.restPositions[c*3 + 0]) / 3.0f,
            (mesh.restPositions[a*3 + 1] + mesh.restPositions[b*3 + 1] + mesh.restPositions[c*3 + 1]) / 3.0f,
            (mesh.restPositions[a*3 + 2] + mesh.restPositions[b*3 + 2] + mesh.restPositions[c*3 + 2]) / 3.0f
        );
        fCentroids[f] = cen;
        sLo.x = std::min(sLo.x, cen.x); sLo.y = std::min(sLo.y, cen.y); sLo.z = std::min(sLo.z, cen.z);
        sHi.x = std::max(sHi.x, cen.x); sHi.y = std::max(sHi.y, cen.y); sHi.z = std::max(sHi.z, cen.z);
    }
    float extX = std::max(sHi.x - sLo.x, 1e-6f);
    float extY = std::max(sHi.y - sLo.y, 1e-6f);
    float extZ = std::max(sHi.z - sLo.z, 1e-6f);
    auto part1by2 = [](uint32_t x) -> uint32_t {
        uint32_t n = x & 0x000003ffu;
        n = (n ^ (n << 16)) & 0xff0000ffu;
        n = (n ^ (n <<  8)) & 0x0300f00fu;
        n = (n ^ (n <<  4)) & 0x030c30c3u;
        n = (n ^ (n <<  2)) & 0x09249249u;
        return n;
    };
    auto morton3D = [&](const float3& p) -> uint32_t {
        float nx = std::min(0.999999f, std::max(0.0f, (p.x - sLo.x) / extX)) * 1024.0f;
        float ny = std::min(0.999999f, std::max(0.0f, (p.y - sLo.y) / extY)) * 1024.0f;
        float nz = std::min(0.999999f, std::max(0.0f, (p.z - sLo.z) / extZ)) * 1024.0f;
        return (part1by2(uint32_t(nx)) << 2) | (part1by2(uint32_t(ny)) << 1) | part1by2(uint32_t(nz));
    };
    std::vector<uint32_t> faceOrder(fCnt);
    for (uint32_t f = 0; f < fCnt; ++f) faceOrder[f] = f;
    std::stable_sort(faceOrder.begin(), faceOrder.end(), [&](uint32_t a, uint32_t b) {
        return morton3D(fCentroids[a]) < morton3D(fCentroids[b]);
    });

    struct BuiltM {
        std::vector<uint32_t> verts, facesLocal, facesOrig, edgesOrig;
        std::vector<uint16_t> edgesLocal;
        uint32_t ownedVMask = 0;
    };
    std::vector<BuiltM> built;
    std::vector<uint8_t> faceUsed(fCnt, 0), vertOwned(vCnt, 0), edgeOwned(eCnt, 0);
    std::vector<int> vertStamp(vCnt, -1), vertLocal(vCnt, -1);
    int curStamp = 0;
    for (uint32_t seedF : faceOrder) {
        if (faceUsed[seedF]) continue;
        curStamp++;
        BuiltM m;
        std::queue<uint32_t> q; q.push(seedF);
        while (!q.empty() && m.facesOrig.size() < 32) {
            uint32_t f = q.front(); q.pop();
            if (faceUsed[f]) continue;
            uint32_t v0 = mesh.faces[f*3], v1 = mesh.faces[f*3+1], v2 = mesh.faces[f*3+2];
            int nv = (vertStamp[v0] != curStamp) + (vertStamp[v1] != curStamp) + (vertStamp[v2] != curStamp);
            if (int(m.verts.size()) + nv > 32) continue;
            uint32_t e0 = mesh.faceEdges[f*3], e1 = mesh.faceEdges[f*3+1], e2 = mesh.faceEdges[f*3+2];
            int ne = (e0 < eCnt && !edgeOwned[e0]) + (e1 < eCnt && e1 != e0 && !edgeOwned[e1]) + (e2 < eCnt && e2 != e0 && e2 != e1 && !edgeOwned[e2]);
            if (int(m.edgesOrig.size()) + ne > 64) continue;

            faceUsed[f] = 1;
            for (uint32_t v : {v0, v1, v2}) {
                if (vertStamp[v] != curStamp) {
                    int li = int(m.verts.size());
                    vertStamp[v] = curStamp; vertLocal[v] = li;
                    m.verts.push_back(v);
                    if (!vertOwned[v]) { vertOwned[v] = 1; m.ownedVMask |= (1u << li); }
                }
            }
            m.facesLocal.push_back(uint32_t(vertLocal[v0]) | (uint32_t(vertLocal[v1]) << 8) | (uint32_t(vertLocal[v2]) << 16));
            m.facesOrig.push_back(f);
            for (uint32_t e : {e0, e1, e2}) {
                if (e < eCnt && !edgeOwned[e]) {
                    edgeOwned[e] = 1;
                    uint32_t eu0 = mesh.edges[e*2], eu1 = mesh.edges[e*2+1];
                    m.edgesLocal.push_back(uint16_t(vertLocal[eu0]) | (uint16_t(vertLocal[eu1]) << 8));
                    m.edgesOrig.push_back(e);
                }
            }
            for (uint32_t v : {v0, v1, v2}) {
                for (uint32_t nf : vertFaces[v]) {
                    if (faceUsed[nf]) continue;
                    uint32_t a = mesh.faces[nf*3], b = mesh.faces[nf*3+1], c = mesh.faces[nf*3+2];
                    int sh = (a == v0 || a == v1 || a == v2 ? 1 : 0)
                           + (b == v0 || b == v1 || b == v2 ? 1 : 0)
                           + (c == v0 || c == v1 || c == v2 ? 1 : 0);
                    if (sh >= 2) q.push(nf);
                }
            }
        }
        built.push_back(std::move(m));
    }

    // Pack any unowned loose edges into tail meshlets
    std::vector<uint32_t> looseE;
    for (uint32_t e = 0; e < eCnt; ++e) if (!edgeOwned[e]) looseE.push_back(e);
    size_t leIdx = 0;
    while (leIdx < looseE.size()) {
        curStamp++;
        BuiltM m;
        while (leIdx < looseE.size() && m.edgesOrig.size() < 64) {
            uint32_t e = looseE[leIdx];
            uint32_t u0 = mesh.edges[e * 2], u1 = mesh.edges[e * 2 + 1];
            int nv = (vertStamp[u0] != curStamp ? 1 : 0) + (vertStamp[u1] != curStamp ? 1 : 0);
            if (int(m.verts.size()) + nv > 32) break;
            ++leIdx;
            for (uint32_t v : {u0, u1}) {
                if (vertStamp[v] != curStamp) {
                    int li = int(m.verts.size());
                    vertStamp[v] = curStamp; vertLocal[v] = li;
                    m.verts.push_back(v);
                    if (!vertOwned[v]) { vertOwned[v] = 1; m.ownedVMask |= (1u << li); }
                }
            }
            edgeOwned[e] = 1;
            m.edgesLocal.push_back(uint16_t(vertLocal[u0]) | (uint16_t(vertLocal[u1]) << 8));
            m.edgesOrig.push_back(e);
        }
        built.push_back(std::move(m));
    }

    // Pack any isolated (unreferenced) vertices into tail meshlets
    std::vector<uint32_t> looseV;
    for (uint32_t v = 0; v < vCnt; ++v) if (!vertOwned[v]) looseV.push_back(v);
    size_t lvIdx = 0;
    while (lvIdx < looseV.size()) {
        BuiltM m;
        size_t end = std::min(looseV.size(), lvIdx + 32);
        for (size_t k = lvIdx; k < end; ++k) {
            uint32_t lIdx = uint32_t(m.verts.size());
            m.verts.push_back(looseV[k]);
            m.ownedVMask |= (1u << lIdx);
        }
        lvIdx = end;
        built.push_back(std::move(m));
    }

    const uint32_t M = std::max<uint32_t>(1u, uint32_t(built.size()));
    const uint32_t maxAct = std::max<uint32_t>(65536u, M * 96u);
    impl->params = {vCnt, fCnt, eCnt, M, maxAct, 0, 0, 0, 0.002f, 1e-6f, 0u, 0u};

    std::vector<std::vector<uint32_t>> vertM(vCnt);
    for (uint32_t mi = 0; mi < built.size(); ++mi)
        for (uint32_t v : built[mi].verts) vertM[v].push_back(mi);
    std::vector<std::set<uint32_t>> adjS(M);
    for (uint32_t v = 0; v < vCnt; ++v) {
        for (uint32_t m1 : vertM[v]) {
            for (uint32_t m2 : vertM[v]) if (m2 > m1) adjS[m1].insert(m2);
            for (uint32_t nv : ringSets[v])
                for (uint32_t m2 : vertM[nv]) if (m2 != m1) adjS[std::min(m1, m2)].insert(std::max(m1, m2));
        }
    }
    std::vector<uint32_t> adjOffsets(M + 1, 0), adjIds;
    for (uint32_t m = 0; m < M; ++m) {
        adjOffsets[m] = uint32_t(adjIds.size());
        adjIds.insert(adjIds.end(), adjS[m].begin(), adjS[m].end());
    }
    adjOffsets[M] = uint32_t(adjIds.size());
    if (adjIds.empty()) adjIds.push_back(0);

    std::vector<uint32_t> fVerts(M * 32, 0), fVCnt(M, 0), fOMask(M, 0), fFCnt(M, 0), fFLoc(M * 32, 0), fFOrig(M * 32, 0xFFFFFFFFu), fECnt(M, 0), fEOrig(M * 64, 0xFFFFFFFFu);
    std::vector<uint16_t> fELoc(M * 64, 0);
    for (uint32_t mi = 0; mi < built.size(); ++mi) {
        const auto& m = built[mi];
        fVCnt[mi] = uint32_t(m.verts.size()); fOMask[mi] = m.ownedVMask;
        uint32_t padV = m.verts.empty() ? 0u : m.verts[0];
        for (uint32_t k = 0; k < 32; ++k) fVerts[mi*32 + k] = (k < m.verts.size()) ? m.verts[k] : padV;
        fFCnt[mi] = uint32_t(m.facesOrig.size());
        for (size_t k = 0; k < m.facesOrig.size(); ++k) { fFLoc[mi*32 + k] = m.facesLocal[k]; fFOrig[mi*32 + k] = m.facesOrig[k]; }
        fECnt[mi] = uint32_t(m.edgesOrig.size());
        for (size_t k = 0; k < m.edgesOrig.size(); ++k) { fELoc[mi*64 + k] = m.edgesLocal[k]; fEOrig[mi*64 + k] = m.edgesOrig[k]; }
    }

    auto upload = [](auto*& dst, const auto& vec) {
        using T = typename std::decay<decltype(vec)>::type::value_type;
        size_t bytes = std::max<size_t>(16, vec.size() * sizeof(T));
        cudaMalloc(&dst, bytes);
        if (!vec.empty()) cudaMemcpy(dst, vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice);
    };
    upload(impl->d_meshletVerts, fVerts); upload(impl->d_meshletVertCount, fVCnt);
    upload(impl->d_meshletOwnedVMask, fOMask); upload(impl->d_meshletFaceCount, fFCnt);
    upload(impl->d_meshletFacesLocal, fFLoc); upload(impl->d_meshletFacesOrig, fFOrig);
    upload(impl->d_meshletEdgeCount, fECnt); upload(impl->d_meshletEdgesLocal, fELoc);
    upload(impl->d_meshletEdgesOrig, fEOrig); upload(impl->d_adjOffsets, adjOffsets);
    upload(impl->d_adjIds, adjIds); upload(impl->d_ringOffsets, ringOffsets);
    upload(impl->d_ringNeighbors, ringNeighbors);

    uint32_t numBlk = (M + 31u) >> 5u, numSuperBlk = (numBlk + 31u) >> 5u;
    cudaMalloc(&impl->d_meshletBoxes32, std::max<size_t>(1, numBlk) * sizeof(CcdBox32));
    cudaMalloc(&impl->d_superBoxes, std::max<size_t>(1, numSuperBlk) * sizeof(CcdBox32));
    cudaMalloc(&impl->d_meshletMeanDisp, M * sizeof(float4));
    cudaMalloc(&impl->d_witnessCache, M * FCD_CCD_WITNESS_WAYS * sizeof(float4));
    cudaMalloc(&impl->d_activePairs, maxAct * sizeof(CcdActivePair));
    cudaMemset(impl->d_witnessCache, 0xFF, M * FCD_CCD_WITNESS_WAYS * sizeof(float4));
}

MeshletCcdCuda::~MeshletCcdCuda() { delete impl; }

uint32_t MeshletCcdCuda::activePairCapacity() const {
    return impl ? impl->params.maxActivePairs : 0u;
}

bool MeshletCcdCuda::reserveActivePairs(uint32_t minActivePairs) {
    if (!impl) return false;
    if (minActivePairs <= impl->params.maxActivePairs) return true;
    const uint64_t M = impl->params.meshletCount;
    const uint64_t maxTheoretical = M * (M + 1ull) / 2ull;
    const uint64_t doubled = uint64_t(impl->params.maxActivePairs) * 2ull;
    uint64_t target64 = std::max<uint64_t>(minActivePairs, std::min(std::max<uint64_t>(minActivePairs, maxTheoretical), doubled));
    if (target64 > UINT32_MAX) target64 = minActivePairs;
    const uint32_t target = static_cast<uint32_t>(target64);
    CcdActivePair* newPairs = nullptr;
    if (cudaMalloc(&newPairs, std::max<size_t>(1, target) * sizeof(CcdActivePair)) != cudaSuccess) {
        return false;
    }
    cudaFree(impl->d_activePairs);
    impl->d_activePairs = newPairs;
    impl->params.maxActivePairs = target;
    return true;
}

void MeshletCcdCuda::reset(cudaStream_t stream) {
    cudaMemsetAsync(impl->d_witnessCache, 0xFF, impl->params.meshletCount * FCD_CCD_WITNESS_WAYS * sizeof(float4), stream);
}

cudaError_t MeshletCcdCuda::encodeDetectCCD(
    const float* d_pos0, const float* d_pos1, float queryRadius, uint32_t mode,
    uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1,
    uint32_t* d_counters, uint32_t maxVtPairs, uint32_t maxEePairs, cudaStream_t stream
) {
    MeshletCcdParams u = impl->params;
    u.queryRadius = fmaxf(0.0f, queryRadius);
    u.mode = mode;
    u.maxVtPairs = maxVtPairs;
    u.maxEePairs = maxEePairs;

    uint32_t numBlk = std::max<uint32_t>(1u, (u.meshletCount + 31u) >> 5u);
    ccd_build_meshlets_kernel<<<numBlk, 256, 0, stream>>>(
        u, impl->d_meshletVerts, impl->d_meshletVertCount,
        d_pos0, d_pos1, impl->d_meshletBoxes32,
        impl->d_superBoxes, impl->d_meshletMeanDisp, d_counters);

    uint32_t midBlocks = std::max<uint32_t>(1u, (u.meshletCount + 3u) >> 2u);
    ccd_midphase_cull_kernel<<<midBlocks, 128, 0, stream>>>(
        u, impl->d_meshletVerts, impl->d_meshletVertCount, d_pos0, d_pos1,
        impl->d_meshletBoxes32, impl->d_superBoxes, impl->d_meshletMeanDisp,
        impl->d_adjOffsets, impl->d_adjIds, impl->d_witnessCache,
        impl->d_activePairs, d_counters);

    uint32_t narrowBlocks = std::min<uint32_t>(2048u, std::max<uint32_t>(1u, u.meshletCount * 2u));
    ccd_narrowphase_kernel<<<narrowBlocks, 128, 0, stream>>>(
        u, impl->d_activePairs, d_counters, impl->d_meshletVerts, impl->d_meshletVertCount,
        impl->d_meshletOwnedVMask, impl->d_meshletFaceCount, impl->d_meshletFacesLocal,
        impl->d_meshletFacesOrig, impl->d_meshletEdgeCount, impl->d_meshletEdgesLocal,
        impl->d_meshletEdgesOrig, d_pos0, d_pos1, impl->d_meshletMeanDisp,
        impl->d_ringOffsets, impl->d_ringNeighbors, d_vtV, d_vtF, d_ee0, d_ee1);

    return cudaGetLastError();
}

__global__ void ccd_emit_candidates_kernel(
    MeshletCcdParams u,
    const CcdActivePair* __restrict__ activePairs,
    uint32_t* __restrict__ counters,
    const uint32_t* __restrict__ meshletVerts,
    const uint32_t* __restrict__ meshletVertCount,
    const uint32_t* __restrict__ meshletOwnedVMask,
    const uint32_t* __restrict__ meshletFaceCount,
    const uint32_t* __restrict__ meshletFacesLocal,
    const uint32_t* __restrict__ meshletFacesOrig,
    const uint32_t* __restrict__ meshletEdgeCount,
    const uint16_t* __restrict__ meshletEdgesLocal,
    const uint32_t* __restrict__ meshletEdgesOrig,
    const float* __restrict__ pos0,
    const float* __restrict__ pos1,
    const float4* __restrict__ meshletMeanDisp,
    int2* __restrict__ vfOverlaps,
    int2* __restrict__ eeOverlaps
) {
    const uint32_t sgId = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t totalPairs = min(counters[2], u.maxActivePairs);
    const uint32_t stride = gridDim.x * 4u;

    __shared__ uint32_t sOrigVA[4][32], sOrigVB[4][32];
    __shared__ float3   sA0[4][32], sA1[4][32], sB0[4][32], sB1[4][32];
    __shared__ float3   sBoxLo[4][64], sBoxHi[4][64];
    __shared__ uint32_t sTargetOrig[4][64];
    __shared__ uint3    sTargetVerts[4][64];

    for (uint32_t pairIdx = blockIdx.x * 4u + sgId; pairIdx < totalPairs; pairIdx += stride) {
        CcdActivePair ap = activePairs[pairIdx];
        uint32_t mA = ap.mA, mB = ap.mB_flags & FCD_CCD_PAIR_ID_MASK;
        bool sameM = (mA == mB);

        uint32_t vCntA = meshletVertCount[mA], vCntB = meshletVertCount[mB];
        uint32_t ovA = (lane < vCntA) ? meshletVerts[mA * 32u + lane] : 0u;
        uint32_t ovB = (lane < vCntB) ? meshletVerts[mB * 32u + lane] : 0u;
        sOrigVA[sgId][lane] = ovA; sOrigVB[sgId][lane] = ovB;
        sA0[sgId][lane] = (lane < vCntA && ovA < u.vertexCount) ? readV3(pos0, ovA) : make_float3(0, 0, 0);
        sA1[sgId][lane] = (lane < vCntA && ovA < u.vertexCount) ? readV3(pos1, ovA) : make_float3(0, 0, 0);
        sB0[sgId][lane] = (lane < vCntB && ovB < u.vertexCount) ? readV3(pos0, ovB) : make_float3(0, 0, 0);
        sB1[sgId][lane] = (lane < vCntB && ovB < u.vertexCount) ? readV3(pos1, ovB) : make_float3(0, 0, 0);
        __syncwarp();

        float4 mA4 = meshletMeanDisp[mA], mB4 = meshletMeanDisp[mB];
        float3 dMean = sameM
            ? make_float3(mA4.x, mA4.y, mA4.z)
            : make_float3(0.5f*(mA4.x+mB4.x), 0.5f*(mA4.y+mB4.y), 0.5f*(mA4.z+mB4.z));
        float locMax = fmaxf(
            fmaxf((lane < vCntA) ? ccdMaxAbs3(sA0[sgId][lane]) : 0.0f, (lane < vCntA) ? ccdMaxAbs3(f3_sub(sA1[sgId][lane], dMean)) : 0.0f),
            fmaxf((lane < vCntB) ? ccdMaxAbs3(sB0[sgId][lane]) : 0.0f, (lane < vCntB) ? ccdMaxAbs3(f3_sub(sB1[sgId][lane], dMean)) : 0.0f));
        float rPad = u.queryRadius + 2.0e-6f * fmaxf(warpMaxF(locMax), u.queryRadius) + 1.0e-12f;

        uint32_t numPasses = sameM ? 1u : 2u;
        for (uint32_t pass = 0u; pass < numPasses; ++pass) {
            uint32_t srcM = (pass == 0u) ? mA : mB, dstM = (pass == 0u) ? mB : mA;
            uint32_t srcVCnt = (pass == 0u) ? vCntA : vCntB, dstFCnt = meshletFaceCount[dstM];
            uint32_t ownedMask = meshletOwnedVMask[srcM];

            float3 fLo = make_float3(1e30f, 1e30f, 1e30f), fHi = make_float3(-1e30f, -1e30f, -1e30f);
            if (lane < dstFCnt) {
                uint32_t fp = meshletFacesLocal[dstM * 32u + lane];
                uint32_t ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                float3 fa0 = (pass == 0u) ? sB0[sgId][ia] : sA0[sgId][ia];
                float3 fb0 = (pass == 0u) ? sB0[sgId][ib] : sA0[sgId][ib];
                float3 fc0 = (pass == 0u) ? sB0[sgId][ic] : sA0[sgId][ic];
                float3 fa1 = f3_sub((pass == 0u) ? sB1[sgId][ia] : sA1[sgId][ia], dMean);
                float3 fb1 = f3_sub((pass == 0u) ? sB1[sgId][ib] : sA1[sgId][ib], dMean);
                float3 fc1 = f3_sub((pass == 0u) ? sB1[sgId][ic] : sA1[sgId][ic], dMean);
                fLo = f3_min(f3_min(fa0, f3_min(fb0, fc0)), f3_min(fa1, f3_min(fb1, fc1)));
                fHi = f3_max(f3_max(fa0, f3_max(fb0, fc0)), f3_max(fa1, f3_max(fb1, fc1)));
                sBoxLo[sgId][lane] = fLo; sBoxHi[sgId][lane] = fHi;
                sTargetOrig[sgId][lane] = meshletFacesOrig[dstM * 32u + lane];
                sTargetVerts[sgId][lane] = make_uint3(
                    (pass == 0u) ? sOrigVB[sgId][ia] : sOrigVA[sgId][ia],
                    (pass == 0u) ? sOrigVB[sgId][ib] : sOrigVA[sgId][ib],
                    (pass == 0u) ? sOrigVB[sgId][ic] : sOrigVA[sgId][ic]);
            }
            float3 dstLo = warpMinF3(fLo), dstHi = warpMaxF3(fHi);
            __syncwarp();

            bool actV = (lane < srcVCnt) && (((ownedMask >> lane) & 1u) != 0u);
            uint32_t origV = actV ? ((pass == 0u) ? sOrigVA[sgId][lane] : sOrigVB[sgId][lane]) : 0u;
            float3 v0 = (pass == 0u) ? sA0[sgId][lane] : sB0[sgId][lane];
            float3 v1 = (pass == 0u) ? sA1[sgId][lane] : sB1[sgId][lane];
            float3 vLo = f3_sub(f3_min(v0, f3_sub(v1, dMean)), make_float3(rPad, rPad, rPad));
            float3 vHi = f3_add(f3_max(v0, f3_sub(v1, dMean)), make_float3(rPad, rPad, rPad));
            bool inTot = actV && vHi.x >= dstLo.x && dstHi.x >= vLo.x && vHi.y >= dstLo.y && dstHi.y >= vLo.y && vHi.z >= dstLo.z && dstHi.z >= vLo.z;
            if (__any_sync(0xFFFFFFFFu, inTot)) {
                for (uint32_t fi = 0u; fi < dstFCnt; ++fi) {
                    bool cand = false;
                    uint32_t origF = sTargetOrig[sgId][fi];
                    if (inTot && vHi.x >= sBoxLo[sgId][fi].x && sBoxHi[sgId][fi].x >= vLo.x &&
                        vHi.y >= sBoxLo[sgId][fi].y && sBoxHi[sgId][fi].y >= vLo.y &&
                        vHi.z >= sBoxLo[sgId][fi].z && sBoxHi[sgId][fi].z >= vLo.z) {
                        uint3 fv = sTargetVerts[sgId][fi];
                        cand = (origV != fv.x && origV != fv.y && origV != fv.z);
                    }
                    if (__any_sync(0xFFFFFFFFu, cand)) {
                        uint32_t dst = 0u;
                        warpReserveSlots(cand ? 1u : 0u, &counters[0], dst);
                        if (cand && dst < u.maxVtPairs && vfOverlaps) {
                            vfOverlaps[dst] = make_int2(static_cast<int>(origV), static_cast<int>(origF));
                        }
                    }
                }
            }
            __syncwarp();
        }

        uint32_t eCntA = meshletEdgeCount[mA], eCntB = meshletEdgeCount[mB];
        if (eCntA == 0u || eCntB == 0u) continue;
        float3 eTotLo = make_float3(1e30f, 1e30f, 1e30f), eTotHi = make_float3(-1e30f, -1e30f, -1e30f);
        for (uint32_t blkE = 0u; blkE < 64u; blkE += 32u) {
            uint32_t idxB = blkE + lane;
            float3 elo = make_float3(1e30f, 1e30f, 1e30f), ehi = make_float3(-1e30f, -1e30f, -1e30f);
            if (idxB < eCntB) {
                uint16_t el = meshletEdgesLocal[mB * 64u + idxB];
                uint32_t ia = el & 31u, ib = (el >> 8u) & 31u;
                float3 p0 = sB0[sgId][ia], q0 = sB0[sgId][ib];
                float3 p1 = f3_sub(sB1[sgId][ia], dMean), q1 = f3_sub(sB1[sgId][ib], dMean);
                elo = f3_min(f3_min(p0, q0), f3_min(p1, q1));
                ehi = f3_max(f3_max(p0, q0), f3_max(p1, q1));
                sBoxLo[sgId][idxB] = elo; sBoxHi[sgId][idxB] = ehi;
                sTargetOrig[sgId][idxB] = meshletEdgesOrig[mB * 64u + idxB];
                sTargetVerts[sgId][idxB] = make_uint3(sOrigVB[sgId][ia], sOrigVB[sgId][ib], ia | (ib << 8u));
            }
            eTotLo = f3_min(eTotLo, warpMinF3(elo));
            eTotHi = f3_max(eTotHi, warpMaxF3(ehi));
        }
        __syncwarp();

        for (uint32_t blkA = 0u; blkA < eCntA; blkA += 32u) {
            uint32_t idxA = blkA + lane;
            bool actE = (idxA < eCntA);
            uint32_t origEA = 0u, u0 = 0u, u1 = 0u;
            float3 aLo = make_float3(1e30f,1e30f,1e30f), aHi = make_float3(-1e30f,-1e30f,-1e30f);
            if (actE) {
                uint16_t el = meshletEdgesLocal[mA * 64u + idxA];
                uint32_t ia = el & 31u, ib = (el >> 8u) & 31u;
                origEA = meshletEdgesOrig[mA * 64u + idxA];
                u0 = sOrigVA[sgId][ia]; u1 = sOrigVA[sgId][ib];
                float3 a0_0 = sA0[sgId][ia], a1_0 = sA0[sgId][ib], a0_1 = sA1[sgId][ia], a1_1 = sA1[sgId][ib];
                aLo = f3_sub(f3_min(f3_min(a0_0, a1_0), f3_min(f3_sub(a0_1, dMean), f3_sub(a1_1, dMean))), make_float3(rPad, rPad, rPad));
                aHi = f3_add(f3_max(f3_max(a0_0, a1_0), f3_max(f3_sub(a0_1, dMean), f3_sub(a1_1, dMean))), make_float3(rPad, rPad, rPad));
            }
            bool inETot = actE && aHi.x >= eTotLo.x && eTotHi.x >= aLo.x && aHi.y >= eTotLo.y && eTotHi.y >= aLo.y && aHi.z >= eTotLo.z && eTotHi.z >= aLo.z;
            if (__any_sync(0xFFFFFFFFu, inETot)) {
                uint32_t startB = sameM ? (blkA + 1u) : 0u;
                for (uint32_t idxB = startB; idxB < eCntB; ++idxB) {
                    bool cand = false;
                    uint32_t origEB = sTargetOrig[sgId][idxB];
                    if (inETot && (!sameM || idxB > idxA) &&
                        aHi.x >= sBoxLo[sgId][idxB].x && sBoxHi[sgId][idxB].x >= aLo.x &&
                        aHi.y >= sBoxLo[sgId][idxB].y && sBoxHi[sgId][idxB].y >= aLo.y &&
                        aHi.z >= sBoxLo[sgId][idxB].z && sBoxHi[sgId][idxB].z >= aLo.z) {
                        uint3 tv = sTargetVerts[sgId][idxB];
                        cand = (u0 != tv.x && u0 != tv.y && u1 != tv.x && u1 != tv.y);
                    }
                    if (__any_sync(0xFFFFFFFFu, cand)) {
                        uint32_t dst = 0u;
                        warpReserveSlots(cand ? 1u : 0u, &counters[1], dst);
                        if (cand && dst < u.maxEePairs && eeOverlaps) {
                            eeOverlaps[dst] = make_int2(static_cast<int>(min(origEA, origEB)), static_cast<int>(max(origEA, origEB)));
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

cudaError_t MeshletCcdCuda::encodeFilterPrimitiveCandidates(
    const float* d_pos0, const float* d_pos1, float queryRadius, uint32_t mode,
    int2* d_vfOverlaps, int2* d_eeOverlaps,
    uint32_t* d_counters, uint32_t maxVfOverlaps, uint32_t maxEeOverlaps, cudaStream_t stream
) {
    MeshletCcdParams u = impl->params;
    u.queryRadius = fmaxf(0.0f, queryRadius);
    u.mode = mode;
    u.maxVtPairs = maxVfOverlaps;
    u.maxEePairs = maxEeOverlaps;

    uint32_t numBlk = std::max<uint32_t>(1u, (u.meshletCount + 31u) >> 5u);
    ccd_build_meshlets_kernel<<<numBlk, 256, 0, stream>>>(
        u, impl->d_meshletVerts, impl->d_meshletVertCount,
        d_pos0, d_pos1, impl->d_meshletBoxes32,
        impl->d_superBoxes, impl->d_meshletMeanDisp, d_counters);

    uint32_t midBlocks = std::max<uint32_t>(1u, (u.meshletCount + 3u) >> 2u);
    ccd_midphase_cull_kernel<<<midBlocks, 128, 0, stream>>>(
        u, impl->d_meshletVerts, impl->d_meshletVertCount, d_pos0, d_pos1,
        impl->d_meshletBoxes32, impl->d_superBoxes, impl->d_meshletMeanDisp,
        impl->d_adjOffsets, impl->d_adjIds, impl->d_witnessCache,
        impl->d_activePairs, d_counters);

    uint32_t emitBlocks = std::min<uint32_t>(2048u, std::max<uint32_t>(1u, u.meshletCount * 2u));
    ccd_emit_candidates_kernel<<<emitBlocks, 128, 0, stream>>>(
        u, impl->d_activePairs, d_counters, impl->d_meshletVerts, impl->d_meshletVertCount,
        impl->d_meshletOwnedVMask, impl->d_meshletFaceCount, impl->d_meshletFacesLocal,
        impl->d_meshletFacesOrig, impl->d_meshletEdgeCount, impl->d_meshletEdgesLocal,
        impl->d_meshletEdgesOrig, d_pos0, d_pos1, impl->d_meshletMeanDisp,
        d_vfOverlaps, d_eeOverlaps);

    return cudaGetLastError();
}

} // namespace fcd
