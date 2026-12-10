#include <metal_stdlib>
using namespace metal;
#include "fcd_ccd_common.h"

// ============================================================================
// MeshletCcd.metal — Conservative Spatio-Temporal Meshlet CCD (Metal 3)
//   1. ccd_build_meshlets  : Swept FP16 SuperBox32/MeshletBox32 + mean disp.
//   2. ccd_midphase_cull   : 32-lane SIMDgroup co-moving ST-Hull / Root-GJK.
//   3. ccd_narrowphase     : Co-moving SRAM culling + shared fcd_ccd_common.h.
// ============================================================================

struct CcdBox32 {
    half minX[32], minY[32], minZ[32];
    half maxX[32], maxY[32], maxZ[32];
}; // 384 bytes

inline float3 ccdReadV3(device const float* arr, uint idx) {
    uint o = idx * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline half3 ccdRoundDownHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v - max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) > v);
}

inline half3 ccdRoundUpHalf3(float3 v) {
    half3 h = half3(v);
    return select(h, half3(v + max(abs(v) * 1.0e-3f, float3(6.2e-5f))), float3(h) < v);
}

inline void ccdStoreBox32(device CcdBox32* boxes, uint idx, float3 lo, float3 hi) {
    uint blk = idx >> 5u, sl = idx & 31u;
    half3 loH = ccdRoundDownHalf3(lo), hiH = ccdRoundUpHalf3(hi);
    boxes[blk].minX[sl] = loH.x; boxes[blk].minY[sl] = loH.y; boxes[blk].minZ[sl] = loH.z;
    boxes[blk].maxX[sl] = hiH.x; boxes[blk].maxY[sl] = hiH.y; boxes[blk].maxZ[sl] = hiH.z;
}

inline bool ccdIs1RingCSR(
    uint v, uint target,
    device const uint* ringOffsets,
    device const uint* ringNeighbors
) {
    uint beg = ringOffsets[v], end = ringOffsets[v + 1u];
    // Binary search on sorted CSR 1-ring list
    uint lo = beg, hi = end;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint val = ringNeighbors[mid];
        if (val == target) return true;
        if (val < target) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}

inline bool ccdIsAdjMeshlet(
    uint mA, uint mB,
    device const uint* adjOffsets,
    device const uint* adjIds
) {
    uint lo = adjOffsets[mA], hi = adjOffsets[mA + 1u];
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint val = adjIds[mid];
        if (val == mB) return true;
        if (val < mB) lo = mid + 1u;
        else hi = mid;
    }
    return false;
}


// ============================================================================
// Kernel 1: Build Swept MeshletBox32, SuperBox32, and Co-Moving Mean Displacement
// ============================================================================

kernel void ccd_build_meshlets(
    constant MeshletCcdParams& u           [[buffer(0)]],
    device const uint* meshletVerts        [[buffer(1)]], // [M * 32]
    device const uint* meshletVertCount    [[buffer(2)]], // [M]
    device const float* pos0               [[buffer(3)]],
    device const float* pos1               [[buffer(4)]],
    device CcdBox32* meshletBoxes32        [[buffer(5)]],
    device CcdBox32* superBoxes            [[buffer(6)]],
    device float4* meshletMeanDisp         [[buffer(7)]], // xyz = mean(p1 - p0), w = 0
    device atomic_uint* counters           [[buffer(8)]], // [0]=vtCount, [1]=eeCount, [2]=activePairCount
    uint blk  [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (blk == 0u && lid == 0u) {
        atomic_store_explicit(&counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&counters[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&counters[2], 0u, memory_order_relaxed);
    }
    uint numBlk = (u.meshletCount + 31u) >> 5u;
    if (blk >= numBlk) return;

    threadgroup packed_float3 sLo[8], sHi[8];
    float3 sgLo(1.0e10f), sgHi(-1.0e10f);

    for (uint it = 0u; it < 4u; it++) {
        uint m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            uint vCnt = meshletVertCount[m];
            bool actV = (lane < vCnt);
            uint ov = meshletVerts[m * 32u + (actV ? lane : 0u)];
            float3 p0 = (ov < u.vertexCount) ? ccdReadV3(pos0, ov) : float3(0.0f);
            float3 p1 = (ov < u.vertexCount) ? ccdReadV3(pos1, ov) : float3(0.0f);

            float3 vLo = min(p0, p1), vHi = max(p0, p1);
            float3 lo = simd_min(vLo), hi = simd_max(vHi);
            float3 dispSum = simd_sum(actV ? (p1 - p0) : float3(0.0f));
            float3 dMean = dispSum / float(max(vCnt, 1u));

            if (lane == 0u) {
                ccdStoreBox32(meshletBoxes32, m, lo, hi);
                meshletMeanDisp[m] = float4(dMean, 0.0f);
                sgLo = min(sgLo, lo);
                sgHi = max(sgHi, hi);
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
        ccdStoreBox32(superBoxes, blk, outLo, outHi);
    }
}

// ============================================================================
// Kernel 2: 32-Lane SIMDgroup Space-Time Convex-Hull Mid-Phase + Witness Cache
//           (1 SIMDgroup = 1 Source Meshlet mA, canonical mA <= mB)
// ============================================================================

inline float ccdSimdSyncSupport(
    bool actA, float3 a0, float3 a1,
    bool actB, float3 b0, float3 b1,
    float ta, float tb, float3 dir,
    thread float3& outPt
) {
    float3 aa = mix(a0, a1, ta), ab = mix(a0, a1, tb);
    float3 ba = mix(b0, b1, ta), bb = mix(b0, b1, tb);

    float da = actA ? dot(dir, aa) : -1.0e30f;
    float db = actA ? dot(dir, ab) : -1.0e30f;
    float ea = actB ? dot(dir, ba) :  1.0e30f;
    float eb = actB ? dot(dir, bb) :  1.0e30f;

    float maxAa = simd_max(da), minBa = simd_min(ea);
    float maxAb = simd_max(db), minBb = simd_min(eb);

    if (maxAa - minBa >= maxAb - minBb) {
        uint winA = ctz(uint(simd_vote::vote_t(simd_ballot(actA && (da == maxAa)))));
        uint winB = ctz(uint(simd_vote::vote_t(simd_ballot(actB && (ea == minBa)))));
        float3 pa = float3(simd_shuffle(aa.x, ushort(winA)), simd_shuffle(aa.y, ushort(winA)), simd_shuffle(aa.z, ushort(winA)));
        float3 pb = float3(simd_shuffle(ba.x, ushort(winB)), simd_shuffle(ba.y, ushort(winB)), simd_shuffle(ba.z, ushort(winB)));
        outPt = pa - pb;
        return maxAa - minBa;
    } else {
        uint winA = ctz(uint(simd_vote::vote_t(simd_ballot(actA && (db == maxAb)))));
        uint winB = ctz(uint(simd_vote::vote_t(simd_ballot(actB && (eb == minBb)))));
        float3 pa = float3(simd_shuffle(ab.x, ushort(winA)), simd_shuffle(ab.y, ushort(winA)), simd_shuffle(ab.z, ushort(winA)));
        float3 pb = float3(simd_shuffle(bb.x, ushort(winB)), simd_shuffle(bb.y, ushort(winB)), simd_shuffle(bb.z, ushort(winB)));
        outPt = pa - pb;
        return maxAb - minBb;
    }
}

inline bool ccdSimdStHullSeparatedIv(
    bool actA, float3 a0, float3 a1,
    bool actB, float3 b0, float3 b1,
    float ta, float tb, float rSafe, float fpSep, float pairSpan,
    bool tryWitness, bool axisOnly, thread float3& inoutW
) {
    float3 supPt;
    if (tryWitness) {
        if (ccdSimdSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, inoutW, supPt) < -rSafe) return true;
        if (ccdSimdSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, -inoutW, supPt) < -rSafe) {
            inoutW = -inoutW;
            return true;
        }
    }
    if (axisOnly) return false;

    float3 simplex[4];
    uint sz = 1u;
    float3 initDir = tryWitness ? inoutW : float3(0.0f, 1.0f, 0.0f);
    if (dot(initDir, initDir) < 1.0e-12f) initDir = float3(0.0f, 1.0f, 0.0f);
    float initProj = ccdSimdSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, initDir, simplex[0]);
    if (initProj < -rSafe) { inoutW = initDir; return true; }

    float rClose = rSafe + fpSep;
    float dupTol2 = 1.0e-14f * max(pairSpan * pairSpan, 1.0e-24f);
    for (uint iter = 0u; iter < 18u; iter++) {
        float3 v = ccdSimplexClosestToOrigin(simplex, sz);
        float vl2 = dot(v, v);
        if (vl2 <= rClose * rClose) return false;
        float3 dir = (-v) * (1.0f / sqrt(vl2));
        float maxProj = ccdSimdSyncSupport(actA, a0, a1, actB, b0, b1, ta, tb, dir, supPt);
        if (maxProj < -rSafe) {
            inoutW = dir;
            return true;
        }
        if (maxProj - dot(dir, v) <= 1.0e-6f * max(pairSpan, sqrt(vl2))) return false;
        bool dup = false;
        for (uint i = 0u; i < sz; i++) {
            if (dot(simplex[i] - supPt, simplex[i] - supPt) <= dupTol2) { dup = true; break; }
        }
        if (dup || sz >= 4u) return false;
        simplex[sz++] = supPt;
    }
    return false;
}

kernel void ccd_midphase_cull(
    constant MeshletCcdParams& u           [[buffer(0)]],
    device const uint* meshletVerts        [[buffer(1)]],
    device const uint* meshletVertCount    [[buffer(2)]],
    device const float* pos0               [[buffer(3)]],
    device const float* pos1               [[buffer(4)]],
    device const CcdBox32* meshletBoxes32  [[buffer(5)]],
    device const CcdBox32* superBoxes      [[buffer(6)]],
    device const float4* meshletMeanDisp   [[buffer(7)]],
    device const uint* adjOffsets          [[buffer(8)]],
    device const uint* adjIds              [[buffer(9)]],
    device float4* witnessCache            [[buffer(10)]], // [M * 8]: xyz = unit normal, w = as_type<float>(mB)
    device CcdActivePair* activePairs      [[buffer(11)]],
    device atomic_uint* counters           [[buffer(12)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint mA = tgId * 4u + sgId;
    if (mA >= u.meshletCount) return;

    uint vCntA = meshletVertCount[mA];
    bool actA = (lane < vCntA);
    uint ovA = meshletVerts[mA * 32u + (actA ? lane : 0u)];
    float3 a0 = (ovA < u.vertexCount) ? ccdReadV3(pos0, ovA) : float3(0.0f);
    float3 a1 = (ovA < u.vertexCount) ? ccdReadV3(pos1, ovA) : float3(0.0f);
    float4 meanA4 = meshletMeanDisp[mA];

    // 1. Always emit intra-meshlet self-pair (mA, mA) conservatively
    //    (a local normal cone < 90 deg does not rule out global multi-turn ribbon self-overlap).
    if (lane == 0u) {
        uint slot = atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
        if (slot < u.maxActivePairs) {
            activePairs[slot] = { mA, mA | FCD_CCD_ADJ_PAIR_BIT, 0.0f, 1.0f, 0.0f, 0.0f };
        }
    }

    float3 aSweptLo = simd_min(min(a0, a1));
    float3 aSweptHi = simd_max(max(a0, a1));
    float aScale = max(max(ccdMaxAbs3(aSweptLo), ccdMaxAbs3(aSweptHi)), u.queryRadius);
    float rPad = u.queryRadius + 2.0e-6f * aScale + 1.0e-12f;
    half3 aLoH = ccdRoundDownHalf3(aSweptLo - float3(rPad));
    half3 aHiH = ccdRoundUpHalf3(aSweptHi + float3(rPad));

    uint numBlk = (u.meshletCount + 31u) >> 5u;
    uint numSuperBlk = (numBlk + 31u) >> 5u;

    for (uint sb = 0u; sb < numSuperBlk; sb++) {
        uint s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < numBlk && ((s + 1u) << 5u) > mA) {
            half3 sLo = half3(superBoxes[sb].minX[lane], superBoxes[sb].minY[lane], superBoxes[sb].minZ[lane]);
            half3 sHi = half3(superBoxes[sb].maxX[lane], superBoxes[sb].maxY[lane], superBoxes[sb].maxZ[lane]);
            sHit = all(aHiH >= sLo) && all(sHi >= aLoH);
        }
        uint sMask = uint(simd_vote::vote_t(simd_ballot(sHit)));
        while (sMask != 0u) {
            uint blk = (sb << 5u) + ctz(sMask);
            sMask &= (sMask - 1u);

            uint mB = (blk << 5u) + lane;
            bool mHit = false;
            if (mB > mA && mB < u.meshletCount) {
                half3 bLo = half3(meshletBoxes32[blk].minX[lane], meshletBoxes32[blk].minY[lane], meshletBoxes32[blk].minZ[lane]);
                half3 bHi = half3(meshletBoxes32[blk].maxX[lane], meshletBoxes32[blk].maxY[lane], meshletBoxes32[blk].maxZ[lane]);
                mHit = all(aHiH >= bLo) && all(bHi >= aLoH);
            }
            uint mMask = uint(simd_vote::vote_t(simd_ballot(mHit)));
            while (mMask != 0u) {
                uint sub = ctz(mMask);
                mMask &= (mMask - 1u);
                uint candB = (blk << 5u) + sub;

                bool isAdj = ccdIsAdjMeshlet(mA, candB, adjOffsets, adjIds);

                // Load candB's <=32 vertices cooperatively across the 32 lanes
                uint vCntB = meshletVertCount[candB];
                bool actB = (lane < vCntB);
                uint ovB = meshletVerts[candB * 32u + (actB ? lane : 0u)];
                float3 b0 = (ovB < u.vertexCount) ? ccdReadV3(pos0, ovB) : float3(0.0f);
                float3 b1 = (ovB < u.vertexCount) ? ccdReadV3(pos1, ovB) : float3(0.0f);

                if (isAdj) {
                    // Step 1: Co-Moving Pair AABB Culling for adjacent seam meshlets
                    float3 dMean = 0.5f * (meanA4.xyz + meshletMeanDisp[candB].xyz);
                    float3 a1Rel = a1 - dMean, b1Rel = b1 - dMean;
                    float3 loARaw = simd_min(min(a0, a1Rel));
                    float3 hiARaw = simd_max(max(a0, a1Rel));
                    float3 loB = simd_min(min(b0, b1Rel));
                    float3 hiB = simd_max(max(b0, b1Rel));
                    float pScale = max(max(ccdMaxAbs3(loARaw), ccdMaxAbs3(hiARaw)), max(max(ccdMaxAbs3(loB), ccdMaxAbs3(hiB)), u.queryRadius));
                    float rPadAdj = u.queryRadius + 2.0e-6f * pScale + 1.0e-12f;
                    float3 loA = loARaw - float3(rPadAdj);
                    float3 hiA = hiARaw + float3(rPadAdj);
                    if (all(hiA >= loB) && all(hiB >= loA) && lane == 0u) {
                        uint slot = atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
                        if (slot < u.maxActivePairs) {
                            activePairs[slot] = { mA, candB | FCD_CCD_ADJ_PAIR_BIT, 0.0f, 1.0f, 0.0f, 0.0f };
                        }
                    }
                    continue;
                }

                // Step 2: Non-adjacent Meshlet Pair — Pair-Local Frame + Persistent Witness Cache + ST-Hull Culling
                uint wSlot = mA * FCD_CCD_WITNESS_WAYS + ((candB * 2654435761u) >> 29u);
                float4 wEntry = witnessCache[wSlot];
                bool hasW = (as_type<uint>(wEntry.w) == candB);
                float3 cenA = simd_sum(actA ? a0 : float3(0.0f)) / float(max(vCntA, 1u));
                float3 cenB = simd_sum(actB ? b0 : float3(0.0f)) / float(max(vCntB, 1u));
                float3 cenDiff = cenA - cenB;
                float cenL2 = dot(cenDiff, cenDiff);
                float3 w = hasW ? wEntry.xyz : ((cenL2 > 0.0f) ? (cenDiff * (1.0f / sqrt(cenL2))) : float3(0.0f, 1.0f, 0.0f));

                // Shift into cenA-centered coordinates to prevent large-world-offset dot-product cancellation
                float3 a0L = a0 - cenA, a1L = a1 - cenA;
                float3 b0L = b0 - cenA, b1L = b1 - cenA;
                float localMax = max(
                    max(actA ? ccdMaxAbs3(a0L) : 0.0f, actA ? ccdMaxAbs3(a1L) : 0.0f),
                    max(actB ? ccdMaxAbs3(b0L) : 0.0f, actB ? ccdMaxAbs3(b1L) : 0.0f)
                );
                float pairSpan = simd_max(localMax);
                float fpSep = 6.0e-7f * max(pairSpan, u.queryRadius);
                float rSafe = u.queryRadius + fpSep;

                // Root [0, 1] check
                bool culled = false;
                if (ccdSimdStHullSeparatedIv(actA, a0L, a1L, actB, b0L, b1L, 0.0f, 1.0f, rSafe, fpSep, pairSpan, true, false, w)) {
                    culled = true;
                } else {
                    uint maxDepth = (u.mode == FCD_CCD_KERNEL_MODE_ST_HULL) ? 2u : 0u;

                    if (maxDepth > 0u) {
                        float2 ivStack[6];
                        float3 wStack[6];
                        uint dStack[6];
                        uint sp = 0u;
                        ivStack[sp] = float2(0.5f, 1.0f); wStack[sp] = w; dStack[sp++] = 1u;
                        ivStack[sp] = float2(0.0f, 0.5f); wStack[sp] = w; dStack[sp++] = 1u;
                        culled = true;
                        bool savedW = false;
                        while (sp > 0u) {
                            --sp;
                            float2 iv = ivStack[sp];
                            float3 cw = wStack[sp];
                            uint dep = dStack[sp];
                            if (ccdSimdStHullSeparatedIv(actA, a0L, a1L, actB, b0L, b1L, iv.x, iv.y, rSafe, fpSep, pairSpan, true, false, cw)) {
                                if (!savedW) { w = cw; savedW = true; }
                                continue;
                            }
                            if (dep >= maxDepth) { culled = false; break; }
                            float tm = 0.5f * (iv.x + iv.y);
                            ivStack[sp] = float2(tm, iv.y); wStack[sp] = cw; dStack[sp++] = dep + 1u;
                            ivStack[sp] = float2(iv.x, tm); wStack[sp] = cw; dStack[sp++] = dep + 1u;
                        }
                    }
                }

                if (culled) {
                    if (lane == 0u) witnessCache[wSlot] = float4(w, as_type<float>(candB));
                } else if (lane == 0u) {
                    uint slot = atomic_fetch_add_explicit(&counters[2], 1u, memory_order_relaxed);
                    if (slot < u.maxActivePairs) {
                        activePairs[slot] = { mA, candB, w.x, w.y, w.z, 0.0f };
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2.5: Zero-Sync Indirect Dispatch Argument Builder for Narrow-Phase
// ============================================================================

kernel void ccd_prepare_indirect(
    constant MeshletCcdParams& u   [[buffer(0)]],
    device atomic_uint* counters   [[buffer(1)]],
    device uint* indirectArgs      [[buffer(2)]], // [0]=tgX, [1]=1, [2]=1
    uint tid [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        uint active = min(atomic_load_explicit(&counters[2], memory_order_relaxed), u.maxActivePairs);
        indirectArgs[0] = max(1u, (active + 3u) >> 2u);
        indirectArgs[1] = 1u;
        indirectArgs[2] = 1u;
    }
}

// ============================================================================
// Kernel 3: Narrow-Phase VT & EE CCD on Surviving Meshlet Pairs

kernel void ccd_narrowphase(
    constant MeshletCcdParams& u           [[buffer(0)]],
    device const CcdActivePair* activePairs[[buffer(1)]],
    device atomic_uint* counters           [[buffer(2)]],
    device const uint* meshletVerts        [[buffer(3)]],
    device const uint* meshletVertCount    [[buffer(4)]],
    device const uint* meshletOwnedVMask   [[buffer(5)]],
    device const uint* meshletFaceCount    [[buffer(6)]],
    device const uint* meshletFacesLocal   [[buffer(7)]],
    device const uint* meshletFacesOrig    [[buffer(8)]],
    device const uint* meshletEdgeCount    [[buffer(9)]],
    device const ushort* meshletEdgesLocal [[buffer(10)]], // [M * 64]
    device const uint* meshletEdgesOrig    [[buffer(11)]], // [M * 64]
    device const float* pos0               [[buffer(12)]],
    device const float* pos1               [[buffer(13)]],
    device const float4* meshletMeanDisp   [[buffer(14)]],
    device const uint* ringOffsets         [[buffer(15)]],
    device const uint* ringNeighbors       [[buffer(16)]],
    device uint* vtPairV                   [[buffer(17)]],
    device uint* vtPairF                   [[buffer(18)]],
    device uint* eePair0                   [[buffer(19)]],
    device uint* eePair1                   [[buffer(20)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint sgId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint pairIdx = tgId * 4u + sgId;
    uint totalPairs = min(atomic_load_explicit(&counters[2], memory_order_relaxed), u.maxActivePairs);
    if (pairIdx >= totalPairs) return;

    CcdActivePair ap = activePairs[pairIdx];
    uint mA = ap.mA;
    uint mB = ap.mB_flags & FCD_CCD_PAIR_ID_MASK;
    bool sameM = (mA == mB);
    float3 hintW = float3(ap.wx, ap.wy, ap.wz);

    threadgroup uint   sOrigVA[4][32], sOrigVB[4][32];
    threadgroup float3 sA0[4][32], sA1[4][32], sB0[4][32], sB1[4][32];
    threadgroup float3 sBoxLo[4][64], sBoxHi[4][64];
    threadgroup uint   sTargetOrig[4][64];
    threadgroup uint3  sTargetVerts[4][64];

    uint vCntA = meshletVertCount[mA], vCntB = meshletVertCount[mB];
    uint ovA = (lane < vCntA) ? meshletVerts[mA * 32u + lane] : 0u;
    uint ovB = (lane < vCntB) ? meshletVerts[mB * 32u + lane] : 0u;
    sOrigVA[sgId][lane] = ovA;
    sOrigVB[sgId][lane] = ovB;
    sA0[sgId][lane] = (lane < vCntA && ovA < u.vertexCount) ? ccdReadV3(pos0, ovA) : float3(0.0f);
    sA1[sgId][lane] = (lane < vCntA && ovA < u.vertexCount) ? ccdReadV3(pos1, ovA) : float3(0.0f);
    sB0[sgId][lane] = (lane < vCntB && ovB < u.vertexCount) ? ccdReadV3(pos0, ovB) : float3(0.0f);
    sB1[sgId][lane] = (lane < vCntB && ovB < u.vertexCount) ? ccdReadV3(pos1, ovB) : float3(0.0f);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float3 dMean = sameM ? meshletMeanDisp[mA].xyz : (0.5f * (meshletMeanDisp[mA].xyz + meshletMeanDisp[mB].xyz));
    float locMax = max(
        max((lane < vCntA) ? ccdMaxAbs3(sA0[sgId][lane]) : 0.0f, (lane < vCntA) ? ccdMaxAbs3(sA1[sgId][lane] - dMean) : 0.0f),
        max((lane < vCntB) ? ccdMaxAbs3(sB0[sgId][lane]) : 0.0f, (lane < vCntB) ? ccdMaxAbs3(sB1[sgId][lane] - dMean) : 0.0f)
    );
    float pairBoxScale = max(simd_max(locMax), u.queryRadius);
    float rPad = u.queryRadius + 2.0e-6f * pairBoxScale + 1.0e-12f;

    // ------------------------------------------------------------------------
    // 1. VT Narrow-Phase: Pass 0 (mA.ownedVerts -> mB.faces), Pass 1 (mB.ownedVerts -> mA.faces)
    // ------------------------------------------------------------------------
    uint numVtPasses = sameM ? 1u : 2u;
    for (uint pass = 0u; pass < numVtPasses; pass++) {
        uint srcM = (pass == 0u) ? mA : mB;
        uint dstM = (pass == 0u) ? mB : mA;
        uint srcVCnt = (pass == 0u) ? vCntA : vCntB;
        uint dstFCnt = meshletFaceCount[dstM];
        uint ownedMask = meshletOwnedVMask[srcM];
        float3 dirHint = (pass == 0u) ? hintW : -hintW;

        // Build target face boxes in SRAM cooperatively
        float3 fLo(1.0e30f), fHi(-1.0e30f);
        if (lane < dstFCnt) {
            uint fp = meshletFacesLocal[dstM * 32u + lane];
            uint ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
            float3 fa0 = (pass == 0u) ? sB0[sgId][ia] : sA0[sgId][ia];
            float3 fb0 = (pass == 0u) ? sB0[sgId][ib] : sA0[sgId][ib];
            float3 fc0 = (pass == 0u) ? sB0[sgId][ic] : sA0[sgId][ic];
            float3 fa1 = ((pass == 0u) ? sB1[sgId][ia] : sA1[sgId][ia]) - dMean;
            float3 fb1 = ((pass == 0u) ? sB1[sgId][ib] : sA1[sgId][ib]) - dMean;
            float3 fc1 = ((pass == 0u) ? sB1[sgId][ic] : sA1[sgId][ic]) - dMean;
            fLo = min(min(fa0, min(fb0, fc0)), min(fa1, min(fb1, fc1)));
            fHi = max(max(fa0, max(fb0, fc0)), max(fa1, max(fb1, fc1)));
            sBoxLo[sgId][lane] = fLo;
            sBoxHi[sgId][lane] = fHi;
            sTargetOrig[sgId][lane] = meshletFacesOrig[dstM * 32u + lane];
            uint oa = (pass == 0u) ? sOrigVB[sgId][ia] : sOrigVA[sgId][ia];
            uint ob = (pass == 0u) ? sOrigVB[sgId][ib] : sOrigVA[sgId][ib];
            uint oc = (pass == 0u) ? sOrigVB[sgId][ic] : sOrigVA[sgId][ic];
            sTargetVerts[sgId][lane] = uint3(oa, ob, oc);
        }
        float3 dstTotalLo = simd_min(fLo), dstTotalHi = simd_max(fHi);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        bool actV = (lane < srcVCnt) && (((ownedMask >> lane) & 1u) != 0u);
        uint origV = actV ? ((pass == 0u) ? sOrigVA[sgId][lane] : sOrigVB[sgId][lane]) : 0u;
        float3 v0 = (pass == 0u) ? sA0[sgId][lane] : sB0[sgId][lane];
        float3 v1 = (pass == 0u) ? sA1[sgId][lane] : sB1[sgId][lane];
        float3 vLo = min(v0, v1 - dMean) - float3(rPad);
        float3 vHi = max(v0, v1 - dMean) + float3(rPad);

        bool inTotal = actV && all(vHi >= dstTotalLo) && all(dstTotalHi >= vLo);
        if (simd_any(inTotal)) {
            for (uint fi = 0u; fi < dstFCnt; fi++) {
                bool hit = false;
                uint origF = sTargetOrig[sgId][fi];
                if (inTotal && all(vHi >= sBoxLo[sgId][fi]) && all(sBoxHi[sgId][fi] >= vLo)) {
                    uint3 fv = sTargetVerts[sgId][fi];
                    if (origV != fv.x && origV != fv.y && origV != fv.z) {
                        bool isAdjV = ccdIs1RingCSR(origV, fv.x, ringOffsets, ringNeighbors) ||
                                      ccdIs1RingCSR(origV, fv.y, ringOffsets, ringNeighbors) ||
                                      ccdIs1RingCSR(origV, fv.z, ringOffsets, ringNeighbors);
                        float effR = isAdjV ? min(u.queryRadius, FCD_CCD_CREASE_R) : u.queryRadius;
                        uint fp = meshletFacesLocal[dstM * 32u + fi];
                        uint ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                        float3 fa0 = (pass == 0u) ? sB0[sgId][ia] : sA0[sgId][ia];
                        float3 fb0 = (pass == 0u) ? sB0[sgId][ib] : sA0[sgId][ib];
                        float3 fc0 = (pass == 0u) ? sB0[sgId][ic] : sA0[sgId][ic];
                        float3 fa1 = (pass == 0u) ? sB1[sgId][ia] : sA1[sgId][ia];
                        float3 fb1 = (pass == 0u) ? sB1[sgId][ib] : sA1[sgId][ib];
                        float3 fc1 = (pass == 0u) ? sB1[sgId][ic] : sA1[sgId][ic];
                        hit = ccdPrimVtHit(v0, v1, fa0, fb0, fc0, fa1, fb1, fc1, effR, u.dtTol, dirHint);
                    }
                }
                uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
                if (mask != 0u) {
                    uint cnt = popcount(mask);
                    uint base = 0u;
                    if (lane == 0u) base = atomic_fetch_add_explicit(&counters[0], cnt, memory_order_relaxed);
                    base = simd_broadcast_first(base);
                    uint dst = base + simd_prefix_exclusive_sum(uint(hit));
                    if (hit && dst < u.maxVtPairs) {
                        vtPairV[dst] = origV;
                        vtPairF[dst] = origF;
                    }
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ------------------------------------------------------------------------
    // 2. EE Narrow-Phase: mA.ownedEdges vs mB.ownedEdges (canonical min/max)
    // ------------------------------------------------------------------------
    uint eCntA = meshletEdgeCount[mA], eCntB = meshletEdgeCount[mB];
    if (eCntA == 0u || eCntB == 0u) return;

    float3 eTotalLo(1.0e30f), eTotalHi(-1.0e30f);
    for (uint blkE = 0u; blkE < 64u; blkE += 32u) {
        uint idxB = blkE + lane;
        float3 elo(1.0e30f), ehi(-1.0e30f);
        if (idxB < eCntB) {
            ushort el = meshletEdgesLocal[mB * 64u + idxB];
            uint ia = uint(el & 31u), ib = uint((el >> 8u) & 31u);
            float3 p0 = sB0[sgId][ia], q0 = sB0[sgId][ib];
            float3 p1 = sB1[sgId][ia] - dMean, q1 = sB1[sgId][ib] - dMean;
            elo = min(min(p0, q0), min(p1, q1));
            ehi = max(max(p0, q0), max(p1, q1));
            sBoxLo[sgId][idxB] = elo;
            sBoxHi[sgId][idxB] = ehi;
            sTargetOrig[sgId][idxB] = meshletEdgesOrig[mB * 64u + idxB];
            sTargetVerts[sgId][idxB] = uint3(sOrigVB[sgId][ia], sOrigVB[sgId][ib], (ia | (ib << 8u)));
        }
        eTotalLo = min(eTotalLo, simd_min(elo));
        eTotalHi = max(eTotalHi, simd_max(ehi));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint blkA = 0u; blkA < eCntA; blkA += 32u) {
        uint idxA = blkA + lane;
        bool actE = (idxA < eCntA);
        uint origEA = 0u, u0 = 0u, u1 = 0u;
        float3 a0_0(0.0f), a1_0(0.0f), a0_1(0.0f), a1_1(0.0f);
        float3 aLo(1.0e30f), aHi(-1.0e30f);
        if (actE) {
            ushort el = meshletEdgesLocal[mA * 64u + idxA];
            uint ia = uint(el & 31u), ib = uint((el >> 8u) & 31u);
            origEA = meshletEdgesOrig[mA * 64u + idxA];
            u0 = sOrigVA[sgId][ia]; u1 = sOrigVA[sgId][ib];
            a0_0 = sA0[sgId][ia]; a1_0 = sA0[sgId][ib];
            a0_1 = sA1[sgId][ia]; a1_1 = sA1[sgId][ib];
            aLo = min(min(a0_0, a1_0), min(a0_1 - dMean, a1_1 - dMean)) - float3(rPad);
            aHi = max(max(a0_0, a1_0), max(a0_1 - dMean, a1_1 - dMean)) + float3(rPad);
        }
        bool inETotal = actE && all(aHi >= eTotalLo) && all(eTotalHi >= aLo);
        if (simd_any(inETotal)) {
            uint startB = sameM ? (blkA + 1u) : 0u;
            for (uint idxB = startB; idxB < eCntB; idxB++) {
                bool hit = false;
                uint origEB = sTargetOrig[sgId][idxB];
                if (inETotal && (!sameM || idxB > idxA) &&
                    all(aHi >= sBoxLo[sgId][idxB]) && all(sBoxHi[sgId][idxB] >= aLo)) {
                    uint3 tv = sTargetVerts[sgId][idxB];
                    uint v0 = tv.x, v1 = tv.y;
                    if (u0 != v0 && u0 != v1 && u1 != v0 && u1 != v1) {
                        bool isAdjE = ccdIs1RingCSR(u0, v0, ringOffsets, ringNeighbors) ||
                                      ccdIs1RingCSR(u0, v1, ringOffsets, ringNeighbors) ||
                                      ccdIs1RingCSR(u1, v0, ringOffsets, ringNeighbors) ||
                                      ccdIs1RingCSR(u1, v1, ringOffsets, ringNeighbors);
                        float effR = isAdjE ? min(u.queryRadius, FCD_CCD_CREASE_R) : u.queryRadius;
                        uint jb0 = tv.z & 31u, jb1 = (tv.z >> 8u) & 31u;
                        hit = ccdPrimEeHit(
                            a0_0, a1_0, a0_1, a1_1,
                            sB0[sgId][jb0], sB0[sgId][jb1], sB1[sgId][jb0], sB1[sgId][jb1],
                            effR, u.dtTol, hintW);
                    }
                }
                uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
                if (mask != 0u) {
                    uint cnt = popcount(mask);
                    uint base = 0u;
                    if (lane == 0u) base = atomic_fetch_add_explicit(&counters[1], cnt, memory_order_relaxed);
                    base = simd_broadcast_first(base);
                    uint dst = base + simd_prefix_exclusive_sum(uint(hit));
                    if (hit && dst < u.maxEePairs) {
                        eePair0[dst] = min(origEA, origEB);
                        eePair1[dst] = max(origEA, origEB);
                    }
                }
            }
        }
    }
}
