#include <metal_stdlib>
using namespace metal;

#include "fcd_gpu_common.h"

struct GridHashParams {
    uint  vertexCount;
    uint  faceCount;
    uint  edgeCount;
    uint  maxVtPairs;
    uint  maxEePairs;
    uint  hashBuckets;
    uint  hashMask;
    uint  numBlocks;
    float invCellF;
    float invCellE;
    float queryRadiusSq;
    uint  pad0;
};

constant uint  GRID_INVALID_ID = 0xffffffffu;
constant uint  GRID_CAND_K     = 4u;
constant float GRID_CREASE_R2  = 0.0024f * 0.0024f;

inline float3 gridReadV3(const device float* pos, uint vid) {
    uint o = vid * 3u;
    return float3(pos[o], pos[o + 1u], pos[o + 2u]);
}

inline uint gridHash3(int3 c) {
    return (as_type<uint>(c.x) * 73856093u) ^
           (as_type<uint>(c.y) * 19349663u) ^
           (as_type<uint>(c.z) * 83492791u);
}

inline float gridTriangleDistSq(float3 p, float3 a, float3 b, float3 c) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);

    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        float3 d = ap - v * ab;
        return dot(d, d);
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        float3 d = ap - w * ac;
        return dot(d, d);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 d = bp - w * (c - b);
        return dot(d, d);
    }

    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    float3 d = ap - ab * v - ac * w;
    return dot(d, d);
}

inline float gridSegmentDistSq(float3 p1, float3 q1, float3 p2, float3 q2) {
    // Shared scale-relative form: an absolute parallel threshold on `a*e - b*b` treats every
    // pair of sub-centimetre edges as parallel and returns the wrong closest points.
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    return fcd_edge_dist_sq_st(p1, d1, a, (a > 1e-12f) ? 1.0f / a : 0.0f,
                               p2, d2, e, (e > 1e-12f) ? 1.0f / e : 0.0f);
}

inline bool gridIsInAdj8(uint vid, uint4 adj0, uint4 adj1) {
    return any(adj0 == vid) || any(adj1 == vid);
}

inline void gridTryInsertTopK(uint candId, float d2, thread uint bestId[4], thread float bestD2[4]) {
    for (uint i = 0u; i < GRID_CAND_K; ++i) {
        if (bestId[i] == candId) {
            if (d2 < bestD2[i]) bestD2[i] = d2;
            return;
        }
    }
    uint worstIdx = 0u;
    float worstD2 = bestD2[0];
    for (uint i = 1u; i < GRID_CAND_K; ++i) {
        if (bestD2[i] > worstD2) {
            worstD2 = bestD2[i];
            worstIdx = i;
        }
    }
    if (d2 < worstD2) {
        bestD2[worstIdx] = d2;
        bestId[worstIdx] = candId;
    }
}

kernel void grid_clear(
    constant GridHashParams& u         [[buffer(0)]],
    device uint*             faceCounts [[buffer(1)]],
    device uint*             edgeCounts [[buffer(2)]],
    device atomic_uint*      counters   [[buffer(3)]],
    uint tid                            [[thread_position_in_grid]])
{
    if (tid < u.hashBuckets) {
        faceCounts[tid] = 0u;
        edgeCounts[tid] = 0u;
    }
    if (tid == 0u) {
        atomic_store_explicit(&counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&counters[1], 0u, memory_order_relaxed);
    }
}

kernel void grid_count_prims(
    constant GridHashParams& u         [[buffer(0)]],
    const device float*      pos       [[buffer(1)]],
    const device uint*       faces     [[buffer(2)]],
    const device uint*       edges     [[buffer(3)]],
    device uint*             faceHash  [[buffer(4)]],
    device uint*             edgeHash  [[buffer(5)]],
    device atomic_uint*      faceCounts [[buffer(6)]],
    device atomic_uint*      edgeCounts [[buffer(7)]],
    uint tid                            [[thread_position_in_grid]])
{
    if (tid < u.faceCount) {
        uint o = tid * 3u;
        float3 p0 = gridReadV3(pos, faces[o + 0u]);
        float3 p1 = gridReadV3(pos, faces[o + 1u]);
        float3 p2 = gridReadV3(pos, faces[o + 2u]);
        float3 c = (p0 + p1 + p2) * (1.0f / 3.0f);
        uint h = gridHash3(int3(floor(c * u.invCellF))) & u.hashMask;
        faceHash[tid] = h;
        atomic_fetch_add_explicit(&faceCounts[h], 1u, memory_order_relaxed);
    } else if (tid < u.faceCount + u.edgeCount) {
        uint eid = tid - u.faceCount;
        uint o = eid * 2u;
        float3 p0 = gridReadV3(pos, edges[o + 0u]);
        float3 p1 = gridReadV3(pos, edges[o + 1u]);
        float3 mid = (p0 + p1) * 0.5f;
        uint h = gridHash3(int3(floor(mid * u.invCellE))) & u.hashMask;
        edgeHash[eid] = h;
        atomic_fetch_add_explicit(&edgeCounts[h], 1u, memory_order_relaxed);
    }
}

kernel void grid_scan_blocks(
    constant GridHashParams& u             [[buffer(0)]],
    const device uint*       faceCounts    [[buffer(1)]],
    const device uint*       edgeCounts    [[buffer(2)]],
    device uint*             faceOffsets   [[buffer(3)]],
    device uint*             edgeOffsets   [[buffer(4)]],
    device uint*             faceBlockSums [[buffer(5)]],
    device uint*             edgeBlockSums [[buffer(6)]],
    uint tgId                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_position_in_threadgroup]])
{
    threadgroup uint sData[256];
    const bool isEdge = (tgId >= u.numBlocks);
    const uint b = isEdge ? (tgId - u.numBlocks) : tgId;
    const uint idx = b * 256u + lid;
    const uint val = isEdge ? edgeCounts[idx] : faceCounts[idx];

    sData[lid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1u; offset < 256u; offset <<= 1u) {
        uint addVal = (lid >= offset) ? sData[lid - offset] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sData[lid] += addVal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (isEdge) {
        edgeOffsets[idx] = sData[lid] - val;
        if (lid == 255u) edgeBlockSums[b] = sData[255u];
    } else {
        faceOffsets[idx] = sData[lid] - val;
        if (lid == 255u) faceBlockSums[b] = sData[255u];
    }
}

kernel void grid_scan_block_sums(
    constant GridHashParams& u             [[buffer(0)]],
    device uint*             faceBlockSums [[buffer(1)]],
    device uint*             edgeBlockSums [[buffer(2)]],
    uint tgId                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_position_in_threadgroup]])
{
    threadgroup uint sData[256];
    const bool isEdge = (tgId == 1u);
    const bool active = (lid < u.numBlocks);
    const uint val = active ? (isEdge ? edgeBlockSums[lid] : faceBlockSums[lid]) : 0u;

    sData[lid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1u; offset < 256u; offset <<= 1u) {
        uint addVal = (lid >= offset) ? sData[lid - offset] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sData[lid] += addVal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        if (isEdge) {
            edgeBlockSums[lid] = sData[lid] - val;
        } else {
            faceBlockSums[lid] = sData[lid] - val;
        }
    }
}

kernel void grid_add_and_init_cursor(
    constant GridHashParams& u             [[buffer(0)]],
    device uint*             faceOffsets   [[buffer(1)]],
    device uint*             edgeOffsets   [[buffer(2)]],
    const device uint*       faceBlockSums [[buffer(3)]],
    const device uint*       edgeBlockSums [[buffer(4)]],
    device uint*             faceCursor    [[buffer(5)]],
    device uint*             edgeCursor    [[buffer(6)]],
    uint tid                               [[thread_position_in_grid]])
{
    if (tid >= u.hashBuckets) return;
    uint b = tid >> 8u;
    uint fOff = faceOffsets[tid] + faceBlockSums[b];
    uint eOff = edgeOffsets[tid] + edgeBlockSums[b];
    faceOffsets[tid] = fOff;
    faceCursor[tid]  = fOff;
    edgeOffsets[tid] = eOff;
    edgeCursor[tid]  = eOff;
}

kernel void grid_scatter_prims(
    constant GridHashParams& u          [[buffer(0)]],
    const device uint*       faceHash   [[buffer(1)]],
    const device uint*       edgeHash   [[buffer(2)]],
    device atomic_uint*      faceCursor [[buffer(3)]],
    device atomic_uint*      edgeCursor [[buffer(4)]],
    device uint*             faceSorted [[buffer(5)]],
    device uint*             edgeSorted [[buffer(6)]],
    uint tid                            [[thread_position_in_grid]])
{
    if (tid < u.faceCount) {
        uint h = faceHash[tid];
        uint pos = atomic_fetch_add_explicit(&faceCursor[h], 1u, memory_order_relaxed);
        faceSorted[pos] = tid;
    } else if (tid < u.faceCount + u.edgeCount) {
        uint eid = tid - u.faceCount;
        uint h = edgeHash[eid];
        uint pos = atomic_fetch_add_explicit(&edgeCursor[h], 1u, memory_order_relaxed);
        edgeSorted[pos] = eid;
    }
}

kernel void grid_query_both(
    constant GridHashParams& u           [[buffer(0)]],
    const device float*      pos         [[buffer(1)]],
    const device uint*       faces       [[buffer(2)]],
    const device uint*       edges       [[buffer(3)]],
    const device uint4*      vertAdj8    [[buffer(4)]],
    const device uint*       faceCounts  [[buffer(5)]],
    const device uint*       faceOffsets [[buffer(6)]],
    const device uint*       faceSorted  [[buffer(7)]],
    const device uint*       edgeCounts  [[buffer(8)]],
    const device uint*       edgeOffsets [[buffer(9)]],
    const device uint*       edgeSorted  [[buffer(10)]],
    device atomic_uint*      counters    [[buffer(11)]],
    device uint*             vtPairV     [[buffer(12)]],
    device uint*             vtPairF     [[buffer(13)]],
    device uint*             eePair0     [[buffer(14)]],
    device uint*             eePair1     [[buffer(15)]],
    uint tgId                            [[threadgroup_position_in_grid]],
    uint lid                             [[thread_position_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    const uint vtTgCount = (u.vertexCount + 127u) / 128u;
    uint emitCount = 0u;
    uint bestId[4] = { GRID_INVALID_ID, GRID_INVALID_ID, GRID_INVALID_ID, GRID_INVALID_ID };

    if (tgId < vtTgCount) {
        uint vid = tgId * 128u + lid;
        if (vid < u.vertexCount) {
            float3 pv = gridReadV3(pos, vid);
            uint4 adj0 = vertAdj8[vid * 2u + 0u];
            uint4 adj1 = vertAdj8[vid * 2u + 1u];

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            int3 c0 = int3(floor(pv * u.invCellF - 0.5f));

            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        uint h = gridHash3(c0 + int3(dx, dy, dz)) & u.hashMask;
                        uint start = faceOffsets[h];
                        uint count = faceCounts[h];
                        for (uint i = 0u; i < count; ++i) {
                            uint fid = faceSorted[start + i];
                            uint fBase = fid * 3u;
                            uint fa = faces[fBase + 0u];
                            uint fb = faces[fBase + 1u];
                            uint fc = faces[fBase + 2u];
                            if (fa == vid || fb == vid || fc == vid) continue;

                            float3 p0 = gridReadV3(pos, fa);
                            float3 p1 = gridReadV3(pos, fb);
                            float3 p2 = gridReadV3(pos, fc);
                            float d2 = gridTriangleDistSq(pv, p0, p1, p2);
                            if (d2 >= u.queryRadiusSq) continue;

                            bool isAdj = gridIsInAdj8(fa, adj0, adj1) ||
                                         gridIsInAdj8(fb, adj0, adj1) ||
                                         gridIsInAdj8(fc, adj0, adj1);
                            if (isAdj && d2 >= GRID_CREASE_R2) continue;

                            gridTryInsertTopK(fid, d2, bestId, bestD2);
                        }
                    }
                }
            }
            for (uint i = 0u; i < GRID_CAND_K; ++i) {
                if (bestId[i] != GRID_INVALID_ID) emitCount++;
            }
        }

        uint totalEmit = simd_sum(emitCount);
        uint groupBase = 0u;
        if (lane == 0u && totalEmit > 0u) {
            groupBase = atomic_fetch_add_explicit(&counters[0], totalEmit, memory_order_relaxed);
        }
        groupBase = simd_broadcast_first(groupBase);
        uint prefix = simd_prefix_exclusive_sum(emitCount);
        if (emitCount > 0u) {
            uint slot = groupBase + prefix;
            uint written = 0u;
            for (uint i = 0u; i < GRID_CAND_K; ++i) {
                uint fid = bestId[i];
                if (fid != GRID_INVALID_ID && slot + written < u.maxVtPairs) {
                    vtPairV[slot + written] = vid;
                    vtPairF[slot + written] = fid;
                    written++;
                }
            }
        }
    } else {
        uint eid = (tgId - vtTgCount) * 128u + lid;
        if (eid < u.edgeCount) {
            uint eBase = eid * 2u;
            uint ea = edges[eBase + 0u];
            uint eb = edges[eBase + 1u];
            float3 ea0 = gridReadV3(pos, ea);
            float3 ea1 = gridReadV3(pos, eb);
            float3 mid = (ea0 + ea1) * 0.5f;

            uint4 adjA0 = vertAdj8[ea * 2u + 0u];
            uint4 adjA1 = vertAdj8[ea * 2u + 1u];
            uint4 adjB0 = vertAdj8[eb * 2u + 0u];
            uint4 adjB1 = vertAdj8[eb * 2u + 1u];

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            int3 c0 = int3(floor(mid * u.invCellE - 0.5f));

            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        uint h = gridHash3(c0 + int3(dx, dy, dz)) & u.hashMask;
                        uint start = edgeOffsets[h];
                        uint count = edgeCounts[h];
                        for (uint i = 0u; i < count; ++i) {
                            uint oe = edgeSorted[start + i];
                            if (oe <= eid) continue;
                            uint oBase = oe * 2u;
                            uint oa = edges[oBase + 0u];
                            uint ob = edges[oBase + 1u];
                            if (oa == ea || oa == eb || ob == ea || ob == eb) continue;

                            float3 eb0 = gridReadV3(pos, oa);
                            float3 eb1 = gridReadV3(pos, ob);
                            float d2 = gridSegmentDistSq(ea0, ea1, eb0, eb1);
                            if (d2 >= u.queryRadiusSq) continue;

                            bool isAdj = gridIsInAdj8(oa, adjA0, adjA1) || gridIsInAdj8(ob, adjA0, adjA1) ||
                                         gridIsInAdj8(oa, adjB0, adjB1) || gridIsInAdj8(ob, adjB0, adjB1);
                            if (isAdj && d2 >= GRID_CREASE_R2) continue;

                            gridTryInsertTopK(oe, d2, bestId, bestD2);
                        }
                    }
                }
            }
            for (uint i = 0u; i < GRID_CAND_K; ++i) {
                if (bestId[i] != GRID_INVALID_ID) emitCount++;
            }
        }

        uint totalEmit = simd_sum(emitCount);
        uint groupBase = 0u;
        if (lane == 0u && totalEmit > 0u) {
            groupBase = atomic_fetch_add_explicit(&counters[1], totalEmit, memory_order_relaxed);
        }
        groupBase = simd_broadcast_first(groupBase);
        uint prefix = simd_prefix_exclusive_sum(emitCount);
        if (emitCount > 0u) {
            uint slot = groupBase + prefix;
            uint written = 0u;
            for (uint i = 0u; i < GRID_CAND_K; ++i) {
                uint oe = bestId[i];
                if (oe != GRID_INVALID_ID && slot + written < u.maxEePairs) {
                    eePair0[slot + written] = eid;
                    eePair1[slot + written] = oe;
                    written++;
                }
            }
        }
    }
}
