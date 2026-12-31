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
    float queryRadius;
    uint  faceEntryCap;
    uint  edgeEntryCap;
    float maxHalfExtentF;
    float maxHalfExtentE;
    float cellSizeF;
    float cellSizeE;
    uint  pad0;
    uint  pad1;
};

// 48-byte embedded face record: exact triangle vertices in bucket order (zero random pos[] gathers!)
struct GridFaceRec {
    float4 p0Id;  // xyz = p0, w = as_type<float>(fid)
    float4 p1Tag; // xyz = p1, w = as_type<float>(cellTag / mode)
    float4 p2Pad; // xyz = p2, w = unused
};

// 32-byte embedded edge record: exact endpoints in bucket order (also gives AABB in 2 register ops!)
struct GridEdgeRec {
    float4 p0Id;  // xyz = p0, w = as_type<float>(eid)
    float4 p1Tag; // xyz = p1, w = as_type<float>(cellTag / mode)
};

constant uint  GRID_INVALID_ID   = 0xffffffffu;
constant uint  GRID_CAND_K       = 4u;
constant float GRID_CREASE_R2    = 0.0024f * 0.0024f;
constant int   GRID_MAX_CELLS_3D = 27;

// Center-first 3x3x3 offset table (bit 0 = center -> shrinks worstD2 immediately!)
constant int3 GRID_OFF27[27] = {
    int3( 0, 0, 0),
    int3(-1, 0, 0), int3( 1, 0, 0), int3( 0,-1, 0), int3( 0, 1, 0), int3( 0, 0,-1), int3( 0, 0, 1),
    int3(-1,-1, 0), int3( 1,-1, 0), int3(-1, 1, 0), int3( 1, 1, 0),
    int3(-1, 0,-1), int3( 1, 0,-1), int3(-1, 0, 1), int3( 1, 0, 1),
    int3( 0,-1,-1), int3( 0, 1,-1), int3( 0,-1, 1), int3( 0, 1, 1),
    int3(-1,-1,-1), int3( 1,-1,-1), int3(-1, 1,-1), int3( 1, 1,-1),
    int3(-1,-1, 1), int3( 1,-1, 1), int3(-1, 1, 1), int3( 1, 1, 1)
};

inline float3 gridReadV3(const device float* pos, uint vid) {
    uint o = vid * 3u;
    return float3(pos[o], pos[o + 1u], pos[o + 2u]);
}

inline uint gridHash3(int3 c) {
    return (as_type<uint>(c.x) * 73856093u) ^
           (as_type<uint>(c.y) * 19349663u) ^
           (as_type<uint>(c.z) * 83492791u);
}

inline uint gridCellTag(int3 c) {
    return (as_type<uint>(c.x) * 2654435761u) ^
           (as_type<uint>(c.y) * 2246822519u) ^
           (as_type<uint>(c.z) * 3266489917u);
}

// Cell of a point for the multi-cell paths, which subtract two cells and loop from one to the
// other. Without the clamp a vertex flung far from the rest of its primitive overflows the span
// (so a huge range passes the small-span test), and a cell at INT_MAX never ends the loop.
inline int3 gridCellClamped(float3 p, float invCell) {
    const float lim = 536870912.0f; // 2^29
    return int3(min(max(floor(p * invCell), float3(-lim)), float3(lim)));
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
    float3 d1 = q1 - p1;
    float3 d2 = q2 - p2;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    return fcd_edge_dist_sq_st(p1, d1, a, fcd_edge_inv_len_sq(a),
                               p2, d2, e, fcd_edge_inv_len_sq(e));
}

// Some vertex has more than 8 neighbors; vertAdj8 then holds overflow lists after its rows.
#ifndef GRID_RING_MORE
#define GRID_RING_MORE 0
#endif

inline bool gridIsInRing(uint vid, uint4 adj0, uint4 adj1, const device uint4* vertAdj8) {
#if GRID_RING_MORE
    if (fcd_ring_overflow_has(vid, adj1.w, (const device uint*)vertAdj8)) return true;
#endif
    return any(adj0 == vid) || any(adj1 == vid);
}

inline void gridTryInsertTopK(uint candId, float d2, thread uint bestId[4], thread float bestD2[4], thread float& worstD2) {
    if (bestId[0] == candId) { if (d2 < bestD2[0]) bestD2[0] = d2; worstD2 = max(max(bestD2[0], bestD2[1]), max(bestD2[2], bestD2[3])); return; }
    if (bestId[1] == candId) { if (d2 < bestD2[1]) bestD2[1] = d2; worstD2 = max(max(bestD2[0], bestD2[1]), max(bestD2[2], bestD2[3])); return; }
    if (bestId[2] == candId) { if (d2 < bestD2[2]) bestD2[2] = d2; worstD2 = max(max(bestD2[0], bestD2[1]), max(bestD2[2], bestD2[3])); return; }
    if (bestId[3] == candId) { if (d2 < bestD2[3]) bestD2[3] = d2; worstD2 = max(max(bestD2[0], bestD2[1]), max(bestD2[2], bestD2[3])); return; }

    uint worstIdx = 0u;
    float w = bestD2[0];
    if (bestD2[1] > w) { w = bestD2[1]; worstIdx = 1u; }
    if (bestD2[2] > w) { w = bestD2[2]; worstIdx = 2u; }
    if (bestD2[3] > w) { w = bestD2[3]; worstIdx = 3u; }
    if (d2 < w) {
        bestD2[worstIdx] = d2;
        bestId[worstIdx] = candId;
        worstD2 = max(max(bestD2[0], bestD2[1]), max(bestD2[2], bestD2[3]));
    }
}

kernel void grid_clear(
    constant GridHashParams& u          [[buffer(0)]],
    device uint*             faceCounts [[buffer(1)]],
    device uint*             edgeCounts [[buffer(2)]],
    device atomic_uint*      counters   [[buffer(3)]],
    device atomic_uint*      overflowCnt [[buffer(4)]],
    uint tid                            [[thread_position_in_grid]])
{
    if (tid < u.hashBuckets) {
        faceCounts[tid] = 0u;
        edgeCounts[tid] = 0u;
    }
    if (tid == 0u) {
        atomic_store_explicit(&counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&counters[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&overflowCnt[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&overflowCnt[1], 0u, memory_order_relaxed);
    }
}

kernel void grid_count_prims(
    constant GridHashParams& u           [[buffer(0)]],
    const device float*      pos         [[buffer(1)]],
    const device uint*       faces       [[buffer(2)]],
    const device uint*       edges       [[buffer(3)]],
    device GridFaceRec*      faceBoxes   [[buffer(4)]],
    device GridEdgeRec*      edgeBoxes   [[buffer(5)]],
    device atomic_uint*      faceCounts  [[buffer(6)]],
    device atomic_uint*      edgeCounts  [[buffer(7)]],
    device atomic_uint*      overflowCnt [[buffer(8)]],
    device GridFaceRec*      faceOverflow [[buffer(9)]],
    device GridEdgeRec*      edgeOverflow [[buffer(10)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid < u.faceCount) {
        uint o = tid * 3u;
        float3 p0 = gridReadV3(pos, faces[o + 0u]);
        float3 p1 = gridReadV3(pos, faces[o + 1u]);
        float3 p2 = gridReadV3(pos, faces[o + 2u]);
        float3 bMin = min(p0, min(p1, p2));
        float3 bMax = max(p0, max(p1, p2));
        float3 halfExt = (bMax - bMin) * 0.5f;
        float maxHE = max(halfExt.x, max(halfExt.y, halfExt.z));

        uint mode = 0u;
        if (maxHE > u.maxHalfExtentF) {
            int3 cMin = gridCellClamped(bMin, u.invCellF);
            int3 cMax = gridCellClamped(bMax, u.invCellF);
            int3 span = cMax - cMin + int3(1);
            mode = (span.x <= 3 && span.y <= 3 && span.z <= 3 && (span.x * span.y * span.z) <= GRID_MAX_CELLS_3D) ? 1u : 2u;
        }

        GridFaceRec rec;
        rec.p0Id  = float4(p0, as_type<float>(tid));
        rec.p1Tag = float4(p1, as_type<float>(mode));
        rec.p2Pad = float4(p2, 0.0f);
        faceBoxes[tid] = rec;

        if (mode == 0u) {
            int3 cell = int3(floor((bMin + bMax) * (0.5f * u.invCellF)));
            uint h = gridHash3(cell) & u.hashMask;
            atomic_fetch_add_explicit(&faceCounts[h], 1u, memory_order_relaxed);
        } else if (mode == 1u) {
            int3 cMin = gridCellClamped(bMin, u.invCellF);
            int3 cMax = gridCellClamped(bMax, u.invCellF);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        uint h = gridHash3(int3(cx, cy, cz)) & u.hashMask;
                        atomic_fetch_add_explicit(&faceCounts[h], 1u, memory_order_relaxed);
                    }
        } else {
            uint slot = atomic_fetch_add_explicit(&overflowCnt[0], 1u, memory_order_relaxed);
            if (slot < u.faceCount) faceOverflow[slot] = rec;
        }
    } else if (tid < u.faceCount + u.edgeCount) {
        uint eid = tid - u.faceCount;
        uint o = eid * 2u;
        float3 p0 = gridReadV3(pos, edges[o + 0u]);
        float3 p1 = gridReadV3(pos, edges[o + 1u]);
        float3 bMin = min(p0, p1);
        float3 bMax = max(p0, p1);
        float3 halfExt = (bMax - bMin) * 0.5f;
        float maxHE = max(halfExt.x, max(halfExt.y, halfExt.z));

        uint mode = 0u;
        if (maxHE > u.maxHalfExtentE) {
            int3 cMin = gridCellClamped(bMin, u.invCellE);
            int3 cMax = gridCellClamped(bMax, u.invCellE);
            int3 span = cMax - cMin + int3(1);
            mode = (span.x <= 3 && span.y <= 3 && span.z <= 3 && (span.x * span.y * span.z) <= GRID_MAX_CELLS_3D) ? 1u : 2u;
        }

        GridEdgeRec rec;
        rec.p0Id  = float4(p0, as_type<float>(eid));
        rec.p1Tag = float4(p1, as_type<float>(mode));
        edgeBoxes[eid] = rec;

        if (mode == 0u) {
            int3 cell = int3(floor((bMin + bMax) * (0.5f * u.invCellE)));
            uint h = gridHash3(cell) & u.hashMask;
            atomic_fetch_add_explicit(&edgeCounts[h], 1u, memory_order_relaxed);
        } else if (mode == 1u) {
            int3 cMin = gridCellClamped(bMin, u.invCellE);
            int3 cMax = gridCellClamped(bMax, u.invCellE);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        uint h = gridHash3(int3(cx, cy, cz)) & u.hashMask;
                        atomic_fetch_add_explicit(&edgeCounts[h], 1u, memory_order_relaxed);
                    }
        } else {
            uint slot = atomic_fetch_add_explicit(&overflowCnt[1], 1u, memory_order_relaxed);
            if (slot < u.edgeCount) edgeOverflow[slot] = rec;
        }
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
    uint lid                               [[thread_position_in_threadgroup]],
    uint sgId                              [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    threadgroup uint sWarpSums[8];
    const bool isEdge = (tgId >= u.numBlocks);
    const uint b = isEdge ? (tgId - u.numBlocks) : tgId;
    const uint idx = b * 256u + lid;
    const uint val = isEdge ? edgeCounts[idx] : faceCounts[idx];

    uint incl = simd_prefix_inclusive_sum(val);
    if (lane == 31u) sWarpSums[sgId] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgId == 0u) {
        uint w = (lane < 8u) ? sWarpSums[lane] : 0u;
        uint wExcl = simd_prefix_exclusive_sum(w);
        if (lane < 8u) sWarpSums[lane] = wExcl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint excl = (incl - val) + sWarpSums[sgId];
    if (isEdge) {
        edgeOffsets[idx] = excl;
        if (lid == 255u) edgeBlockSums[b] = excl + val;
    } else {
        faceOffsets[idx] = excl;
        if (lid == 255u) faceBlockSums[b] = excl + val;
    }
}

kernel void grid_scan_block_sums(
    constant GridHashParams& u             [[buffer(0)]],
    device uint*             faceBlockSums [[buffer(1)]],
    device uint*             edgeBlockSums [[buffer(2)]],
    uint tgId                              [[threadgroup_position_in_grid]],
    uint lid                               [[thread_position_in_threadgroup]],
    uint sgId                              [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    threadgroup uint sWarpSums[8];
    const bool isEdge = (tgId == 1u);
    const bool active = (lid < u.numBlocks);
    const uint val = active ? (isEdge ? edgeBlockSums[lid] : faceBlockSums[lid]) : 0u;

    uint incl = simd_prefix_inclusive_sum(val);
    if (lane == 31u) sWarpSums[sgId] = incl;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgId == 0u) {
        uint w = (lane < 8u) ? sWarpSums[lane] : 0u;
        uint wExcl = simd_prefix_exclusive_sum(w);
        if (lane < 8u) sWarpSums[lane] = wExcl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        uint excl = (incl - val) + sWarpSums[sgId];
        if (isEdge) edgeBlockSums[lid] = excl;
        else        faceBlockSums[lid] = excl;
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
    constant GridHashParams& u           [[buffer(0)]],
    const device GridFaceRec* faceBoxes  [[buffer(1)]],
    const device GridEdgeRec* edgeBoxes  [[buffer(2)]],
    device atomic_uint*       faceCursor [[buffer(3)]],
    device atomic_uint*       edgeCursor [[buffer(4)]],
    device GridFaceRec*       faceSorted [[buffer(5)]],
    device GridEdgeRec*       edgeSorted [[buffer(6)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid < u.faceCount) {
        GridFaceRec rec = faceBoxes[tid];
        uint mode = as_type<uint>(rec.p1Tag.w);
        if (mode == 2u) return;
        float3 bMin = min(rec.p0Id.xyz, min(rec.p1Tag.xyz, rec.p2Pad.xyz));
        float3 bMax = max(rec.p0Id.xyz, max(rec.p1Tag.xyz, rec.p2Pad.xyz));
        if (mode == 0u) {
            int3 cell = int3(floor((bMin + bMax) * (0.5f * u.invCellF)));
            uint h = gridHash3(cell) & u.hashMask;
            uint pos = atomic_fetch_add_explicit(&faceCursor[h], 1u, memory_order_relaxed);
            if (pos < u.faceEntryCap) {
                rec.p1Tag.w = as_type<float>(gridCellTag(cell));
                faceSorted[pos] = rec;
            }
        } else {
            int3 cMin = gridCellClamped(bMin, u.invCellF);
            int3 cMax = gridCellClamped(bMax, u.invCellF);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        int3 cell = int3(cx, cy, cz);
                        uint h = gridHash3(cell) & u.hashMask;
                        uint pos = atomic_fetch_add_explicit(&faceCursor[h], 1u, memory_order_relaxed);
                        if (pos < u.faceEntryCap) {
                            GridFaceRec outRec = rec;
                            outRec.p1Tag.w = as_type<float>(gridCellTag(cell));
                            faceSorted[pos] = outRec;
                        }
                    }
        }
    } else if (tid < u.faceCount + u.edgeCount) {
        uint eid = tid - u.faceCount;
        GridEdgeRec rec = edgeBoxes[eid];
        uint mode = as_type<uint>(rec.p1Tag.w);
        if (mode == 2u) return;
        float3 bMin = min(rec.p0Id.xyz, rec.p1Tag.xyz);
        float3 bMax = max(rec.p0Id.xyz, rec.p1Tag.xyz);
        if (mode == 0u) {
            int3 cell = int3(floor((bMin + bMax) * (0.5f * u.invCellE)));
            uint h = gridHash3(cell) & u.hashMask;
            uint pos = atomic_fetch_add_explicit(&edgeCursor[h], 1u, memory_order_relaxed);
            if (pos < u.edgeEntryCap) {
                rec.p1Tag.w = as_type<float>(gridCellTag(cell));
                edgeSorted[pos] = rec;
            }
        } else {
            int3 cMin = gridCellClamped(bMin, u.invCellE);
            int3 cMax = gridCellClamped(bMax, u.invCellE);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        int3 cell = int3(cx, cy, cz);
                        uint h = gridHash3(cell) & u.hashMask;
                        uint pos = atomic_fetch_add_explicit(&edgeCursor[h], 1u, memory_order_relaxed);
                        if (pos < u.edgeEntryCap) {
                            GridEdgeRec outRec = rec;
                            outRec.p1Tag.w = as_type<float>(gridCellTag(cell));
                            edgeSorted[pos] = outRec;
                        }
                    }
        }
    }
}

inline void gridTestFaceCandidate(
    uint vid, float3 pv, uint4 adj0, uint4 adj1, const device uint4* vertAdj8,
    GridFaceRec rec,
    const device uint* faces,
    thread uint bestId[4], thread float bestD2[4], thread float& worstD2)
{
    float3 p0 = rec.p0Id.xyz;
    float3 p1 = rec.p1Tag.xyz;
    float3 p2 = rec.p2Pad.xyz;
    float3 bMin = min(p0, min(p1, p2));
    float3 bMax = max(p0, max(p1, p2));
    float3 dBox = max(max(bMin - pv, pv - bMax), float3(0.0f));
    if (dot(dBox, dBox) >= worstD2) return;

    float d2 = gridTriangleDistSq(pv, p0, p1, p2);
    if (d2 >= worstD2) return;

    uint fid = as_type<uint>(rec.p0Id.w);
    uint fBase = fid * 3u;
    uint fa = faces[fBase + 0u];
    uint fb = faces[fBase + 1u];
    uint fc = faces[fBase + 2u];
    if (fa == vid || fb == vid || fc == vid) return;

    if (d2 >= GRID_CREASE_R2) {
        bool isAdj = gridIsInRing(fa, adj0, adj1, vertAdj8) ||
                     gridIsInRing(fb, adj0, adj1, vertAdj8) ||
                     gridIsInRing(fc, adj0, adj1, vertAdj8);
        if (isAdj) return;
    }

    gridTryInsertTopK(fid, d2, bestId, bestD2, worstD2);
}

inline void gridTestEdgeCandidate(
    uint eid, uint ea, uint eb, float3 ea0, float3 ea1, float3 eMin, float3 eMax,
    uint4 adjA0, uint4 adjA1, uint4 adjB0, uint4 adjB1, const device uint4* vertAdj8,
    GridEdgeRec rec,
    const device uint* edges,
    thread uint bestId[4], thread float bestD2[4], thread float& worstD2)
{
    uint oe = as_type<uint>(rec.p0Id.w);
    if (oe <= eid) return;

    float3 eb0 = rec.p0Id.xyz;
    float3 eb1 = rec.p1Tag.xyz;
    float3 oMin = min(eb0, eb1);
    float3 oMax = max(eb0, eb1);
    float3 dBox = max(max(oMin - eMax, eMin - oMax), float3(0.0f));
    if (dot(dBox, dBox) >= worstD2) return;

    float d2 = gridSegmentDistSq(ea0, ea1, eb0, eb1);
    if (d2 >= worstD2) return;

    uint oBase = oe * 2u;
    uint oa = edges[oBase + 0u];
    uint ob = edges[oBase + 1u];
    if (oa == ea || oa == eb || ob == ea || ob == eb) return;

    if (d2 >= GRID_CREASE_R2) {
        bool isAdj = gridIsInRing(oa, adjA0, adjA1, vertAdj8) || gridIsInRing(ob, adjA0, adjA1, vertAdj8) ||
                     gridIsInRing(oa, adjB0, adjB1, vertAdj8) || gridIsInRing(ob, adjB0, adjB1, vertAdj8);
        if (isAdj) return;
    }

    gridTryInsertTopK(oe, d2, bestId, bestD2, worstD2);
}

inline bool gridCellBoxPrunePoint(int3 cell, float cellSize, float pad, float3 pv, float worstD2) {
    float3 cMin = float3(cell) * cellSize - float3(pad);
    float3 cMax = float3(cell + int3(1)) * cellSize + float3(pad);
    float3 d = max(max(cMin - pv, pv - cMax), float3(0.0f));
    return dot(d, d) >= worstD2;
}

inline bool gridCellBoxPruneBox(int3 cell, float cellSize, float pad, float3 eMin, float3 eMax, float worstD2) {
    float3 cMin = float3(cell) * cellSize - float3(pad);
    float3 cMax = float3(cell + int3(1)) * cellSize + float3(pad);
    float3 d = max(max(cMin - eMax, eMin - cMax), float3(0.0f));
    return dot(d, d) >= worstD2;
}

kernel void grid_query_both(
    constant GridHashParams& u            [[buffer(0)]],
    const device float*      pos          [[buffer(1)]],
    const device uint*       faces        [[buffer(2)]],
    const device uint*       edges        [[buffer(3)]],
    const device uint4*      vertAdj8     [[buffer(4)]],
    const device uint*       faceCounts   [[buffer(5)]],
    const device uint*       faceOffsets  [[buffer(6)]],
    const device GridFaceRec* faceSorted  [[buffer(7)]],
    const device uint*       edgeCounts   [[buffer(8)]],
    const device uint*       edgeOffsets  [[buffer(9)]],
    const device GridEdgeRec* edgeSorted  [[buffer(10)]],
    device atomic_uint*      counters     [[buffer(11)]],
    device uint*             vtPairV      [[buffer(12)]],
    device uint*             vtPairF      [[buffer(13)]],
    device uint*             eePair0      [[buffer(14)]],
    device uint*             eePair1      [[buffer(15)]],
    const device uint*       vertOrder    [[buffer(16)]],
    const device uint*       edgeOrder    [[buffer(17)]],
    const device uint*       overflowCnt  [[buffer(18)]],
    const device GridFaceRec* faceOverflow [[buffer(19)]],
    const device GridEdgeRec* edgeOverflow [[buffer(20)]],
    device uint4*            prevVt       [[buffer(21)]],
    device uint4*            prevEe       [[buffer(22)]],
    uint tgId                             [[threadgroup_position_in_grid]],
    uint lid                              [[thread_position_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint vtTgCount = (u.vertexCount + 127u) / 128u;
    uint emitCount = 0u;
    uint bestId[4] = { GRID_INVALID_ID, GRID_INVALID_ID, GRID_INVALID_ID, GRID_INVALID_ID };

    if (tgId < vtTgCount) {
        uint qIdx = tgId * 128u + lid;
        uint vid = (qIdx < u.vertexCount) ? vertOrder[qIdx] : GRID_INVALID_ID;
        if (vid != GRID_INVALID_ID) {
            float3 pv = gridReadV3(pos, vid);
            uint4 adj0 = vertAdj8[vid * 2u + 0u];
            uint4 adj1 = vertAdj8[vid * 2u + 1u];

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            float worstD2 = u.queryRadiusSq;

            // 1. Exact temporal Top-4 radius warm-start
            uint4 pPrev = prevVt[vid];
            uint prevIds[4] = { pPrev.x, pPrev.y, pPrev.z, pPrev.w };
            for (uint k = 0u; k < 4u; ++k) {
                uint fid = prevIds[k];
                if (fid >= u.faceCount) continue;
                uint fBase = fid * 3u;
                uint fa = faces[fBase + 0u], fb = faces[fBase + 1u], fc = faces[fBase + 2u];
                if (fa == vid || fb == vid || fc == vid) continue;
                float d2 = gridTriangleDistSq(pv, gridReadV3(pos, fa), gridReadV3(pos, fb), gridReadV3(pos, fc));
                if (d2 >= worstD2) continue;
                if (d2 >= GRID_CREASE_R2 && (gridIsInRing(fa, adj0, adj1, vertAdj8) || gridIsInRing(fb, adj0, adj1, vertAdj8) || gridIsInRing(fc, adj0, adj1, vertAdj8))) continue;
                gridTryInsertTopK(fid, d2, bestId, bestD2, worstD2);
            }

            // 2. Center-first flattened 27-bit ctz walk (Aaltonen / Claybook style) + warm-started cell pruning
            int3 c0 = int3(floor(pv * u.invCellF));
            uint activeMask = 0u;
            for (uint bit = 0u; bit < 27u; ++bit) {
                int3 cell = c0 + GRID_OFF27[bit];
                if (bit > 0u && gridCellBoxPrunePoint(cell, u.cellSizeF, u.maxHalfExtentF, pv, worstD2)) continue;
                uint h = gridHash3(cell) & u.hashMask;
                if (faceCounts[h] > 0u) activeMask |= (1u << bit);
            }
            if (activeMask != 0u) {
                uint idx = 0u, end = 0u, tag = 0u;
                while (activeMask != 0u) {
                    uint bit = ctz(activeMask);
                    int3 cell = c0 + GRID_OFF27[bit];
                    if (bit > 0u && gridCellBoxPrunePoint(cell, u.cellSizeF, u.maxHalfExtentF, pv, worstD2)) {
                        activeMask &= (activeMask - 1u);
                        continue;
                    }
                    uint h = gridHash3(cell) & u.hashMask;
                    idx = faceOffsets[h];
                    end = min(idx + faceCounts[h], u.faceEntryCap);
                    if (idx >= end) {  // bucket starts past the entry cap: nothing stored
                        activeMask &= (activeMask - 1u);
                        continue;
                    }
                    tag = gridCellTag(cell);
                    break;
                }
                while (activeMask != 0u) {
                    GridFaceRec rec = faceSorted[idx];
                    if (as_type<uint>(rec.p1Tag.w) == tag) {
                        gridTestFaceCandidate(vid, pv, adj0, adj1, vertAdj8, rec, faces, bestId, bestD2, worstD2);
                    }
                    if (++idx >= end) {
                        activeMask &= (activeMask - 1u);
                        while (activeMask != 0u) {
                            uint bit = ctz(activeMask);
                            int3 cell = c0 + GRID_OFF27[bit];
                            if (gridCellBoxPrunePoint(cell, u.cellSizeF, u.maxHalfExtentF, pv, worstD2)) {
                                activeMask &= (activeMask - 1u);
                                continue;
                            }
                            uint h = gridHash3(cell) & u.hashMask;
                            idx = faceOffsets[h];
                            end = min(idx + faceCounts[h], u.faceEntryCap);
                            if (idx >= end) {  // bucket starts past the entry cap: nothing stored
                                activeMask &= (activeMask - 1u);
                                continue;
                            }
                            tag = gridCellTag(cell);
                            break;
                        }
                    }
                }
            }
            uint ovF = min(overflowCnt[0], u.faceCount);
            for (uint i = 0u; i < ovF; ++i) {
                gridTestFaceCandidate(vid, pv, adj0, adj1, vertAdj8, faceOverflow[i], faces, bestId, bestD2, worstD2);
            }
            prevVt[vid] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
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
        uint qIdx = (tgId - vtTgCount) * 128u + lid;
        uint eid = (qIdx < u.edgeCount) ? edgeOrder[qIdx] : GRID_INVALID_ID;
        if (eid != GRID_INVALID_ID) {
            uint eBase = eid * 2u;
            uint ea = edges[eBase + 0u];
            uint eb = edges[eBase + 1u];
            float3 ea0 = gridReadV3(pos, ea);
            float3 ea1 = gridReadV3(pos, eb);
            float3 eMin = min(ea0, ea1);
            float3 eMax = max(ea0, ea1);
            float3 halfExt = (eMax - eMin) * 0.5f;
            float maxHE = max(halfExt.x, max(halfExt.y, halfExt.z));

            uint4 adjA0 = vertAdj8[ea * 2u + 0u];
            uint4 adjA1 = vertAdj8[ea * 2u + 1u];
            uint4 adjB0 = vertAdj8[eb * 2u + 0u];
            uint4 adjB1 = vertAdj8[eb * 2u + 1u];

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            float worstD2 = u.queryRadiusSq;

            // 1. Exact temporal Top-4 radius warm-start
            uint4 ePrev = prevEe[eid];
            uint prevIds[4] = { ePrev.x, ePrev.y, ePrev.z, ePrev.w };
            for (uint k = 0u; k < 4u; ++k) {
                uint oe = prevIds[k];
                if (oe <= eid || oe >= u.edgeCount) continue;
                uint oBase = oe * 2u;
                uint oa = edges[oBase + 0u], ob = edges[oBase + 1u];
                if (oa == ea || oa == eb || ob == ea || ob == eb) continue;
                float d2 = gridSegmentDistSq(ea0, ea1, gridReadV3(pos, oa), gridReadV3(pos, ob));
                if (d2 >= worstD2) continue;
                if (d2 >= GRID_CREASE_R2 && (gridIsInRing(oa, adjA0, adjA1, vertAdj8) || gridIsInRing(ob, adjA0, adjA1, vertAdj8) ||
                                             gridIsInRing(oa, adjB0, adjB1, vertAdj8) || gridIsInRing(ob, adjB0, adjB1, vertAdj8))) continue;
                gridTryInsertTopK(oe, d2, bestId, bestD2, worstD2);
            }

            // 2. Center-first flattened 27-bit ctz walk + warm-started cell pruning
            if (maxHE <= u.maxHalfExtentE) {
                int3 c0 = int3(floor((eMin + eMax) * (0.5f * u.invCellE)));
                uint activeMask = 0u;
                for (uint bit = 0u; bit < 27u; ++bit) {
                    int3 cell = c0 + GRID_OFF27[bit];
                    if (bit > 0u && gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) continue;
                    uint h = gridHash3(cell) & u.hashMask;
                    if (edgeCounts[h] > 0u) activeMask |= (1u << bit);
                }
                if (activeMask != 0u) {
                    uint idx = 0u, end = 0u, tag = 0u;
                    while (activeMask != 0u) {
                        uint bit = ctz(activeMask);
                        int3 cell = c0 + GRID_OFF27[bit];
                        if (bit > 0u && gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) {
                            activeMask &= (activeMask - 1u);
                            continue;
                        }
                        uint h = gridHash3(cell) & u.hashMask;
                        idx = edgeOffsets[h];
                        end = min(idx + edgeCounts[h], u.edgeEntryCap);
                        if (idx >= end) {  // bucket starts past the entry cap: nothing stored
                            activeMask &= (activeMask - 1u);
                            continue;
                        }
                        tag = gridCellTag(cell);
                        break;
                    }
                    while (activeMask != 0u) {
                        GridEdgeRec rec = edgeSorted[idx];
                        if (as_type<uint>(rec.p1Tag.w) == tag) {
                            gridTestEdgeCandidate(eid, ea, eb, ea0, ea1, eMin, eMax,
                                                  adjA0, adjA1, adjB0, adjB1, vertAdj8,
                                                  rec, edges, bestId, bestD2, worstD2);
                        }
                        if (++idx >= end) {
                            activeMask &= (activeMask - 1u);
                            while (activeMask != 0u) {
                                uint bit = ctz(activeMask);
                                int3 cell = c0 + GRID_OFF27[bit];
                                if (gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) {
                                    activeMask &= (activeMask - 1u);
                                    continue;
                                }
                                uint h = gridHash3(cell) & u.hashMask;
                                idx = edgeOffsets[h];
                                end = min(idx + edgeCounts[h], u.edgeEntryCap);
                                if (idx >= end) {  // bucket starts past the entry cap: nothing stored
                                    activeMask &= (activeMask - 1u);
                                    continue;
                                }
                                tag = gridCellTag(cell);
                                break;
                            }
                        }
                    }
                }
            } else {
                float3 pad = float3(sqrt(worstD2) + u.maxHalfExtentE);
                int3 qMin = gridCellClamped(eMin - pad, u.invCellE);
                int3 qMax = gridCellClamped(eMax + pad, u.invCellE);
                int3 qSpan = qMax - qMin + int3(1);
                if (qSpan.x <= 6 && qSpan.y <= 6 && qSpan.z <= 6) {
                    for (int cz = qMin.z; cz <= qMax.z; ++cz)
                        for (int cy = qMin.y; cy <= qMax.y; ++cy)
                            for (int cx = qMin.x; cx <= qMax.x; ++cx) {
                                int3 cell = int3(cx, cy, cz);
                                if (gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) continue;
                                uint h = gridHash3(cell) & u.hashMask;
                                uint count = edgeCounts[h];
                                if (count == 0u) continue;
                                uint start = edgeOffsets[h];
                                uint end = min(start + count, u.edgeEntryCap);
                                uint tag = gridCellTag(cell);
                                for (uint idx = start; idx < end; ++idx) {
                                    GridEdgeRec rec = edgeSorted[idx];
                                    if (as_type<uint>(rec.p1Tag.w) != tag) continue;
                                    gridTestEdgeCandidate(eid, ea, eb, ea0, ea1, eMin, eMax,
                                                          adjA0, adjA1, adjB0, adjB1, vertAdj8,
                                                          rec, edges, bestId, bestD2, worstD2);
                                }
                            }
                } else {
                    for (uint oe = eid + 1u; oe < u.edgeCount; ++oe) {
                        uint oBase = oe * 2u;
                        uint oa = edges[oBase + 0u];
                        uint ob = edges[oBase + 1u];
                        if (oa == ea || oa == eb || ob == ea || ob == eb) continue;
                        float3 eb0 = gridReadV3(pos, oa);
                        float3 eb1 = gridReadV3(pos, ob);
                        float d2 = gridSegmentDistSq(ea0, ea1, eb0, eb1);
                        if (d2 >= worstD2) continue;
                        if (d2 >= GRID_CREASE_R2) {
                            bool isAdj = gridIsInRing(oa, adjA0, adjA1, vertAdj8) || gridIsInRing(ob, adjA0, adjA1, vertAdj8) ||
                                         gridIsInRing(oa, adjB0, adjB1, vertAdj8) || gridIsInRing(ob, adjB0, adjB1, vertAdj8);
                            if (isAdj) continue;
                        }
                        gridTryInsertTopK(oe, d2, bestId, bestD2, worstD2);
                    }
                }
            }
            uint ovE = min(overflowCnt[1], u.edgeCount);
            for (uint i = 0u; i < ovE; ++i) {
                gridTestEdgeCandidate(eid, ea, eb, ea0, ea1, eMin, eMax,
                                      adjA0, adjA1, adjB0, adjB1, vertAdj8,
                                      edgeOverflow[i], edges, bestId, bestD2, worstD2);
            }
            prevEe[eid] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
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
