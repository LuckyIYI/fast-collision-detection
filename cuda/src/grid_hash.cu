#include "fcd_internal.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace fcd {

static constexpr uint32_t GRID_CAND_K       = 4u;
static constexpr float    GRID_CREASE_R2    = 0.0024f * 0.0024f;
static constexpr int      GRID_MAX_CELLS_3D = 27;

// Center-first 3x3x3 offset table (bit 0 = center -> shrinks worstD2 immediately!)
__device__ __constant__ int3 GRID_OFF27[27] = {
    { 0, 0, 0},
    {-1, 0, 0}, { 1, 0, 0}, { 0,-1, 0}, { 0, 1, 0}, { 0, 0,-1}, { 0, 0, 1},
    {-1,-1, 0}, { 1,-1, 0}, {-1, 1, 0}, { 1, 1, 0},
    {-1, 0,-1}, { 1, 0,-1}, {-1, 0, 1}, { 1, 0, 1},
    { 0,-1,-1}, { 0, 1,-1}, { 0,-1, 1}, { 0, 1, 1},
    {-1,-1,-1}, { 1,-1,-1}, {-1, 1,-1}, { 1, 1,-1},
    {-1,-1, 1}, { 1,-1, 1}, {-1, 1, 1}, { 1, 1, 1}
};

static __device__ __forceinline__ uint32_t gridHash3(int3 c) {
    return (static_cast<uint32_t>(c.x) * 73856093u) ^
           (static_cast<uint32_t>(c.y) * 19349663u) ^
           (static_cast<uint32_t>(c.z) * 83492791u);
}

static __device__ __forceinline__ uint32_t gridCellTag(int3 c) {
    return (static_cast<uint32_t>(c.x) * 2654435761u) ^
           (static_cast<uint32_t>(c.y) * 2246822519u) ^
           (static_cast<uint32_t>(c.z) * 3266489917u);
}

static __device__ __forceinline__ int3 gridFloor3(float3 p, float invCell) {
    return make_int3(
        static_cast<int>(floorf(p.x * invCell)),
        static_cast<int>(floorf(p.y * invCell)),
        static_cast<int>(floorf(p.z * invCell))
    );
}

// Cell of a point for the multi-cell paths, which subtract two cells and loop from one to the
// other. Without the clamp a vertex flung far from the rest of its primitive overflows the span
// (so a huge range passes the small-span test), and a cell at INT_MAX never ends the loop.
static __device__ __forceinline__ int3 gridFloor3Clamped(float3 p, float invCell) {
    const float lim = 536870912.0f; // 2^29
    return make_int3(
        static_cast<int>(fminf(fmaxf(floorf(p.x * invCell), -lim), lim)),
        static_cast<int>(fminf(fmaxf(floorf(p.y * invCell), -lim), lim)),
        static_cast<int>(fminf(fmaxf(floorf(p.z * invCell), -lim), lim))
    );
}

static __device__ __forceinline__ float gridTriangleDistSq(
    float3 p, float3 a, float3 b, float3 c
) {
    const float3 ab = f3_sub(b, a);
    const float3 ac = f3_sub(c, a);
    const float3 ap = f3_sub(p, a);
    const float d1 = f3_dot(ab, ap);
    const float d2 = f3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return f3_dot(ap, ap);

    const float3 bp = f3_sub(p, b);
    const float d3 = f3_dot(ab, bp);
    const float d4 = f3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return f3_dot(bp, bp);

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        const float3 d = f3_sub(ap, f3_mul(ab, v));
        return f3_dot(d, d);
    }

    const float3 cp = f3_sub(p, c);
    const float d5 = f3_dot(ab, cp);
    const float d6 = f3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return f3_dot(cp, cp);

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        const float3 d = f3_sub(ap, f3_mul(ac, w));
        return f3_dot(d, d);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const float3 d = f3_sub(bp, f3_mul(f3_sub(c, b), w));
        return f3_dot(d, d);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    const float3 d = f3_sub(ap, f3_add(f3_mul(ab, v), f3_mul(ac, w)));
    return f3_dot(d, d);
}

static __device__ __forceinline__ float gridSegmentDistSq(
    float3 p1, float3 q1, float3 p2, float3 q2
) {
    const float3 d1 = f3_sub(q1, p1);
    const float3 d2 = f3_sub(q2, p2);
    const float a = f3_dot(d1, d1);
    const float e = f3_dot(d2, d2);
    return fcd_edge_dist_sq_st(p1, d1, a, (a > 1e-12f) ? 1.0f / a : 0.0f,
                               p2, d2, e, (e > 1e-12f) ? 1.0f / e : 0.0f);
}

template <bool RingMore>
static __device__ __forceinline__ bool gridIsInAdj8(uint32_t vid, uint4 adj0, uint4 adj1, const uint4* __restrict__ table) {
    return fcdRingHas<RingMore>(vid, adj0, adj1, table);
}

static __device__ __forceinline__ void gridTryInsertTopK(
    uint32_t candId, float d2, uint32_t bestId[4], float bestD2[4], float& worstD2
) {
    if (bestId[0] == candId) { if (d2 < bestD2[0]) bestD2[0] = d2; worstD2 = fmaxf(fmaxf(bestD2[0], bestD2[1]), fmaxf(bestD2[2], bestD2[3])); return; }
    if (bestId[1] == candId) { if (d2 < bestD2[1]) bestD2[1] = d2; worstD2 = fmaxf(fmaxf(bestD2[0], bestD2[1]), fmaxf(bestD2[2], bestD2[3])); return; }
    if (bestId[2] == candId) { if (d2 < bestD2[2]) bestD2[2] = d2; worstD2 = fmaxf(fmaxf(bestD2[0], bestD2[1]), fmaxf(bestD2[2], bestD2[3])); return; }
    if (bestId[3] == candId) { if (d2 < bestD2[3]) bestD2[3] = d2; worstD2 = fmaxf(fmaxf(bestD2[0], bestD2[1]), fmaxf(bestD2[2], bestD2[3])); return; }

    uint32_t worstIdx = 0u;
    float w = bestD2[0];
    if (bestD2[1] > w) { w = bestD2[1]; worstIdx = 1u; }
    if (bestD2[2] > w) { w = bestD2[2]; worstIdx = 2u; }
    if (bestD2[3] > w) { w = bestD2[3]; worstIdx = 3u; }
    if (d2 < w) {
        bestD2[worstIdx] = d2;
        bestId[worstIdx] = candId;
        worstD2 = fmaxf(fmaxf(bestD2[0], bestD2[1]), fmaxf(bestD2[2], bestD2[3]));
    }
}

__global__ void grid_clear_kernel(
    GridHashCudaParams u,
    uint32_t* __restrict__ faceCounts,
    uint32_t* __restrict__ edgeCounts,
    uint32_t* __restrict__ counters,
    uint32_t* __restrict__ overflowCnt
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < u.hashBuckets) {
        faceCounts[tid] = 0u;
        edgeCounts[tid] = 0u;
    }
    if (tid == 0u) {
        counters[0] = 0u;
        counters[1] = 0u;
        overflowCnt[0] = 0u;
        overflowCnt[1] = 0u;
    }
}

__global__ void grid_count_prims_kernel(
    GridHashCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    const uint32_t* __restrict__ edges,
    GridFaceRec* __restrict__ faceBoxes,
    GridEdgeRec* __restrict__ edgeBoxes,
    uint32_t* __restrict__ faceCounts,
    uint32_t* __restrict__ edgeCounts,
    uint32_t* __restrict__ overflowCnt,
    GridFaceRec* __restrict__ faceOverflow,
    GridEdgeRec* __restrict__ edgeOverflow
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < u.faceCount) {
        const uint32_t o = tid * 3u;
        const float3 p0 = readV3(pos, faces[o + 0u]);
        const float3 p1 = readV3(pos, faces[o + 1u]);
        const float3 p2 = readV3(pos, faces[o + 2u]);
        const float3 bMin = make_float3(fminf(p0.x, fminf(p1.x, p2.x)),
                                        fminf(p0.y, fminf(p1.y, p2.y)),
                                        fminf(p0.z, fminf(p1.z, p2.z)));
        const float3 bMax = make_float3(fmaxf(p0.x, fmaxf(p1.x, p2.x)),
                                        fmaxf(p0.y, fmaxf(p1.y, p2.y)),
                                        fmaxf(p0.z, fmaxf(p1.z, p2.z)));
        const float maxHE = 0.5f * fmaxf(bMax.x - bMin.x, fmaxf(bMax.y - bMin.y, bMax.z - bMin.z));

        uint32_t mode = 0u;
        if (maxHE > u.maxHalfExtentF) {
            const int3 cMin = gridFloor3Clamped(bMin, u.invCellF);
            const int3 cMax = gridFloor3Clamped(bMax, u.invCellF);
            const int sx = cMax.x - cMin.x + 1;
            const int sy = cMax.y - cMin.y + 1;
            const int sz = cMax.z - cMin.z + 1;
            mode = (sx <= 3 && sy <= 3 && sz <= 3 && (sx * sy * sz) <= GRID_MAX_CELLS_3D) ? 1u : 2u;
        }

        GridFaceRec rec;
        rec.p0Id  = make_float4(p0.x, p0.y, p0.z, __uint_as_float(tid));
        rec.p1Tag = make_float4(p1.x, p1.y, p1.z, __uint_as_float(mode));
        rec.p2Pad = make_float4(p2.x, p2.y, p2.z, 0.0f);
        faceBoxes[tid] = rec;

        if (mode == 0u) {
            const float3 mid = f3_mul(f3_add(bMin, bMax), 0.5f);
            const uint32_t h = gridHash3(gridFloor3(mid, u.invCellF)) & u.hashMask;
            atomicAdd(&faceCounts[h], 1u);
        } else if (mode == 1u) {
            const int3 cMin = gridFloor3Clamped(bMin, u.invCellF);
            const int3 cMax = gridFloor3Clamped(bMax, u.invCellF);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        const uint32_t h = gridHash3(make_int3(cx, cy, cz)) & u.hashMask;
                        atomicAdd(&faceCounts[h], 1u);
                    }
        } else {
            const uint32_t slot = atomicAdd(&overflowCnt[0], 1u);
            if (slot < u.faceCount) faceOverflow[slot] = rec;
        }
    } else if (tid < u.faceCount + u.edgeCount) {
        const uint32_t eid = tid - u.faceCount;
        const uint32_t o = eid * 2u;
        const float3 p0 = readV3(pos, edges[o + 0u]);
        const float3 p1 = readV3(pos, edges[o + 1u]);
        const float3 bMin = make_float3(fminf(p0.x, p1.x), fminf(p0.y, p1.y), fminf(p0.z, p1.z));
        const float3 bMax = make_float3(fmaxf(p0.x, p1.x), fmaxf(p0.y, p1.y), fmaxf(p0.z, p1.z));
        const float maxHE = 0.5f * fmaxf(bMax.x - bMin.x, fmaxf(bMax.y - bMin.y, bMax.z - bMin.z));

        uint32_t mode = 0u;
        if (maxHE > u.maxHalfExtentE) {
            const int3 cMin = gridFloor3Clamped(bMin, u.invCellE);
            const int3 cMax = gridFloor3Clamped(bMax, u.invCellE);
            const int sx = cMax.x - cMin.x + 1;
            const int sy = cMax.y - cMin.y + 1;
            const int sz = cMax.z - cMin.z + 1;
            mode = (sx <= 3 && sy <= 3 && sz <= 3 && (sx * sy * sz) <= GRID_MAX_CELLS_3D) ? 1u : 2u;
        }

        GridEdgeRec rec;
        rec.p0Id  = make_float4(p0.x, p0.y, p0.z, __uint_as_float(eid));
        rec.p1Tag = make_float4(p1.x, p1.y, p1.z, __uint_as_float(mode));
        edgeBoxes[eid] = rec;

        if (mode == 0u) {
            const float3 mid = f3_mul(f3_add(bMin, bMax), 0.5f);
            const uint32_t h = gridHash3(gridFloor3(mid, u.invCellE)) & u.hashMask;
            atomicAdd(&edgeCounts[h], 1u);
        } else if (mode == 1u) {
            const int3 cMin = gridFloor3Clamped(bMin, u.invCellE);
            const int3 cMax = gridFloor3Clamped(bMax, u.invCellE);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        const uint32_t h = gridHash3(make_int3(cx, cy, cz)) & u.hashMask;
                        atomicAdd(&edgeCounts[h], 1u);
                    }
        } else {
            const uint32_t slot = atomicAdd(&overflowCnt[1], 1u);
            if (slot < u.edgeCount) edgeOverflow[slot] = rec;
        }
    }
}

static __device__ __forceinline__ uint32_t warpInclusiveScan(uint32_t val, uint32_t lane) {
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    return val;
}

static __device__ __forceinline__ uint32_t warpSum(uint32_t val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

static __device__ __forceinline__ uint32_t warpExclusivePrefixSum(uint32_t val, uint32_t lane) {
    return warpInclusiveScan(val, lane) - val;
}

__global__ void grid_scan_blocks_kernel(
    GridHashCudaParams u,
    const uint32_t* __restrict__ faceCounts,
    const uint32_t* __restrict__ edgeCounts,
    uint32_t* __restrict__ faceOffsets,
    uint32_t* __restrict__ edgeOffsets,
    uint32_t* __restrict__ faceBlockSums,
    uint32_t* __restrict__ edgeBlockSums
) {
    __shared__ uint32_t sWarpSums[8];
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid  = threadIdx.x;
    const uint32_t warp = lid >> 5u;
    const uint32_t lane = lid & 31u;
    const bool isEdge = (tgId >= u.numBlocks);
    const uint32_t b = isEdge ? (tgId - u.numBlocks) : tgId;
    const uint32_t idx = b * 256u + lid;
    const uint32_t val = isEdge ? edgeCounts[idx] : faceCounts[idx];

    const uint32_t incl = warpInclusiveScan(val, lane);
    if (lane == 31u) sWarpSums[warp] = incl;
    __syncthreads();

    if (warp == 0u) {
        const uint32_t w = (lane < 8u) ? sWarpSums[lane] : 0u;
        const uint32_t wIncl = warpInclusiveScan(w, lane);
        if (lane < 8u) sWarpSums[lane] = wIncl - w;
    }
    __syncthreads();

    const uint32_t excl = (incl - val) + sWarpSums[warp];
    if (isEdge) {
        edgeOffsets[idx] = excl;
        if (lid == 255u) edgeBlockSums[b] = excl + val;
    } else {
        faceOffsets[idx] = excl;
        if (lid == 255u) faceBlockSums[b] = excl + val;
    }
}

__global__ void grid_scan_block_sums_kernel(
    GridHashCudaParams u,
    uint32_t* __restrict__ faceBlockSums,
    uint32_t* __restrict__ edgeBlockSums
) {
    __shared__ uint32_t sWarpSums[8];
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid  = threadIdx.x;
    const uint32_t warp = lid >> 5u;
    const uint32_t lane = lid & 31u;
    const bool isEdge = (tgId == 1u);
    const bool active = (lid < u.numBlocks);
    const uint32_t val = active ? (isEdge ? edgeBlockSums[lid] : faceBlockSums[lid]) : 0u;

    const uint32_t incl = warpInclusiveScan(val, lane);
    if (lane == 31u) sWarpSums[warp] = incl;
    __syncthreads();

    if (warp == 0u) {
        const uint32_t w = (lane < 8u) ? sWarpSums[lane] : 0u;
        const uint32_t wIncl = warpInclusiveScan(w, lane);
        if (lane < 8u) sWarpSums[lane] = wIncl - w;
    }
    __syncthreads();

    if (active) {
        const uint32_t excl = (incl - val) + sWarpSums[warp];
        if (isEdge) edgeBlockSums[lid] = excl;
        else        faceBlockSums[lid] = excl;
    }
}

__global__ void grid_add_and_init_cursor_kernel(
    GridHashCudaParams u,
    uint32_t* __restrict__ faceOffsets,
    uint32_t* __restrict__ edgeOffsets,
    const uint32_t* __restrict__ faceBlockSums,
    const uint32_t* __restrict__ edgeBlockSums,
    uint32_t* __restrict__ faceCursor,
    uint32_t* __restrict__ edgeCursor
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= u.hashBuckets) return;
    const uint32_t b = tid >> 8u;
    const uint32_t fOff = faceOffsets[tid] + faceBlockSums[b];
    const uint32_t eOff = edgeOffsets[tid] + edgeBlockSums[b];
    faceOffsets[tid] = fOff;
    faceCursor[tid]  = fOff;
    edgeOffsets[tid] = eOff;
    edgeCursor[tid]  = eOff;
}

__global__ void grid_scatter_prims_kernel(
    GridHashCudaParams u,
    const GridFaceRec* __restrict__ faceBoxes,
    const GridEdgeRec* __restrict__ edgeBoxes,
    uint32_t* __restrict__ faceCursor,
    uint32_t* __restrict__ edgeCursor,
    GridFaceRec* __restrict__ faceSorted,
    GridEdgeRec* __restrict__ edgeSorted
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < u.faceCount) {
        GridFaceRec rec = faceBoxes[tid];
        const uint32_t mode = __float_as_uint(rec.p1Tag.w);
        if (mode == 2u) return;
        const float3 p0 = make_float3(rec.p0Id.x, rec.p0Id.y, rec.p0Id.z);
        const float3 p1 = make_float3(rec.p1Tag.x, rec.p1Tag.y, rec.p1Tag.z);
        const float3 p2 = make_float3(rec.p2Pad.x, rec.p2Pad.y, rec.p2Pad.z);
        const float3 bMin = make_float3(fminf(p0.x, fminf(p1.x, p2.x)),
                                        fminf(p0.y, fminf(p1.y, p2.y)),
                                        fminf(p0.z, fminf(p1.z, p2.z)));
        const float3 bMax = make_float3(fmaxf(p0.x, fmaxf(p1.x, p2.x)),
                                        fmaxf(p0.y, fmaxf(p1.y, p2.y)),
                                        fmaxf(p0.z, fmaxf(p1.z, p2.z)));
        if (mode == 0u) {
            const int3 cell = gridFloor3(f3_mul(f3_add(bMin, bMax), 0.5f), u.invCellF);
            const uint32_t h = gridHash3(cell) & u.hashMask;
            const uint32_t pos = atomicAdd(&faceCursor[h], 1u);
            if (pos < u.faceEntryCap) {
                rec.p1Tag.w = __uint_as_float(gridCellTag(cell));
                faceSorted[pos] = rec;
            }
        } else {
            const int3 cMin = gridFloor3Clamped(bMin, u.invCellF);
            const int3 cMax = gridFloor3Clamped(bMax, u.invCellF);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        const int3 cell = make_int3(cx, cy, cz);
                        const uint32_t h = gridHash3(cell) & u.hashMask;
                        const uint32_t pos = atomicAdd(&faceCursor[h], 1u);
                        if (pos < u.faceEntryCap) {
                            GridFaceRec outRec = rec;
                            outRec.p1Tag.w = __uint_as_float(gridCellTag(cell));
                            faceSorted[pos] = outRec;
                        }
                    }
        }
    } else if (tid < u.faceCount + u.edgeCount) {
        const uint32_t eid = tid - u.faceCount;
        GridEdgeRec rec = edgeBoxes[eid];
        const uint32_t mode = __float_as_uint(rec.p1Tag.w);
        if (mode == 2u) return;
        const float3 p0 = make_float3(rec.p0Id.x, rec.p0Id.y, rec.p0Id.z);
        const float3 p1 = make_float3(rec.p1Tag.x, rec.p1Tag.y, rec.p1Tag.z);
        const float3 bMin = make_float3(fminf(p0.x, p1.x), fminf(p0.y, p1.y), fminf(p0.z, p1.z));
        const float3 bMax = make_float3(fmaxf(p0.x, p1.x), fmaxf(p0.y, p1.y), fmaxf(p0.z, p1.z));
        if (mode == 0u) {
            const int3 cell = gridFloor3(f3_mul(f3_add(bMin, bMax), 0.5f), u.invCellE);
            const uint32_t h = gridHash3(cell) & u.hashMask;
            const uint32_t pos = atomicAdd(&edgeCursor[h], 1u);
            if (pos < u.edgeEntryCap) {
                rec.p1Tag.w = __uint_as_float(gridCellTag(cell));
                edgeSorted[pos] = rec;
            }
        } else {
            const int3 cMin = gridFloor3Clamped(bMin, u.invCellE);
            const int3 cMax = gridFloor3Clamped(bMax, u.invCellE);
            for (int cz = cMin.z; cz <= cMax.z; ++cz)
                for (int cy = cMin.y; cy <= cMax.y; ++cy)
                    for (int cx = cMin.x; cx <= cMax.x; ++cx) {
                        const int3 cell = make_int3(cx, cy, cz);
                        const uint32_t h = gridHash3(cell) & u.hashMask;
                        const uint32_t pos = atomicAdd(&edgeCursor[h], 1u);
                        if (pos < u.edgeEntryCap) {
                            GridEdgeRec outRec = rec;
                            outRec.p1Tag.w = __uint_as_float(gridCellTag(cell));
                            edgeSorted[pos] = outRec;
                        }
                    }
        }
    }
}

template <bool RingMore>
static __device__ __forceinline__ void gridTestFaceCandidate(
    uint32_t vid, float3 pv, uint4 adj0, uint4 adj1,
    const GridFaceRec& rec,
    const uint32_t* __restrict__ faces, const uint4* __restrict__ adjTable,
    uint32_t bestId[4], float bestD2[4], float& worstD2
) {
    const float3 p0 = make_float3(rec.p0Id.x, rec.p0Id.y, rec.p0Id.z);
    const float3 p1 = make_float3(rec.p1Tag.x, rec.p1Tag.y, rec.p1Tag.z);
    const float3 p2 = make_float3(rec.p2Pad.x, rec.p2Pad.y, rec.p2Pad.z);
    const float dx = fmaxf(fmaxf(fminf(p0.x, fminf(p1.x, p2.x)) - pv.x, pv.x - fmaxf(p0.x, fmaxf(p1.x, p2.x))), 0.0f);
    const float dy = fmaxf(fmaxf(fminf(p0.y, fminf(p1.y, p2.y)) - pv.y, pv.y - fmaxf(p0.y, fmaxf(p1.y, p2.y))), 0.0f);
    const float dz = fmaxf(fmaxf(fminf(p0.z, fminf(p1.z, p2.z)) - pv.z, pv.z - fmaxf(p0.z, fmaxf(p1.z, p2.z))), 0.0f);
    if (dx * dx + dy * dy + dz * dz >= worstD2) return;

    const float d2 = gridTriangleDistSq(pv, p0, p1, p2);
    if (d2 >= worstD2) return;

    const uint32_t fid = __float_as_uint(rec.p0Id.w);
    const uint32_t fBase = fid * 3u;
    const uint32_t fa = __ldg(&faces[fBase + 0u]);
    const uint32_t fb = __ldg(&faces[fBase + 1u]);
    const uint32_t fc = __ldg(&faces[fBase + 2u]);
    if (fa == vid || fb == vid || fc == vid) return;

    if (d2 >= GRID_CREASE_R2) {
        if (gridIsInAdj8<RingMore>(fa, adj0, adj1, adjTable) || gridIsInAdj8<RingMore>(fb, adj0, adj1, adjTable) || gridIsInAdj8<RingMore>(fc, adj0, adj1, adjTable)) return;
    }
    gridTryInsertTopK(fid, d2, bestId, bestD2, worstD2);
}

template <bool RingMore>
static __device__ __forceinline__ void gridTestEdgeCandidate(
    uint32_t eid, uint32_t ea, uint32_t eb, float3 ea0, float3 ea1, float3 eMin, float3 eMax,
    uint4 adjA0, uint4 adjA1, uint4 adjB0, uint4 adjB1,
    const GridEdgeRec& rec,
    const uint32_t* __restrict__ edges, const uint4* __restrict__ adjTable,
    uint32_t bestId[4], float bestD2[4], float& worstD2
) {
    const uint32_t oe = __float_as_uint(rec.p0Id.w);
    if (oe <= eid) return;

    const float3 eb0 = make_float3(rec.p0Id.x, rec.p0Id.y, rec.p0Id.z);
    const float3 eb1 = make_float3(rec.p1Tag.x, rec.p1Tag.y, rec.p1Tag.z);
    const float dx = fmaxf(fmaxf(fminf(eb0.x, eb1.x) - eMax.x, eMin.x - fmaxf(eb0.x, eb1.x)), 0.0f);
    const float dy = fmaxf(fmaxf(fminf(eb0.y, eb1.y) - eMax.y, eMin.y - fmaxf(eb0.y, eb1.y)), 0.0f);
    const float dz = fmaxf(fmaxf(fminf(eb0.z, eb1.z) - eMax.z, eMin.z - fmaxf(eb0.z, eb1.z)), 0.0f);
    if (dx * dx + dy * dy + dz * dz >= worstD2) return;

    const float d2 = gridSegmentDistSq(ea0, ea1, eb0, eb1);
    if (d2 >= worstD2) return;

    const uint32_t oBase = oe * 2u;
    const uint32_t oa = __ldg(&edges[oBase + 0u]);
    const uint32_t ob = __ldg(&edges[oBase + 1u]);
    if (oa == ea || oa == eb || ob == ea || ob == eb) return;

    if (d2 >= GRID_CREASE_R2) {
        if (gridIsInAdj8<RingMore>(oa, adjA0, adjA1, adjTable) || gridIsInAdj8<RingMore>(ob, adjA0, adjA1, adjTable) ||
            gridIsInAdj8<RingMore>(oa, adjB0, adjB1, adjTable) || gridIsInAdj8<RingMore>(ob, adjB0, adjB1, adjTable)) return;
    }
    gridTryInsertTopK(oe, d2, bestId, bestD2, worstD2);
}

static __device__ __forceinline__ bool gridCellBoxPrunePoint(int3 cell, float cellSize, float pad, float3 pv, float worstD2) {
    const float cMinX = static_cast<float>(cell.x) * cellSize - pad;
    const float cMinY = static_cast<float>(cell.y) * cellSize - pad;
    const float cMinZ = static_cast<float>(cell.z) * cellSize - pad;
    const float cMaxX = static_cast<float>(cell.x + 1) * cellSize + pad;
    const float cMaxY = static_cast<float>(cell.y + 1) * cellSize + pad;
    const float cMaxZ = static_cast<float>(cell.z + 1) * cellSize + pad;
    const float dx = fmaxf(fmaxf(cMinX - pv.x, pv.x - cMaxX), 0.0f);
    const float dy = fmaxf(fmaxf(cMinY - pv.y, pv.y - cMaxY), 0.0f);
    const float dz = fmaxf(fmaxf(cMinZ - pv.z, pv.z - cMaxZ), 0.0f);
    return (dx * dx + dy * dy + dz * dz) >= worstD2;
}

static __device__ __forceinline__ bool gridCellBoxPruneBox(int3 cell, float cellSize, float pad, float3 eMin, float3 eMax, float worstD2) {
    const float cMinX = static_cast<float>(cell.x) * cellSize - pad;
    const float cMinY = static_cast<float>(cell.y) * cellSize - pad;
    const float cMinZ = static_cast<float>(cell.z) * cellSize - pad;
    const float cMaxX = static_cast<float>(cell.x + 1) * cellSize + pad;
    const float cMaxY = static_cast<float>(cell.y + 1) * cellSize + pad;
    const float cMaxZ = static_cast<float>(cell.z + 1) * cellSize + pad;
    const float dx = fmaxf(fmaxf(cMinX - eMax.x, eMin.x - cMaxX), 0.0f);
    const float dy = fmaxf(fmaxf(cMinY - eMax.y, eMin.y - cMaxY), 0.0f);
    const float dz = fmaxf(fmaxf(cMinZ - eMax.z, eMin.z - cMaxZ), 0.0f);
    return (dx * dx + dy * dy + dz * dz) >= worstD2;
}

template <bool RingMore>
__global__ void grid_query_both_kernel(
    GridHashCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    const uint32_t* __restrict__ edges,
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ faceCounts,
    const uint32_t* __restrict__ faceOffsets,
    const GridFaceRec* __restrict__ faceSorted,
    const uint32_t* __restrict__ edgeCounts,
    const uint32_t* __restrict__ edgeOffsets,
    const GridEdgeRec* __restrict__ edgeSorted,
    const uint32_t* __restrict__ overflowCnt,
    const GridFaceRec* __restrict__ faceOverflow,
    const GridEdgeRec* __restrict__ edgeOverflow,
    const uint32_t* __restrict__ vertOrder,
    const uint32_t* __restrict__ edgeOrder,
    uint4* __restrict__ prevVt,
    uint4* __restrict__ prevEe,
    uint32_t* __restrict__ counters,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1
) {
    const uint32_t vtTgCount = (u.vertexCount + 127u) / 128u;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid  = threadIdx.x;
    const uint32_t lane = lid & 31u;

    uint32_t emitCount = 0u;
    uint32_t bestId[4] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };

    if (tgId < vtTgCount) {
        const uint32_t qIdx = tgId * 128u + lid;
        const uint32_t vid = (qIdx < u.vertexCount) ? __ldg(&vertOrder[qIdx]) : INVALID_ID;
        if (vid != INVALID_ID) {
            const float3 pv = readV3(pos, vid);
            const uint4 adj0 = __ldg(&vertAdj8[vid * 2u + 0u]);
            const uint4 adj1 = __ldg(&vertAdj8[vid * 2u + 1u]);

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            float worstD2 = u.queryRadiusSq;

            // 1. Exact temporal Top-4 radius warm-start
            const uint4 pPrev = prevVt[vid];
            const uint32_t prevIds[4] = { pPrev.x, pPrev.y, pPrev.z, pPrev.w };
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t fid = prevIds[k];
                if (fid >= u.faceCount) continue;
                const uint32_t fBase = fid * 3u;
                const uint32_t fa = __ldg(&faces[fBase + 0u]);
                const uint32_t fb = __ldg(&faces[fBase + 1u]);
                const uint32_t fc = __ldg(&faces[fBase + 2u]);
                if (fa == vid || fb == vid || fc == vid) continue;
                const float d2 = gridTriangleDistSq(pv, readV3(pos, fa), readV3(pos, fb), readV3(pos, fc));
                if (d2 >= worstD2) continue;
                if (d2 >= GRID_CREASE_R2 && (gridIsInAdj8<RingMore>(fa, adj0, adj1, vertAdj8) || gridIsInAdj8<RingMore>(fb, adj0, adj1, vertAdj8) || gridIsInAdj8<RingMore>(fc, adj0, adj1, vertAdj8))) continue;
                gridTryInsertTopK(fid, d2, bestId, bestD2, worstD2);
            }

            // 2. Center-first flattened 27-bit __ffs walk (Aaltonen / Claybook style) + warm-started cell pruning
            const int3 c0 = gridFloor3(pv, u.invCellF);
            uint32_t activeMask = 0u;
            for (uint32_t bit = 0u; bit < 27u; ++bit) {
                const int3 off = GRID_OFF27[bit];
                const int3 cell = make_int3(c0.x + off.x, c0.y + off.y, c0.z + off.z);
                if (bit > 0u && gridCellBoxPrunePoint(cell, u.cellSizeF, u.maxHalfExtentF, pv, worstD2)) continue;
                const uint32_t h = gridHash3(cell) & u.hashMask;
                if (__ldg(&faceCounts[h]) > 0u) activeMask |= (1u << bit);
            }
            if (activeMask != 0u) {
                uint32_t idx = 0u, end = 0u, tag = 0u;
                while (activeMask != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(activeMask)) - 1);
                    const int3 off = GRID_OFF27[bit];
                    const int3 cell = make_int3(c0.x + off.x, c0.y + off.y, c0.z + off.z);
                    if (bit > 0u && gridCellBoxPrunePoint(cell, u.cellSizeF, u.maxHalfExtentF, pv, worstD2)) {
                        activeMask &= (activeMask - 1u);
                        continue;
                    }
                    const uint32_t h = gridHash3(cell) & u.hashMask;
                    idx = __ldg(&faceOffsets[h]);
                    end = min(idx + __ldg(&faceCounts[h]), u.faceEntryCap);
                    tag = gridCellTag(cell);
                    break;
                }
                while (activeMask != 0u) {
                    const GridFaceRec rec = faceSorted[idx];
                    if (__float_as_uint(rec.p1Tag.w) == tag) {
                        gridTestFaceCandidate<RingMore>(vid, pv, adj0, adj1, rec, faces, vertAdj8, bestId, bestD2, worstD2);
                    }
                    if (++idx >= end) {
                        activeMask &= (activeMask - 1u);
                        while (activeMask != 0u) {
                            const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(activeMask)) - 1);
                            const int3 off = GRID_OFF27[bit];
                            const int3 cell = make_int3(c0.x + off.x, c0.y + off.y, c0.z + off.z);
                            if (gridCellBoxPrunePoint(cell, u.cellSizeF, u.maxHalfExtentF, pv, worstD2)) {
                                activeMask &= (activeMask - 1u);
                                continue;
                            }
                            const uint32_t h = gridHash3(cell) & u.hashMask;
                            idx = __ldg(&faceOffsets[h]);
                            end = min(idx + __ldg(&faceCounts[h]), u.faceEntryCap);
                            tag = gridCellTag(cell);
                            break;
                        }
                    }
                }
            }
            const uint32_t ovF = min(overflowCnt[0], u.faceCount);
            for (uint32_t i = 0u; i < ovF; ++i) {
                gridTestFaceCandidate<RingMore>(vid, pv, adj0, adj1, faceOverflow[i], faces, vertAdj8, bestId, bestD2, worstD2);
            }
            prevVt[vid] = make_uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                if (bestId[i] != INVALID_ID) emitCount++;
            }
        }

        const uint32_t totalEmit = warpSum(emitCount);
        uint32_t groupBase = 0u;
        if (lane == 0u && totalEmit > 0u) groupBase = atomicAdd(&counters[0], totalEmit);
        groupBase = __shfl_sync(0xffffffffu, groupBase, 0);
        const uint32_t prefix = warpExclusivePrefixSum(emitCount, lane);
        if (emitCount > 0u) {
            const uint32_t slot = groupBase + prefix;
            uint32_t written = 0u;
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                const uint32_t fid = bestId[i];
                if (fid != INVALID_ID && slot + written < u.maxVtPairs) {
                    vtPairV[slot + written] = vid;
                    vtPairF[slot + written] = fid;
                    written++;
                }
            }
        }
    } else {
        const uint32_t qIdx = (tgId - vtTgCount) * 128u + lid;
        const uint32_t eid = (qIdx < u.edgeCount) ? __ldg(&edgeOrder[qIdx]) : INVALID_ID;
        if (eid != INVALID_ID) {
            const uint32_t eBase = eid * 2u;
            const uint32_t ea = __ldg(&edges[eBase + 0u]);
            const uint32_t eb = __ldg(&edges[eBase + 1u]);
            const float3 ea0 = readV3(pos, ea);
            const float3 ea1 = readV3(pos, eb);
            const float3 eMin = make_float3(fminf(ea0.x, ea1.x), fminf(ea0.y, ea1.y), fminf(ea0.z, ea1.z));
            const float3 eMax = make_float3(fmaxf(ea0.x, ea1.x), fmaxf(ea0.y, ea1.y), fmaxf(ea0.z, ea1.z));
            const float maxHE = 0.5f * fmaxf(eMax.x - eMin.x, fmaxf(eMax.y - eMin.y, eMax.z - eMin.z));

            const uint4 adjA0 = __ldg(&vertAdj8[ea * 2u + 0u]);
            const uint4 adjA1 = __ldg(&vertAdj8[ea * 2u + 1u]);
            const uint4 adjB0 = __ldg(&vertAdj8[eb * 2u + 0u]);
            const uint4 adjB1 = __ldg(&vertAdj8[eb * 2u + 1u]);

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            float worstD2 = u.queryRadiusSq;

            // 1. Exact temporal Top-4 radius warm-start
            const uint4 ePrev = prevEe[eid];
            const uint32_t prevIds[4] = { ePrev.x, ePrev.y, ePrev.z, ePrev.w };
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t oe = prevIds[k];
                if (oe <= eid || oe >= u.edgeCount) continue;
                const uint32_t oBase = oe * 2u;
                const uint32_t oa = __ldg(&edges[oBase + 0u]);
                const uint32_t ob = __ldg(&edges[oBase + 1u]);
                if (oa == ea || oa == eb || ob == ea || ob == eb) continue;
                const float d2 = gridSegmentDistSq(ea0, ea1, readV3(pos, oa), readV3(pos, ob));
                if (d2 >= worstD2) continue;
                if (d2 >= GRID_CREASE_R2 && (gridIsInAdj8<RingMore>(oa, adjA0, adjA1, vertAdj8) || gridIsInAdj8<RingMore>(ob, adjA0, adjA1, vertAdj8) ||
                                             gridIsInAdj8<RingMore>(oa, adjB0, adjB1, vertAdj8) || gridIsInAdj8<RingMore>(ob, adjB0, adjB1, vertAdj8))) continue;
                gridTryInsertTopK(oe, d2, bestId, bestD2, worstD2);
            }

            // 2. Center-first flattened 27-bit __ffs walk + warm-started cell pruning
            if (maxHE <= u.maxHalfExtentE) {
                const int3 c0 = gridFloor3(f3_mul(f3_add(eMin, eMax), 0.5f), u.invCellE);
                uint32_t activeMask = 0u;
                for (uint32_t bit = 0u; bit < 27u; ++bit) {
                    const int3 off = GRID_OFF27[bit];
                    const int3 cell = make_int3(c0.x + off.x, c0.y + off.y, c0.z + off.z);
                    if (bit > 0u && gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) continue;
                    const uint32_t h = gridHash3(cell) & u.hashMask;
                    if (__ldg(&edgeCounts[h]) > 0u) activeMask |= (1u << bit);
                }
                if (activeMask != 0u) {
                    uint32_t idx = 0u, end = 0u, tag = 0u;
                    while (activeMask != 0u) {
                        const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(activeMask)) - 1);
                        const int3 off = GRID_OFF27[bit];
                        const int3 cell = make_int3(c0.x + off.x, c0.y + off.y, c0.z + off.z);
                        if (bit > 0u && gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) {
                            activeMask &= (activeMask - 1u);
                            continue;
                        }
                        const uint32_t h = gridHash3(cell) & u.hashMask;
                        idx = __ldg(&edgeOffsets[h]);
                        end = min(idx + __ldg(&edgeCounts[h]), u.edgeEntryCap);
                        tag = gridCellTag(cell);
                        break;
                    }
                    while (activeMask != 0u) {
                        const GridEdgeRec rec = edgeSorted[idx];
                        if (__float_as_uint(rec.p1Tag.w) == tag) {
                            gridTestEdgeCandidate<RingMore>(eid, ea, eb, ea0, ea1, eMin, eMax,
                                                  adjA0, adjA1, adjB0, adjB1,
                                                  rec, edges, vertAdj8, bestId, bestD2, worstD2);
                        }
                        if (++idx >= end) {
                            activeMask &= (activeMask - 1u);
                            while (activeMask != 0u) {
                                const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(activeMask)) - 1);
                                const int3 off = GRID_OFF27[bit];
                                const int3 cell = make_int3(c0.x + off.x, c0.y + off.y, c0.z + off.z);
                                if (gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) {
                                    activeMask &= (activeMask - 1u);
                                    continue;
                                }
                                const uint32_t h = gridHash3(cell) & u.hashMask;
                                idx = __ldg(&edgeOffsets[h]);
                                end = min(idx + __ldg(&edgeCounts[h]), u.edgeEntryCap);
                                tag = gridCellTag(cell);
                                break;
                            }
                        }
                    }
                }
            } else {
                const float pad = sqrtf(worstD2) + u.maxHalfExtentE;
                const int3 qMin = gridFloor3Clamped(make_float3(eMin.x - pad, eMin.y - pad, eMin.z - pad), u.invCellE);
                const int3 qMax = gridFloor3Clamped(make_float3(eMax.x + pad, eMax.y + pad, eMax.z + pad), u.invCellE);
                if (qMax.x - qMin.x < 6 && qMax.y - qMin.y < 6 && qMax.z - qMin.z < 6) {
                    for (int cz = qMin.z; cz <= qMax.z; ++cz)
                        for (int cy = qMin.y; cy <= qMax.y; ++cy)
                            for (int cx = qMin.x; cx <= qMax.x; ++cx) {
                                const int3 cell = make_int3(cx, cy, cz);
                                if (gridCellBoxPruneBox(cell, u.cellSizeE, u.maxHalfExtentE, eMin, eMax, worstD2)) continue;
                                const uint32_t h = gridHash3(cell) & u.hashMask;
                                const uint32_t count = __ldg(&edgeCounts[h]);
                                if (count == 0u) continue;
                                const uint32_t start = __ldg(&edgeOffsets[h]);
                                const uint32_t end = min(start + count, u.edgeEntryCap);
                                const uint32_t tag = gridCellTag(cell);
                                for (uint32_t idx = start; idx < end; ++idx) {
                                    const GridEdgeRec rec = edgeSorted[idx];
                                    if (__float_as_uint(rec.p1Tag.w) != tag) continue;
                                    gridTestEdgeCandidate<RingMore>(eid, ea, eb, ea0, ea1, eMin, eMax,
                                                          adjA0, adjA1, adjB0, adjB1,
                                                          rec, edges, vertAdj8, bestId, bestD2, worstD2);
                                }
                            }
                } else {
                    for (uint32_t oe = eid + 1u; oe < u.edgeCount; ++oe) {
                        const uint32_t oBase = oe * 2u;
                        const uint32_t oa = __ldg(&edges[oBase + 0u]);
                        const uint32_t ob = __ldg(&edges[oBase + 1u]);
                        if (oa == ea || oa == eb || ob == ea || ob == eb) continue;
                        const float d2 = gridSegmentDistSq(ea0, ea1, readV3(pos, oa), readV3(pos, ob));
                        if (d2 >= worstD2) continue;
                        if (d2 >= GRID_CREASE_R2 && (gridIsInAdj8<RingMore>(oa, adjA0, adjA1, vertAdj8) || gridIsInAdj8<RingMore>(ob, adjA0, adjA1, vertAdj8) ||
                                                     gridIsInAdj8<RingMore>(oa, adjB0, adjB1, vertAdj8) || gridIsInAdj8<RingMore>(ob, adjB0, adjB1, vertAdj8))) continue;
                        gridTryInsertTopK(oe, d2, bestId, bestD2, worstD2);
                    }
                }
            }
            const uint32_t ovE = min(overflowCnt[1], u.edgeCount);
            for (uint32_t i = 0u; i < ovE; ++i) {
                gridTestEdgeCandidate<RingMore>(eid, ea, eb, ea0, ea1, eMin, eMax,
                                      adjA0, adjA1, adjB0, adjB1,
                                      edgeOverflow[i], edges, vertAdj8, bestId, bestD2, worstD2);
            }
            prevEe[eid] = make_uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                if (bestId[i] != INVALID_ID) emitCount++;
            }
        }

        const uint32_t totalEmit = warpSum(emitCount);
        uint32_t groupBase = 0u;
        if (lane == 0u && totalEmit > 0u) groupBase = atomicAdd(&counters[1], totalEmit);
        groupBase = __shfl_sync(0xffffffffu, groupBase, 0);
        const uint32_t prefix = warpExclusivePrefixSum(emitCount, lane);
        if (emitCount > 0u) {
            const uint32_t slot = groupBase + prefix;
            uint32_t written = 0u;
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                const uint32_t oe = bestId[i];
                if (oe != INVALID_ID && slot + written < u.maxEePairs) {
                    eePair0[slot + written] = eid;
                    eePair1[slot + written] = oe;
                    written++;
                }
            }
        }
    }
}

cudaError_t launchGridHash(
    const GridHashCudaParams& u,
    const float* d_pos,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint4* d_vertAdj8,
    bool ringMore,
    GridFaceRec* d_faceBoxes,
    GridEdgeRec* d_edgeBoxes,
    uint32_t* d_faceCounts,
    uint32_t* d_edgeCounts,
    uint32_t* d_faceOffsets,
    uint32_t* d_edgeOffsets,
    uint32_t* d_faceCursor,
    uint32_t* d_edgeCursor,
    uint32_t* d_faceBlockSums,
    uint32_t* d_edgeBlockSums,
    GridFaceRec* d_faceSorted,
    GridEdgeRec* d_edgeSorted,
    uint32_t* d_overflowCnt,
    GridFaceRec* d_faceOverflow,
    GridEdgeRec* d_edgeOverflow,
    const uint32_t* d_vertOrder,
    const uint32_t* d_edgeOrder,
    uint4* d_prevVt,
    uint4* d_prevEe,
    uint32_t* d_counters,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    cudaStream_t stream
) {
    const uint32_t clearBlocks = (u.hashBuckets + 255u) / 256u;
    grid_clear_kernel<<<clearBlocks, 256u, 0, stream>>>(
        u, d_faceCounts, d_edgeCounts, d_counters, d_overflowCnt
    );

    const uint32_t primBlocks = max(1u, (u.faceCount + u.edgeCount + 255u) / 256u);
    grid_count_prims_kernel<<<primBlocks, 256u, 0, stream>>>(
        u, d_pos, d_faces, d_edges, d_faceBoxes, d_edgeBoxes,
        d_faceCounts, d_edgeCounts, d_overflowCnt, d_faceOverflow, d_edgeOverflow
    );

    grid_scan_blocks_kernel<<<u.numBlocks * 2u, 256u, 0, stream>>>(
        u, d_faceCounts, d_edgeCounts, d_faceOffsets, d_edgeOffsets,
        d_faceBlockSums, d_edgeBlockSums
    );

    grid_scan_block_sums_kernel<<<2u, 256u, 0, stream>>>(
        u, d_faceBlockSums, d_edgeBlockSums
    );

    grid_add_and_init_cursor_kernel<<<u.numBlocks, 256u, 0, stream>>>(
        u, d_faceOffsets, d_edgeOffsets, d_faceBlockSums, d_edgeBlockSums,
        d_faceCursor, d_edgeCursor
    );

    grid_scatter_prims_kernel<<<primBlocks, 256u, 0, stream>>>(
        u, d_faceBoxes, d_edgeBoxes, d_faceCursor, d_edgeCursor,
        d_faceSorted, d_edgeSorted
    );

    const uint32_t vtTgCount = (u.vertexCount + 127u) / 128u;
    const uint32_t eeTgCount = (u.edgeCount + 127u) / 128u;
    (ringMore ? grid_query_both_kernel<true> : grid_query_both_kernel<false>)<<<vtTgCount + eeTgCount, 128u, 0, stream>>>(
        u, d_pos, d_faces, d_edges, d_vertAdj8,
        d_faceCounts, d_faceOffsets, d_faceSorted,
        d_edgeCounts, d_edgeOffsets, d_edgeSorted,
        d_overflowCnt, d_faceOverflow, d_edgeOverflow,
        d_vertOrder, d_edgeOrder, d_prevVt, d_prevEe,
        d_counters, d_vtV, d_vtF, d_ee0, d_ee1
    );

    return cudaGetLastError();
}

} // namespace fcd
