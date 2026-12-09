#include "fcd_internal.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace fcd {

static constexpr uint32_t GRID_CAND_K    = 4u;
static constexpr float    GRID_CREASE_R2 = 0.0024f * 0.0024f;

static __device__ __forceinline__ uint32_t gridHash3(int3 c) {
    return (static_cast<uint32_t>(c.x) * 73856093u) ^
           (static_cast<uint32_t>(c.y) * 19349663u) ^
           (static_cast<uint32_t>(c.z) * 83492791u);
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
    // Shared scale-relative form: an absolute parallel threshold on `a*e - b*b` treats every
    // pair of sub-centimetre edges as parallel and returns the wrong closest points.
    const float3 d1 = f3_sub(q1, p1);
    const float3 d2 = f3_sub(q2, p2);
    const float a = f3_dot(d1, d1);
    const float e = f3_dot(d2, d2);
    return fcd_edge_dist_sq_st(p1, d1, a, (a > 1e-12f) ? 1.0f / a : 0.0f,
                               p2, d2, e, (e > 1e-12f) ? 1.0f / e : 0.0f);
}

static __device__ __forceinline__ bool gridIsInAdj8(uint32_t vid, uint4 adj0, uint4 adj1) {
    return adj0.x == vid || adj0.y == vid || adj0.z == vid || adj0.w == vid ||
           adj1.x == vid || adj1.y == vid || adj1.z == vid || adj1.w == vid;
}

static __device__ __forceinline__ void gridTryInsertTopK(
    uint32_t candId, float d2, uint32_t bestId[4], float bestD2[4]
) {
    for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
        if (bestId[i] == candId) {
            if (d2 < bestD2[i]) bestD2[i] = d2;
            return;
        }
    }
    uint32_t worstIdx = 0u;
    float worstD2 = bestD2[0];
    for (uint32_t i = 1u; i < GRID_CAND_K; ++i) {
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

__global__ void grid_clear_kernel(
    GridHashCudaParams u,
    uint32_t* __restrict__ faceCounts,
    uint32_t* __restrict__ edgeCounts,
    uint32_t* __restrict__ counters
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < u.hashBuckets) {
        faceCounts[tid] = 0u;
        edgeCounts[tid] = 0u;
    }
    if (tid == 0u) {
        counters[0] = 0u;
        counters[1] = 0u;
    }
}

__global__ void grid_count_prims_kernel(
    GridHashCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    const uint32_t* __restrict__ edges,
    uint32_t* __restrict__ faceHash,
    uint32_t* __restrict__ edgeHash,
    uint32_t* __restrict__ faceCounts,
    uint32_t* __restrict__ edgeCounts
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < u.faceCount) {
        const uint32_t o = tid * 3u;
        const float3 p0 = readV3(pos, faces[o + 0u]);
        const float3 p1 = readV3(pos, faces[o + 1u]);
        const float3 p2 = readV3(pos, faces[o + 2u]);
        const float3 c = f3_mul(f3_add(f3_add(p0, p1), p2), 1.0f / 3.0f);
        const int3 cell = make_int3(
            static_cast<int>(floorf(c.x * u.invCellF)),
            static_cast<int>(floorf(c.y * u.invCellF)),
            static_cast<int>(floorf(c.z * u.invCellF))
        );
        const uint32_t h = gridHash3(cell) & u.hashMask;
        faceHash[tid] = h;
        atomicAdd(&faceCounts[h], 1u);
    } else if (tid < u.faceCount + u.edgeCount) {
        const uint32_t eid = tid - u.faceCount;
        const uint32_t o = eid * 2u;
        const float3 p0 = readV3(pos, edges[o + 0u]);
        const float3 p1 = readV3(pos, edges[o + 1u]);
        const float3 mid = f3_mul(f3_add(p0, p1), 0.5f);
        const int3 cell = make_int3(
            static_cast<int>(floorf(mid.x * u.invCellE)),
            static_cast<int>(floorf(mid.y * u.invCellE)),
            static_cast<int>(floorf(mid.z * u.invCellE))
        );
        const uint32_t h = gridHash3(cell) & u.hashMask;
        edgeHash[eid] = h;
        atomicAdd(&edgeCounts[h], 1u);
    }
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
    __shared__ uint32_t sData[256];
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const bool isEdge = (tgId >= u.numBlocks);
    const uint32_t b = isEdge ? (tgId - u.numBlocks) : tgId;
    const uint32_t idx = b * 256u + lid;
    const uint32_t val = isEdge ? edgeCounts[idx] : faceCounts[idx];

    sData[lid] = val;
    __syncthreads();

    for (uint32_t offset = 1u; offset < 256u; offset <<= 1u) {
        const uint32_t addVal = (lid >= offset) ? sData[lid - offset] : 0u;
        __syncthreads();
        sData[lid] += addVal;
        __syncthreads();
    }

    if (isEdge) {
        edgeOffsets[idx] = sData[lid] - val;
        if (lid == 255u) edgeBlockSums[b] = sData[255u];
    } else {
        faceOffsets[idx] = sData[lid] - val;
        if (lid == 255u) faceBlockSums[b] = sData[255u];
    }
}

__global__ void grid_scan_block_sums_kernel(
    GridHashCudaParams u,
    uint32_t* __restrict__ faceBlockSums,
    uint32_t* __restrict__ edgeBlockSums
) {
    __shared__ uint32_t sData[256];
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const bool isEdge = (tgId == 1u);
    const bool active = (lid < u.numBlocks);
    const uint32_t val = active ? (isEdge ? edgeBlockSums[lid] : faceBlockSums[lid]) : 0u;

    sData[lid] = val;
    __syncthreads();

    for (uint32_t offset = 1u; offset < 256u; offset <<= 1u) {
        const uint32_t addVal = (lid >= offset) ? sData[lid - offset] : 0u;
        __syncthreads();
        sData[lid] += addVal;
        __syncthreads();
    }

    if (active) {
        if (isEdge) {
            edgeBlockSums[lid] = sData[lid] - val;
        } else {
            faceBlockSums[lid] = sData[lid] - val;
        }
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
    const uint32_t* __restrict__ faceHash,
    const uint32_t* __restrict__ edgeHash,
    uint32_t* __restrict__ faceCursor,
    uint32_t* __restrict__ edgeCursor,
    uint32_t* __restrict__ faceSorted,
    uint32_t* __restrict__ edgeSorted
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < u.faceCount) {
        const uint32_t h = faceHash[tid];
        const uint32_t pos = atomicAdd(&faceCursor[h], 1u);
        faceSorted[pos] = tid;
    } else if (tid < u.faceCount + u.edgeCount) {
        const uint32_t eid = tid - u.faceCount;
        const uint32_t h = edgeHash[eid];
        const uint32_t pos = atomicAdd(&edgeCursor[h], 1u);
        edgeSorted[pos] = eid;
    }
}

__global__ void grid_query_both_kernel(
    GridHashCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    const uint32_t* __restrict__ edges,
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ faceCounts,
    const uint32_t* __restrict__ faceOffsets,
    const uint32_t* __restrict__ faceSorted,
    const uint32_t* __restrict__ edgeCounts,
    const uint32_t* __restrict__ edgeOffsets,
    const uint32_t* __restrict__ edgeSorted,
    uint32_t* __restrict__ counters,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1
) {
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t vtTgCount = (u.vertexCount + 127u) / 128u;
    uint32_t emitCount = 0u;
    uint32_t bestId[4] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };

    if (tgId < vtTgCount) {
        const uint32_t vid = tgId * 128u + lid;
        if (vid < u.vertexCount) {
            const float3 pv = readV3(pos, vid);
            const uint4 adj0 = vertAdj8[vid * 2u + 0u];
            const uint4 adj1 = vertAdj8[vid * 2u + 1u];

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            const int3 c0 = make_int3(
                static_cast<int>(floorf(pv.x * u.invCellF - 0.5f)),
                static_cast<int>(floorf(pv.y * u.invCellF - 0.5f)),
                static_cast<int>(floorf(pv.z * u.invCellF - 0.5f))
            );

            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        const uint32_t h = gridHash3(make_int3(c0.x + dx, c0.y + dy, c0.z + dz)) & u.hashMask;
                        const uint32_t start = faceOffsets[h];
                        const uint32_t count = faceCounts[h];
                        for (uint32_t i = 0u; i < count; ++i) {
                            const uint32_t fid = faceSorted[start + i];
                            const uint32_t fBase = fid * 3u;
                            const uint32_t fa = faces[fBase + 0u];
                            const uint32_t fb = faces[fBase + 1u];
                            const uint32_t fc = faces[fBase + 2u];
                            if (fa == vid || fb == vid || fc == vid) continue;

                            const float3 p0 = readV3(pos, fa);
                            const float3 p1 = readV3(pos, fb);
                            const float3 p2 = readV3(pos, fc);
                            const float d2 = gridTriangleDistSq(pv, p0, p1, p2);
                            if (d2 >= u.queryRadiusSq) continue;

                            const bool isAdj = gridIsInAdj8(fa, adj0, adj1) ||
                                               gridIsInAdj8(fb, adj0, adj1) ||
                                               gridIsInAdj8(fc, adj0, adj1);
                            if (isAdj && d2 >= GRID_CREASE_R2) continue;

                            gridTryInsertTopK(fid, d2, bestId, bestD2);
                        }
                    }
                }
            }
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                if (bestId[i] != INVALID_ID) ++emitCount;
            }
        }

        uint32_t slot = 0u;
        warpReserveSlots(emitCount, &counters[0], slot);
        if (emitCount > 0u) {
            uint32_t written = 0u;
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                const uint32_t fid = bestId[i];
                if (fid != INVALID_ID && slot + written < u.maxVtPairs) {
                    vtPairV[slot + written] = vid;
                    vtPairF[slot + written] = fid;
                    ++written;
                }
            }
        }
    } else {
        const uint32_t eid = (tgId - vtTgCount) * 128u + lid;
        if (eid < u.edgeCount) {
            const uint32_t eBase = eid * 2u;
            const uint32_t ea = edges[eBase + 0u];
            const uint32_t eb = edges[eBase + 1u];
            const float3 ea0 = readV3(pos, ea);
            const float3 ea1 = readV3(pos, eb);
            const float3 mid = f3_mul(f3_add(ea0, ea1), 0.5f);

            const uint4 adjA0 = vertAdj8[ea * 2u + 0u];
            const uint4 adjA1 = vertAdj8[ea * 2u + 1u];
            const uint4 adjB0 = vertAdj8[eb * 2u + 0u];
            const uint4 adjB1 = vertAdj8[eb * 2u + 1u];

            float bestD2[4] = { u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq, u.queryRadiusSq };
            const int3 c0 = make_int3(
                static_cast<int>(floorf(mid.x * u.invCellE - 0.5f)),
                static_cast<int>(floorf(mid.y * u.invCellE - 0.5f)),
                static_cast<int>(floorf(mid.z * u.invCellE - 0.5f))
            );

            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        const uint32_t h = gridHash3(make_int3(c0.x + dx, c0.y + dy, c0.z + dz)) & u.hashMask;
                        const uint32_t start = edgeOffsets[h];
                        const uint32_t count = edgeCounts[h];
                        for (uint32_t i = 0u; i < count; ++i) {
                            const uint32_t oe = edgeSorted[start + i];
                            if (oe <= eid) continue;
                            const uint32_t oBase = oe * 2u;
                            const uint32_t oa = edges[oBase + 0u];
                            const uint32_t ob = edges[oBase + 1u];
                            if (oa == ea || oa == eb || ob == ea || ob == eb) continue;

                            const float3 eb0 = readV3(pos, oa);
                            const float3 eb1 = readV3(pos, ob);
                            const float d2 = gridSegmentDistSq(ea0, ea1, eb0, eb1);
                            if (d2 >= u.queryRadiusSq) continue;

                            const bool isAdj = gridIsInAdj8(oa, adjA0, adjA1) || gridIsInAdj8(ob, adjA0, adjA1) ||
                                               gridIsInAdj8(oa, adjB0, adjB1) || gridIsInAdj8(ob, adjB0, adjB1);
                            if (isAdj && d2 >= GRID_CREASE_R2) continue;

                            gridTryInsertTopK(oe, d2, bestId, bestD2);
                        }
                    }
                }
            }
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                if (bestId[i] != INVALID_ID) ++emitCount;
            }
        }

        uint32_t slot = 0u;
        warpReserveSlots(emitCount, &counters[1], slot);
        if (emitCount > 0u) {
            uint32_t written = 0u;
            for (uint32_t i = 0u; i < GRID_CAND_K; ++i) {
                const uint32_t oe = bestId[i];
                if (oe != INVALID_ID && slot + written < u.maxEePairs) {
                    eePair0[slot + written] = eid;
                    eePair1[slot + written] = oe;
                    ++written;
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
    uint32_t* d_faceHash,
    uint32_t* d_edgeHash,
    uint32_t* d_faceCounts,
    uint32_t* d_edgeCounts,
    uint32_t* d_faceOffsets,
    uint32_t* d_edgeOffsets,
    uint32_t* d_faceCursor,
    uint32_t* d_edgeCursor,
    uint32_t* d_faceBlockSums,
    uint32_t* d_edgeBlockSums,
    uint32_t* d_faceSorted,
    uint32_t* d_edgeSorted,
    uint32_t* d_counters,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    cudaStream_t stream
) {
    const uint32_t clearBlocks = (u.hashBuckets + 255u) / 256u;
    grid_clear_kernel<<<clearBlocks, 256, 0, stream>>>(u, d_faceCounts, d_edgeCounts, d_counters);

    const uint32_t primTotal = u.faceCount + u.edgeCount;
    const uint32_t primBlocks = (primTotal > 0u) ? ((primTotal + 255u) / 256u) : 1u;
    grid_count_prims_kernel<<<primBlocks, 256, 0, stream>>>(
        u, d_pos, d_faces, d_edges, d_faceHash, d_edgeHash, d_faceCounts, d_edgeCounts
    );

    grid_scan_blocks_kernel<<<u.numBlocks * 2u, 256, 0, stream>>>(
        u, d_faceCounts, d_edgeCounts, d_faceOffsets, d_edgeOffsets, d_faceBlockSums, d_edgeBlockSums
    );

    grid_scan_block_sums_kernel<<<2, 256, 0, stream>>>(u, d_faceBlockSums, d_edgeBlockSums);

    grid_add_and_init_cursor_kernel<<<u.numBlocks, 256, 0, stream>>>(
        u, d_faceOffsets, d_edgeOffsets, d_faceBlockSums, d_edgeBlockSums, d_faceCursor, d_edgeCursor
    );

    grid_scatter_prims_kernel<<<primBlocks, 256, 0, stream>>>(
        u, d_faceHash, d_edgeHash, d_faceCursor, d_edgeCursor, d_faceSorted, d_edgeSorted
    );

    const uint32_t vtTgCount = (u.vertexCount + 127u) / 128u;
    const uint32_t eeTgCount = (u.edgeCount + 127u) / 128u;
    const uint32_t qBlocks = vtTgCount + eeTgCount;
    if (qBlocks > 0u) {
        grid_query_both_kernel<<<qBlocks, 128, 0, stream>>>(
            u, d_pos, d_faces, d_edges, d_vertAdj8,
            d_faceCounts, d_faceOffsets, d_faceSorted,
            d_edgeCounts, d_edgeOffsets, d_edgeSorted,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1
        );
    }

    return cudaGetLastError();
}

} // namespace fcd
