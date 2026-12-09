#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "fcd_params.h"
#include "fcd_gpu_common.h"

namespace fcd {

static constexpr uint32_t INVALID_ID = FCD_INVALID_ID;
static constexpr uint32_t CAND_STRIDE = FCD_CAND_STRIDE;
static constexpr uint32_t CAND_K = FCD_CAND_K;
static constexpr uint32_t HASH_SLOTS_VT = FCD_HASH_SLOTS_VT;
static constexpr float LOCAL_CREASE_R2 = FCD_LOCAL_CREASE_R2;

using StCudaParams = FcdStParams;
using StFaceGeo = FcdStFaceGeo;
using StEdgeGeo = FcdStEdgeGeo;
using Bvh8CudaParams = FcdBvh8Params;
using Bvh8UpperParams = FcdBvh8UpperParams;

// Keep 16-byte alignment for vectorized 128-bit GPU scratch loads/stores (`LDG.E.128`).
struct alignas(16) BvhBounds : FcdBvhBounds {};
static_assert(sizeof(BvhBounds) == 32 && alignof(BvhBounds) == 16, "BvhBounds must be 32 bytes, 16-byte aligned");

struct alignas(16) Bvh8Node {
    __half2 minX[4];
    __half2 minY[4];
    __half2 minZ[4];
    __half2 maxX[4];
    __half2 maxY[4];
    __half2 maxZ[4];
};
static_assert(sizeof(Bvh8Node) == 96, "Bvh8Node must be 96 bytes");

// ---------- Device vector helpers (delegate to shared fcd_gpu_common.h) ----------
__device__ __forceinline__ float3 f3_add(float3 a, float3 b) { return FcdF3(a) + FcdF3(b); }
__device__ __forceinline__ float3 f3_sub(float3 a, float3 b) { return FcdF3(a) - FcdF3(b); }
__device__ __forceinline__ float3 f3_mul(float3 a, float s)  { return FcdF3(a) * s; }
__device__ __forceinline__ float3 f3_fma(float3 a, float s, float3 b) { return fcd_fma3(a, s, b); }
__device__ __forceinline__ float3 f3_min(float3 a, float3 b) { return fcd_min3(a, b); }
__device__ __forceinline__ float3 f3_max(float3 a, float3 b) { return fcd_max3(a, b); }
__device__ __forceinline__ float  f3_dot(float3 a, float3 b) { return fcd_dot(a, b); }
__device__ __forceinline__ float3 f3_cross(float3 a, float3 b) { return fcd_cross(a, b); }
__device__ __forceinline__ float  clamp01(float x) { return fcd_clamp01(x); }
__device__ __forceinline__ float3 readV3(const float* __restrict__ arr, uint32_t idx) {
    const uint32_t o = idx * 3u;
    return make_float3(__ldg(arr + o), __ldg(arr + o + 1u), __ldg(arr + o + 2u));
}

// True if any component is NaN or Inf. Apply it to loaded values: fast math may assume
// that computed values are finite.
__device__ __forceinline__ bool f3_non_finite(float3 a) {
    const uint32_t e = 0x7f800000u;
    return ((__float_as_uint(a.x) & e) == e) | ((__float_as_uint(a.y) & e) == e) |
           ((__float_as_uint(a.z) & e) == e);
}

// Warp-level prefix-sum compaction (requires full 32-lane warp arrival; blockDim.x must be a multiple of 32).
__device__ __forceinline__ void warpReserveSlots(
    uint32_t count,
    uint32_t* __restrict__ globalCounter,
    uint32_t& outBaseSlot
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t incl = count;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, offset);
        if (lane >= static_cast<uint32_t>(offset)) incl += n;
    }
    const uint32_t warpTotal = __shfl_sync(0xFFFFFFFFu, incl, 31);
    const uint32_t excl = incl - count;
    uint32_t warpBase = 0u;
    if (warpTotal > 0u) {
        if (lane == 0u) {
            warpBase = atomicAdd(globalCounter, warpTotal);
        }
        warpBase = __shfl_sync(0xFFFFFFFFu, warpBase, 0);
    }
    outBaseSlot = warpBase + excl;
}

// ---------- Kernel launchers ----------
cudaError_t launchStKnn(
    const StCudaParams& params,
    bool cflCheck,
    bool forgetBuild,
    bool compactAdj,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    uint32_t* d_stLongState,
    uint32_t* d_stLongEdgeQueue,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint32_t* d_vertGraph8,
    const void* d_vertAdj8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    const uint32_t* d_vertFace2,
    uint32_t* d_faceHashCount,
    uint32_t* d_faceHashSlots,
    StFaceGeo* d_stFaceGeo,
    StEdgeGeo* d_stEdgeGeo,
    const uint32_t* d_vtCandIn,
    uint32_t* d_vtCandOut,
    const uint32_t* d_eeCandIn,
    uint32_t* d_eeCandOut,
    uint32_t* d_vtRevIn,
    uint32_t* d_vtRevOut,
    uint32_t* d_eeRevIn,
    uint32_t* d_eeRevOut,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    cudaStream_t stream
);

cudaError_t launchBvh8(
    const Bvh8CudaParams& faceU,
    const Bvh8CudaParams& edgeU,
    int bvhTopK,
    const float* d_pos,
    const float4* d_prevPos4,
    float4* d_pos4,
    float4* d_predPos4,
    uint32_t* d_fastFlag,
    const uint32_t* d_vertOrder,
    const uint4* d_faceVertsOrdered,
    const uint4* d_edgeVertsOrdered,
    const uint4* d_edgeChildMaxIDs,
    const uint4* d_vertAdj8,
    Bvh8Node* d_faceNodes,
    Bvh8Node* d_edgeNodes,
    BvhBounds* d_faceScratchA,
    BvhBounds* d_faceScratchB,
    BvhBounds* d_edgeScratchA,
    BvhBounds* d_edgeScratchB,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    uint32_t* d_prevVt,
    uint32_t* d_prevEe,
    uint2* d_sweptRanges,
    cudaStream_t stream
);

struct GridHashCudaParams {
    uint32_t vertexCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    uint32_t hashBuckets;
    uint32_t hashMask;
    uint32_t numBlocks;
    float    invCellF;
    float    invCellE;
    float    queryRadiusSq;
    uint32_t pad0;
};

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
);

} // namespace fcd
