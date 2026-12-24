#include "directed_vt.cuh"
#include "collision_mesh.hpp"
#include "fcd_core.h"
#include "fcd_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace fcd {

namespace {

static constexpr uint32_t DVT_INVALID_ID = FCD_INVALID_ID;
static constexpr float    DVT_FLT_MAX    = 3.402823466e+38f;
static constexpr float    DVT_HALF_MAX   = 65504.0f;

static constexpr uint32_t DVT_MS_SLOTS         = FCD_ST_KNN_SLOTS; // 4 or 8
static constexpr uint32_t DVT_MS_STRIDE4       = (DVT_MS_SLOTS == 8u) ? 2u : 1u;
static constexpr uint32_t DVT_MS_DISC_STRIDE   = 6u;
static constexpr uint32_t DVT_MS_VT_SG_PER_TG  = 2u;
static constexpr uint32_t DVT_MS_REUSE_TG_SIZE = 64u;
static constexpr uint32_t DVT_MS_CAND_CAP      = 64u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define DVT_HAS_HMNMX2 1
#else
#define DVT_HAS_HMNMX2 0
#endif

#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 11) || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7)) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define DVT_GRID_CONSTANT __grid_constant__
#else
#define DVT_GRID_CONSTANT
#endif

static inline bool dvtCudaOk(cudaError_t err) {
    return err == cudaSuccess;
}

struct DvtScopedDevice {
    int prevDevice = -1;
    bool switched = false;
    bool ok = false;

    explicit DvtScopedDevice(int targetDevice) {
        if (targetDevice < 0) return;
        if (cudaGetDevice(&prevDevice) != cudaSuccess) return;
        if (prevDevice == targetDevice) {
            ok = true;
            return;
        }
        if (cudaSetDevice(targetDevice) == cudaSuccess) {
            switched = true;
            ok = true;
        }
    }

    ~DvtScopedDevice() {
        if (switched && prevDevice >= 0) {
            if (cudaSetDevice(prevDevice) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    DvtScopedDevice(const DvtScopedDevice&) = delete;
    DvtScopedDevice& operator=(const DvtScopedDevice&) = delete;
};

template <typename T>
static T* dvtAllocDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16u, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

template <typename T>
static T* dvtAllocZeroDevice(size_t count) {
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
static T* dvtUploadDevice(const std::vector<T>& data) {
    T* ptr = dvtAllocDevice<T>(data.size());
    if (!ptr) return nullptr;
    if (!data.empty()) {
        if (cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            return nullptr;
        }
    }
    return ptr;
}

// ============================================================================
// Shared device FP16 & warp helpers
// ============================================================================
__device__ __forceinline__ __half dvtHalfDown(float v, float o) {
    return __float2half_rd(fminf(fmaxf(__fsub_rd(v, o), -DVT_HALF_MAX), DVT_HALF_MAX));
}

__device__ __forceinline__ __half dvtHalfUp(float v, float o) {
    return __float2half_ru(fminf(fmaxf(__fsub_ru(v, o), -DVT_HALF_MAX), DVT_HALF_MAX));
}

__device__ __forceinline__ __half2 dvtHalfDown2(float a, float b, float o) {
    return __halves2half2(dvtHalfDown(a, o), dvtHalfDown(b, o));
}

__device__ __forceinline__ __half2 dvtHalfUp2(float a, float b, float o) {
    return __halves2half2(dvtHalfUp(a, o), dvtHalfUp(b, o));
}

__device__ __forceinline__ __half dvtShflHalf(__half v, int srcLane) {
    const unsigned short u = __shfl_sync(0xFFFFFFFFu, __half_as_ushort(v), srcLane);
    return __ushort_as_half(u);
}

__device__ __forceinline__ float dvtWarpMinFloat(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float dvtWarpMaxFloat(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float3 dvtWarpMinFloat3(float3 v) {
    return make_float3(dvtWarpMinFloat(v.x), dvtWarpMinFloat(v.y), dvtWarpMinFloat(v.z));
}

__device__ __forceinline__ float3 dvtWarpMaxFloat3(float3 v) {
    return make_float3(dvtWarpMaxFloat(v.x), dvtWarpMaxFloat(v.y), dvtWarpMaxFloat(v.z));
}

__device__ __forceinline__ float3 dvtWorldOriginFromTarget(const float* __restrict__ targetWorld, uint32_t anchorV) {
    const float3 a = readV3(targetWorld, anchorV);
    return f3_non_finite(a) ? make_float3(0.0f, 0.0f, 0.0f) : a;
}

// ============================================================================
// PART 1: World-Batched Directed BVH8 (VT-Only, Shared Topology)
// ============================================================================
struct DvtBvh8Params {
    Bvh8CudaParams faceU;
    uint32_t targetVertexCount;
    uint32_t queryCount;
    uint32_t worldCount;
    uint32_t totalNodes;
    uint32_t scratchAStride;
    uint32_t scratchBStride;
    uint32_t anchorV;
};

__device__ __forceinline__ void dvtBvh8PackNodeRel(
    Bvh8Node& dst,
    const float3* sLo,
    const float3* sHi,
    uint32_t base,
    float3 origin,
    float3& outLo,
    float3& outHi
) {
    const float3 lo0 = sLo[base + 0u], hi0 = sHi[base + 0u];
    const float3 lo1 = sLo[base + 1u], hi1 = sHi[base + 1u];
    const float3 lo2 = sLo[base + 2u], hi2 = sHi[base + 2u];
    const float3 lo3 = sLo[base + 3u], hi3 = sHi[base + 3u];
    const float3 lo4 = sLo[base + 4u], hi4 = sHi[base + 4u];
    const float3 lo5 = sLo[base + 5u], hi5 = sHi[base + 5u];
    const float3 lo6 = sLo[base + 6u], hi6 = sHi[base + 6u];
    const float3 lo7 = sLo[base + 7u], hi7 = sHi[base + 7u];

    dst.minX[0] = dvtHalfDown2(lo0.x, lo1.x, origin.x);
    dst.minX[1] = dvtHalfDown2(lo2.x, lo3.x, origin.x);
    dst.minX[2] = dvtHalfDown2(lo4.x, lo5.x, origin.x);
    dst.minX[3] = dvtHalfDown2(lo6.x, lo7.x, origin.x);

    dst.minY[0] = dvtHalfDown2(lo0.y, lo1.y, origin.y);
    dst.minY[1] = dvtHalfDown2(lo2.y, lo3.y, origin.y);
    dst.minY[2] = dvtHalfDown2(lo4.y, lo5.y, origin.y);
    dst.minY[3] = dvtHalfDown2(lo6.y, lo7.y, origin.y);

    dst.minZ[0] = dvtHalfDown2(lo0.z, lo1.z, origin.z);
    dst.minZ[1] = dvtHalfDown2(lo2.z, lo3.z, origin.z);
    dst.minZ[2] = dvtHalfDown2(lo4.z, lo5.z, origin.z);
    dst.minZ[3] = dvtHalfDown2(lo6.z, lo7.z, origin.z);

    dst.maxX[0] = dvtHalfUp2(hi0.x, hi1.x, origin.x);
    dst.maxX[1] = dvtHalfUp2(hi2.x, hi3.x, origin.x);
    dst.maxX[2] = dvtHalfUp2(hi4.x, hi5.x, origin.x);
    dst.maxX[3] = dvtHalfUp2(hi6.x, hi7.x, origin.x);

    dst.maxY[0] = dvtHalfUp2(hi0.y, hi1.y, origin.y);
    dst.maxY[1] = dvtHalfUp2(hi2.y, hi3.y, origin.y);
    dst.maxY[2] = dvtHalfUp2(hi4.y, hi5.y, origin.y);
    dst.maxY[3] = dvtHalfUp2(hi6.y, hi7.y, origin.y);

    dst.maxZ[0] = dvtHalfUp2(hi0.z, hi1.z, origin.z);
    dst.maxZ[1] = dvtHalfUp2(hi2.z, hi3.z, origin.z);
    dst.maxZ[2] = dvtHalfUp2(hi4.z, hi5.z, origin.z);
    dst.maxZ[3] = dvtHalfUp2(hi6.z, hi7.z, origin.z);

    const float3 aLo = f3_min(f3_min(lo0, lo1), f3_min(lo2, lo3));
    const float3 bLo = f3_min(f3_min(lo4, lo5), f3_min(lo6, lo7));
    const float3 aHi = f3_max(f3_max(hi0, hi1), f3_max(hi2, hi3));
    const float3 bHi = f3_max(f3_max(hi4, hi5), f3_max(hi6, hi7));
    outLo = f3_min(aLo, bLo);
    outHi = f3_max(aHi, bHi);
}

// Kernel 1 (BVH8): Pack target pos4 and build L0 + L1 + L2 per world in world-local FP16 boxes.
__global__ void dvt_bvh8_refit_bottom_kernel(
    DVT_GRID_CONSTANT const DvtBvh8Params p,
    const float* __restrict__ targetXyz,
    const uint4* __restrict__ faceVertsOrdered,
    Bvh8Node* __restrict__ allFaceNodes,
    BvhBounds* __restrict__ allScratchOut,
    float4* __restrict__ allTargetPos4,
    float4* __restrict__ worldOrigins,
    uint32_t* __restrict__ pairCounts
) {
    const uint32_t w = blockIdx.y;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;

    if (pairCounts && w == 0u && tgId == 0u && lid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }

    const float* targetWorld = targetXyz + static_cast<size_t>(w) * p.targetVertexCount * 3u;
    const float3 origin = dvtWorldOriginFromTarget(targetWorld, p.anchorV);
    if (tgId == 0u && lid == 0u) {
        worldOrigins[w] = make_float4(origin.x, origin.y, origin.z, 0.0f);
    }

    const uint32_t faceTgCount = (p.faceU.primCount + 511u) / 512u;
    if (tgId >= faceTgCount) {
        const uint32_t v = (tgId - faceTgCount) * 512u + lid;
        if (v < p.targetVertexCount) {
            const float3 pos = readV3(targetWorld, v);
            allTargetPos4[static_cast<size_t>(w) * p.targetVertexCount + v] =
                make_float4(pos.x, pos.y, pos.z, 0.0f);
        }
        return;
    }

    __shared__ float3 sLo[512];
    __shared__ float3 sHi[512];
    __shared__ float3 l0Lo[64];
    __shared__ float3 l0Hi[64];
    __shared__ float3 l1Lo[8];
    __shared__ float3 l1Hi[8];

    const float3 emptyLo = make_float3(origin.x + DVT_HALF_MAX, origin.y + DVT_HALF_MAX, origin.z + DVT_HALF_MAX);
    const float3 emptyHi = make_float3(origin.x - DVT_HALF_MAX, origin.y - DVT_HALF_MAX, origin.z - DVT_HALF_MAX);

    const uint32_t primIdx = tgId * 512u + lid;
    float3 lo = emptyLo;
    float3 hi = emptyHi;
    if (primIdx < p.faceU.primCount) {
        const uint4 fv = __ldg(faceVertsOrdered + primIdx);
        const float3 a = readV3(targetWorld, fv.x);
        const float3 b = readV3(targetWorld, fv.y);
        const float3 c = readV3(targetWorld, fv.z);
        if (!f3_non_finite(a) && !f3_non_finite(b) && !f3_non_finite(c)) {
            lo = f3_min(a, f3_min(b, c));
            hi = f3_max(a, f3_max(b, c));
        }
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    __syncthreads();

    Bvh8Node* nodes = allFaceNodes + static_cast<size_t>(w) * p.totalNodes;

    if (lid < 64u) {
        const uint32_t n0 = tgId * 64u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n0 < p.faceU.levelCount[0]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[0] + n0], sLo, sHi, lid * 8u, origin, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    __syncthreads();

    if (p.faceU.numLevels > 1u && lid < 8u) {
        const uint32_t n1 = tgId * 8u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n1 < p.faceU.levelCount[1]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[1] + n1], l0Lo, l0Hi, lid * 8u, origin, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    __syncthreads();

    if (p.faceU.numLevels > 2u && lid == 0u) {
        if (tgId < p.faceU.levelCount[2]) {
            float3 rLo, rHi;
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[2] + tgId], l1Lo, l1Hi, 0u, origin, rLo, rHi);
            BvhBounds* scratch = allScratchOut + static_cast<size_t>(w) * p.scratchAStride;
            scratch[tgId].loX = rLo.x; scratch[tgId].loY = rLo.y; scratch[tgId].loZ = rLo.z;
            scratch[tgId].hiX = rHi.x; scratch[tgId].hiY = rHi.y; scratch[tgId].hiZ = rHi.z;
        }
    }
}

// Kernel 2 (BVH8): Upper-level refit (3 levels per launch) across all worlds simultaneously.
__global__ void dvt_bvh8_refit_upper_kernel(
    DVT_GRID_CONSTANT const DvtBvh8Params p,
    uint32_t startLevel,
    uint32_t inCount,
    uint32_t inStride,
    uint32_t outStride,
    const BvhBounds* __restrict__ allScratchIn,
    Bvh8Node* __restrict__ allFaceNodes,
    BvhBounds* __restrict__ allScratchOut,
    const float4* __restrict__ worldOrigins
) {
    const uint32_t w = blockIdx.y;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;

    const float4 o4 = __ldg(worldOrigins + w);
    const float3 origin = make_float3(o4.x, o4.y, o4.z);
    const float3 emptyLo = make_float3(origin.x + DVT_HALF_MAX, origin.y + DVT_HALF_MAX, origin.z + DVT_HALF_MAX);
    const float3 emptyHi = make_float3(origin.x - DVT_HALF_MAX, origin.y - DVT_HALF_MAX, origin.z - DVT_HALF_MAX);

    __shared__ float3 sLo[512];
    __shared__ float3 sHi[512];
    __shared__ float3 l0Lo[64];
    __shared__ float3 l0Hi[64];
    __shared__ float3 l1Lo[8];
    __shared__ float3 l1Hi[8];

    const BvhBounds* scratchIn = allScratchIn + static_cast<size_t>(w) * inStride;
    Bvh8Node* nodes = allFaceNodes + static_cast<size_t>(w) * p.totalNodes;

    const uint32_t idx = tgId * 512u + lid;
    float3 lo = emptyLo;
    float3 hi = emptyHi;
    if (idx < inCount) {
        const BvhBounds b = scratchIn[idx];
        lo = make_float3(b.loX, b.loY, b.loZ);
        hi = make_float3(b.hiX, b.hiY, b.hiZ);
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    __syncthreads();

    const uint32_t lvl0 = startLevel;
    if (lvl0 < p.faceU.numLevels && lid < 64u) {
        const uint32_t n0 = tgId * 64u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n0 < p.faceU.levelCount[lvl0]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[lvl0] + n0], sLo, sHi, lid * 8u, origin, uLo, uHi);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    __syncthreads();

    const uint32_t lvl1 = lvl0 + 1u;
    if (lvl1 < p.faceU.numLevels && lid < 8u) {
        const uint32_t n1 = tgId * 8u + lid;
        float3 uLo = emptyLo;
        float3 uHi = emptyHi;
        if (n1 < p.faceU.levelCount[lvl1]) {
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[lvl1] + n1], l0Lo, l0Hi, lid * 8u, origin, uLo, uHi);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    __syncthreads();

    const uint32_t lvl2 = lvl0 + 2u;
    if (lvl2 < p.faceU.numLevels && lid == 0u) {
        if (tgId < p.faceU.levelCount[lvl2]) {
            float3 rLo, rHi;
            dvtBvh8PackNodeRel(nodes[p.faceU.levelOffset[lvl2] + tgId], l1Lo, l1Hi, 0u, origin, rLo, rHi);
            BvhBounds* scratchOut = allScratchOut + static_cast<size_t>(w) * outStride;
            scratchOut[tgId].loX = rLo.x; scratchOut[tgId].loY = rLo.y; scratchOut[tgId].loZ = rLo.z;
            scratchOut[tgId].hiX = rHi.x; scratchOut[tgId].hiY = rHi.y; scratchOut[tgId].hiZ = rHi.z;
        }
    }
}

__device__ __forceinline__ uint32_t dvtBvh8TestChildrenBox(
    const Bvh8Node* __restrict__ nd,
    __half2 loX, __half2 loY, __half2 loZ,
    __half2 hiX, __half2 hiY, __half2 hiZ
) {
    const __half zeroH = __float2half_rn(0.0f);
    uint32_t mask = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2 ok = __hmul2(__hle2(__ldg(&nd->minX[i]), hiX), __hge2(__ldg(&nd->maxX[i]), loX));
        ok = __hmul2(ok, __hmul2(__hle2(__ldg(&nd->minY[i]), hiY), __hge2(__ldg(&nd->maxY[i]), loY)));
        ok = __hmul2(ok, __hmul2(__hle2(__ldg(&nd->minZ[i]), hiZ), __hge2(__ldg(&nd->maxZ[i]), loZ)));
        if (__hgt(__low2half(ok), zeroH))  mask |= (1u << (i * 2));
        if (__hgt(__high2half(ok), zeroH)) mask |= (1u << (i * 2 + 1));
    }
    return mask;
}

__device__ __forceinline__ uint32_t dvtBvh8TestChildrenF32(
    const Bvh8Node* __restrict__ nd,
    float3 qRel,
    float r2T
) {
    uint32_t mask = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 mnX = __half22float2(__ldg(&nd->minX[i]));
        const float2 mxX = __half22float2(__ldg(&nd->maxX[i]));
        const float2 mnY = __half22float2(__ldg(&nd->minY[i]));
        const float2 mxY = __half22float2(__ldg(&nd->maxY[i]));
        const float2 mnZ = __half22float2(__ldg(&nd->minZ[i]));
        const float2 mxZ = __half22float2(__ldg(&nd->maxZ[i]));

        const float dx0 = fmaxf(fmaxf(mnX.x - qRel.x, qRel.x - mxX.x), 0.0f);
        const float dy0 = fmaxf(fmaxf(mnY.x - qRel.y, qRel.y - mxY.x), 0.0f);
        const float dz0 = fmaxf(fmaxf(mnZ.x - qRel.z, qRel.z - mxZ.x), 0.0f);
        if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 <= r2T) mask |= (1u << (i * 2));

        const float dx1 = fmaxf(fmaxf(mnX.y - qRel.x, qRel.x - mxX.y), 0.0f);
        const float dy1 = fmaxf(fmaxf(mnY.y - qRel.y, qRel.y - mxY.y), 0.0f);
        const float dz1 = fmaxf(fmaxf(mnZ.y - qRel.z, qRel.z - mxZ.y), 0.0f);
        if (dx1 * dx1 + dy1 * dy1 + dz1 * dz1 <= r2T) mask |= (1u << (i * 2 + 1));
    }
    return mask;
}

__device__ __forceinline__ void dvtBvh8SetQueryBox(
    float3 p, float3 origin, float radius,
    __half2& loX, __half2& loY, __half2& loZ,
    __half2& hiX, __half2& hiY, __half2& hiZ
) {
    const float rx = fabsf(p.x - origin.x), ry = fabsf(p.y - origin.y), rz = fabsf(p.z - origin.z);
    const float px = radius + fmaxf(fmaxf(rx, radius) * 1.0e-6f, 1.0e-12f);
    const float py = radius + fmaxf(fmaxf(ry, radius) * 1.0e-6f, 1.0e-12f);
    const float pz = radius + fmaxf(fmaxf(rz, radius) * 1.0e-6f, 1.0e-12f);
    loX = __half2half2(dvtHalfDown(p.x - px, origin.x));
    loY = __half2half2(dvtHalfDown(p.y - py, origin.y));
    loZ = __half2half2(dvtHalfDown(p.z - pz, origin.z));
    hiX = __half2half2(dvtHalfUp(p.x + px, origin.x));
    hiY = __half2half2(dvtHalfUp(p.y + py, origin.y));
    hiZ = __half2half2(dvtHalfUp(p.z + pz, origin.z));
}

__device__ __forceinline__ void dvtBvh8PopTrail(
    unsigned long long& trail, uint32_t& curLvl, uint32_t& curIdx
) {
    const uint32_t lsb = static_cast<uint32_t>(__ffsll(static_cast<long long>(trail)) - 1);
    const uint32_t lvl = lsb >> 3u;
    const uint32_t bit = lsb & 7u;
    trail ^= (1ull << lsb);
    curIdx = ((curIdx >> (3u * (lvl - curLvl))) & ~7u) | bit;
    curLvl = lvl;
}

template <int TOP_K>
__device__ __forceinline__ uint32_t dvtBvh8WorstIdx(const float* d, float& worst) {
    if constexpr (TOP_K == 4) {
        return fcd_bvh8_worst_idx_4(d, worst);
    } else {
        return fcd_bvh8_worst_idx_k(d, static_cast<uint32_t>(TOP_K), worst);
    }
}

// Kernel 3 (BVH8): Directed VT traversal across all worlds simultaneously (no EE, no self-queries).
template <int TOP_K, bool BOX_TEST>
__global__ void dvt_bvh8_query_kernel(
    DVT_GRID_CONSTANT const DvtBvh8Params p,
    const float* __restrict__ queryXyz,
    const uint8_t* __restrict__ activeQueries,
    const uint32_t* __restrict__ queryOrder,
    const uint32_t* __restrict__ queryGroupIds,
    const uint32_t* __restrict__ faceGroupIds,
    const uint32_t* __restrict__ groupsEnabled,
    const float4* __restrict__ allTargetPos4,
    const uint4* __restrict__ faceVertsOrdered,
    const Bvh8Node* __restrict__ allFaceNodes,
    const float4* __restrict__ worldOrigins,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairQ,
    uint32_t* __restrict__ vtPairF
) {
    const uint32_t w = blockIdx.y;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const bool inRange = (tid < p.queryCount);

    const uint32_t origQ = inRange ? __ldg(queryOrder + tid) : 0u;
    const uint32_t globalQ = w * p.queryCount + origQ;
    bool active = inRange;
    if (active && activeQueries && __ldg(activeQueries + globalQ) == 0u) {
        active = false;
    }

    const float* queryWorld = queryXyz + static_cast<size_t>(w) * p.queryCount * 3u;
    const float3 qPos = active ? readV3(queryWorld, origQ) : make_float3(0.0f, 0.0f, 0.0f);
    if (active && f3_non_finite(qPos)) {
        active = false;
    }
    const bool useGroups = (queryGroupIds != nullptr && faceGroupIds != nullptr &&
                            (groupsEnabled == nullptr || __ldg(groupsEnabled) != 0u));
    const uint32_t* __restrict__ activeFaceGroups = useGroups ? faceGroupIds : nullptr;
    const uint32_t myGroup = (active && useGroups) ? __ldg(queryGroupIds + origQ) : 0u;

    const float4 o4 = __ldg(worldOrigins + w);
    const float3 origin = make_float3(o4.x, o4.y, o4.z);
    const float3 qRel = f3_sub(qPos, origin);

    uint32_t topId[TOP_K];
    float topD2[TOP_K];
    uint32_t topCnt = 0u;
    uint32_t worstIdx = 0u;
    float r2 = p.faceU.queryRadiusSq;

    [[maybe_unused]] __half2 loX, loY, loZ, hiX, hiY, hiZ;
    [[maybe_unused]] float r2T = 0.0f;
    if (active) {
        if constexpr (BOX_TEST) {
            dvtBvh8SetQueryBox(qPos, origin, p.faceU.queryRadius, loX, loY, loZ, hiX, hiY, hiZ);
        } else {
            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
        }
    }

    const Bvh8Node* faceNodes = allFaceNodes + static_cast<size_t>(w) * p.totalNodes;
    const float4* targetPos4 = allTargetPos4 + static_cast<size_t>(w) * p.targetVertexCount;

    unsigned long long trail = 0ull;
    uint32_t curLvl = p.faceU.numLevels - 1u;
    uint32_t curIdx = 0u;
    bool hasNode = active;

    while (__any_sync(0xFFFFFFFFu, hasNode)) {
        while (__any_sync(0xFFFFFFFFu, hasNode && curLvl != 0u)) {
            if (hasNode && curLvl != 0u) {
                const uint32_t nodeIdx = p.faceU.levelOffset[curLvl] + curIdx;
                uint32_t mask;
                if constexpr (BOX_TEST) {
                    mask = dvtBvh8TestChildrenBox(faceNodes + nodeIdx, loX, loY, loZ, hiX, hiY, hiZ);
                } else {
                    mask = dvtBvh8TestChildrenF32(faceNodes + nodeIdx, qRel, r2T);
                }
                const uint32_t cBase = curIdx << 3u;
                const uint32_t childCount = p.faceU.levelCount[curLvl - 1u];
                const uint32_t validChildren = (cBase < childCount) ? min(8u, childCount - cBase) : 0u;
                mask &= (1u << validChildren) - 1u;
                if (mask != 0u) {
                    const uint32_t nextLvl = curLvl - 1u;
                    const uint32_t firstC = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                    mask &= (mask - 1u);
                    if (mask != 0u) {
                        trail |= static_cast<unsigned long long>(mask) << (nextLvl * 8u);
                    }
                    curLvl = nextLvl;
                    curIdx = cBase + firstC;
                } else if (trail != 0ull) {
                    dvtBvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }
        if (hasNode) {
            const uint32_t nodeIdx = p.faceU.levelOffset[curLvl] + curIdx;
            uint32_t mask;
            if constexpr (BOX_TEST) {
                mask = dvtBvh8TestChildrenBox(faceNodes + nodeIdx, loX, loY, loZ, hiX, hiY, hiZ);
            } else {
                mask = dvtBvh8TestChildrenF32(faceNodes + nodeIdx, qRel, r2T);
            }
            const uint32_t pBase = curIdx << 3u;
            const uint32_t validSlots = (pBase < p.faceU.primCount) ? min(8u, p.faceU.primCount - pBase) : 0u;
            mask &= (1u << validSlots) - 1u;
            while (mask != 0u) {
                const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                mask &= (mask - 1u);
                const uint4 fv = __ldg(faceVertsOrdered + (pBase + c));
                if (activeFaceGroups && __ldg(activeFaceGroups + fv.w) == myGroup) continue;
                const float4 pa = __ldg(targetPos4 + fv.x);
                const float4 pb = __ldg(targetPos4 + fv.y);
                const float4 pc = __ldg(targetPos4 + fv.z);
                const float d2 = fcd_tri_dist_sq_bounded(
                    make_float3(pa.x, pa.y, pa.z),
                    make_float3(pb.x, pb.y, pb.z),
                    make_float3(pc.x, pc.y, pc.z),
                    qPos, r2
                );
                if (d2 < r2) {
                    if (topCnt < static_cast<uint32_t>(TOP_K)) {
                        topId[topCnt] = fv.w;
                        topD2[topCnt] = d2;
                        ++topCnt;
                        if (topCnt == static_cast<uint32_t>(TOP_K)) {
                            worstIdx = dvtBvh8WorstIdx<TOP_K>(topD2, r2);
                            if (r2 == 0.0f) {
                                trail = 0ull;
                                break;
                            }
                            if constexpr (BOX_TEST) {
                                dvtBvh8SetQueryBox(qPos, origin, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                            } else {
                                r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                            }
                        }
                    } else {
                        topId[worstIdx] = fv.w;
                        topD2[worstIdx] = d2;
                        worstIdx = dvtBvh8WorstIdx<TOP_K>(topD2, r2);
                        if (r2 == 0.0f) {
                            trail = 0ull;
                            break;
                        }
                        if constexpr (BOX_TEST) {
                            dvtBvh8SetQueryBox(qPos, origin, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                        } else {
                            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                        }
                    }
                }
            }
            if (trail != 0ull) {
                dvtBvh8PopTrail(trail, curLvl, curIdx);
            } else {
                hasNode = false;
            }
        }
    }

    uint32_t outBase = 0u;
    warpReserveSlots(topCnt, &pairCounts[0], outBase);
    const uint32_t faceBase = w * p.faceU.primCount;
    for (uint32_t k = 0u; k < topCnt; ++k) {
        const uint32_t slot = outBase + k;
        if (slot < p.faceU.maxPairs) {
            vtPairQ[slot] = globalQ;
            vtPairF[slot] = faceBase + topId[k];
        }
    }
}

// Kernel 3b (BVH8): Directed VT nearest-face (Top-1) traversal with immediate dynamic
// radius tightening on the first close hit and zero global atomics.
template <bool BOX_TEST>
__global__ void dvt_bvh8_query_nearest_kernel(
    DVT_GRID_CONSTANT const DvtBvh8Params p,
    const float* __restrict__ queryXyz,
    const uint8_t* __restrict__ activeQueries,
    const uint32_t* __restrict__ queryOrder,
    const uint32_t* __restrict__ queryGroupIds,
    const uint32_t* __restrict__ faceGroupIds,
    const uint32_t* __restrict__ groupsEnabled,
    const float4* __restrict__ allTargetPos4,
    const uint4* __restrict__ faceVertsOrdered,
    const Bvh8Node* __restrict__ allFaceNodes,
    const float4* __restrict__ worldOrigins,
    int32_t* __restrict__ nearestFace,
    float* __restrict__ nearestDist2
) {
    const uint32_t w = blockIdx.y;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const bool inRange = (tid < p.queryCount);

    const uint32_t origQ = inRange ? __ldg(queryOrder + tid) : 0u;
    const uint32_t globalQ = w * p.queryCount + origQ;
    bool active = inRange;
    if (active && activeQueries && __ldg(activeQueries + globalQ) == 0u) {
        active = false;
    }

    const float* queryWorld = queryXyz + static_cast<size_t>(w) * p.queryCount * 3u;
    const float3 qPos = active ? readV3(queryWorld, origQ) : make_float3(0.0f, 0.0f, 0.0f);
    if (active && f3_non_finite(qPos)) {
        active = false;
    }
    const bool useGroups = (queryGroupIds != nullptr && faceGroupIds != nullptr &&
                            (groupsEnabled == nullptr || __ldg(groupsEnabled) != 0u));
    const uint32_t* __restrict__ activeFaceGroups = useGroups ? faceGroupIds : nullptr;
    const uint32_t myGroup = (active && useGroups) ? __ldg(queryGroupIds + origQ) : 0u;

    const float4 o4 = __ldg(worldOrigins + w);
    const float3 origin = make_float3(o4.x, o4.y, o4.z);
    const float3 qRel = f3_sub(qPos, origin);

    int32_t bestF = -1;
    float r2 = p.faceU.queryRadiusSq;

    [[maybe_unused]] __half2 loX, loY, loZ, hiX, hiY, hiZ;
    [[maybe_unused]] float r2T = 0.0f;
    if (active) {
        if constexpr (BOX_TEST) {
            dvtBvh8SetQueryBox(qPos, origin, p.faceU.queryRadius, loX, loY, loZ, hiX, hiY, hiZ);
        } else {
            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
        }
    }

    const Bvh8Node* faceNodes = allFaceNodes + static_cast<size_t>(w) * p.totalNodes;
    const float4* targetPos4 = allTargetPos4 + static_cast<size_t>(w) * p.targetVertexCount;

    unsigned long long trail = 0ull;
    uint32_t curLvl = p.faceU.numLevels - 1u;
    uint32_t curIdx = 0u;
    bool hasNode = active;

    while (__any_sync(0xFFFFFFFFu, hasNode)) {
        while (__any_sync(0xFFFFFFFFu, hasNode && curLvl != 0u)) {
            if (hasNode && curLvl != 0u) {
                const uint32_t nodeIdx = p.faceU.levelOffset[curLvl] + curIdx;
                uint32_t mask;
                if constexpr (BOX_TEST) {
                    mask = dvtBvh8TestChildrenBox(faceNodes + nodeIdx, loX, loY, loZ, hiX, hiY, hiZ);
                } else {
                    mask = dvtBvh8TestChildrenF32(faceNodes + nodeIdx, qRel, r2T);
                }
                const uint32_t cBase = curIdx << 3u;
                const uint32_t childCount = p.faceU.levelCount[curLvl - 1u];
                const uint32_t validChildren = (cBase < childCount) ? min(8u, childCount - cBase) : 0u;
                mask &= (1u << validChildren) - 1u;
                if (mask != 0u) {
                    const uint32_t nextLvl = curLvl - 1u;
                    const uint32_t firstC = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                    mask &= (mask - 1u);
                    if (mask != 0u) {
                        trail |= static_cast<unsigned long long>(mask) << (nextLvl * 8u);
                    }
                    curLvl = nextLvl;
                    curIdx = cBase + firstC;
                } else if (trail != 0ull) {
                    dvtBvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }
        if (hasNode) {
            const uint32_t nodeIdx = p.faceU.levelOffset[curLvl] + curIdx;
            uint32_t mask;
            if constexpr (BOX_TEST) {
                mask = dvtBvh8TestChildrenBox(faceNodes + nodeIdx, loX, loY, loZ, hiX, hiY, hiZ);
            } else {
                mask = dvtBvh8TestChildrenF32(faceNodes + nodeIdx, qRel, r2T);
            }
            const uint32_t pBase = curIdx << 3u;
            const uint32_t validSlots = (pBase < p.faceU.primCount) ? min(8u, p.faceU.primCount - pBase) : 0u;
            mask &= (1u << validSlots) - 1u;
            while (mask != 0u) {
                const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                mask &= (mask - 1u);
                const uint4 fv = __ldg(faceVertsOrdered + (pBase + c));
                if (activeFaceGroups && __ldg(activeFaceGroups + fv.w) == myGroup) continue;
                const float4 pa = __ldg(targetPos4 + fv.x);
                const float4 pb = __ldg(targetPos4 + fv.y);
                const float4 pc = __ldg(targetPos4 + fv.z);
                const float d2 = fcd_tri_dist_sq_bounded(
                    make_float3(pa.x, pa.y, pa.z),
                    make_float3(pb.x, pb.y, pb.z),
                    make_float3(pc.x, pc.y, pc.z),
                    qPos, r2
                );
                if (d2 < r2) {
                    bestF = static_cast<int32_t>(fv.w);
                    r2 = d2;
                    if (r2 == 0.0f) {
                        trail = 0ull;
                        break;
                    }
                    if constexpr (BOX_TEST) {
                        dvtBvh8SetQueryBox(qPos, origin, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                    } else {
                        r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                    }
                }
            }
            if (trail != 0ull) {
                dvtBvh8PopTrail(trail, curLvl, curIdx);
            } else {
                hasNode = false;
            }
        }
    }

    if (inRange) {
        nearestFace[globalQ] = bestF;
        if (nearestDist2) {
            nearestDist2[globalQ] = (bestF >= 0) ? r2 : p.faceU.queryRadiusSq;
        }
    }
}

// ============================================================================
// PART 2: World-Batched Directed Meshlet-kNN (VT-Only, World-Local FP16, Per-World CFL)
// ============================================================================
struct alignas(16) DvtTriBox4 {
    __half2 minX[2], minY[2], minZ[2];
    __half2 maxX[2], maxY[2], maxZ[2];
};
static_assert(sizeof(DvtTriBox4) == 48, "DvtTriBox4 must be 48 bytes");

struct alignas(16) DvtBox32 {
    __half minX[32], minY[32], minZ[32];
    __half maxX[32], maxY[32], maxZ[32];
};
static_assert(sizeof(DvtBox32) == 384, "DvtBox32 must be 384 bytes");

struct alignas(32) DvtWorldState {
    uint32_t doDisc[2];
    uint32_t step;
    uint32_t sinceDisc;
    uint32_t lastRadiusSqBits;
    uint32_t originXBits;
    uint32_t originYBits;
    uint32_t originZBits;
};
static_assert(sizeof(DvtWorldState) == 32, "DvtWorldState must be 32 bytes");

struct DvtMeshletParams {
    uint32_t targetVertexCount;
    uint32_t faceCount;
    uint32_t queryCount;
    uint32_t worldCount;
    uint32_t meshletCount;
    uint32_t numBlk;
    uint32_t numSuperBlk;
    uint32_t queryClusterCount;
    uint32_t maxVtPairs;
    uint32_t stride;
    uint32_t anchorRv;
    float    queryRadiusSq;
    float    discRadiusSq;
    float    cflStepSq;
    float    cflCumSq;
};

struct DvtTopK {
    uint32_t id[DVT_MS_SLOTS];
    float    d2[DVT_MS_SLOTS];
    float    worst;
    uint32_t worstIdx;
};

__device__ __forceinline__ DvtTopK dvtTopInit(float r2) {
    DvtTopK t;
    t.worst = r2;
    t.worstIdx = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < DVT_MS_SLOTS; ++k) {
        t.id[k] = DVT_INVALID_ID;
        t.d2[k] = r2;
    }
    return t;
}

__device__ __forceinline__ bool dvtTopContains(const DvtTopK& t, uint32_t slot) {
    #pragma unroll
    for (uint32_t k = 0u; k < DVT_MS_SLOTS; ++k) {
        if (t.id[k] == slot) return true;
    }
    return false;
}

__device__ __forceinline__ void dvtTopInsert(DvtTopK& t, uint32_t slot, float d2) {
    if (d2 >= t.worst) return;
    t.id[t.worstIdx] = slot;
    t.d2[t.worstIdx] = d2;
    float w = t.d2[0];
    uint32_t wi = 0u;
    #pragma unroll
    for (uint32_t k = 1u; k < DVT_MS_SLOTS; ++k) {
        if (t.d2[k] > w) {
            w = t.d2[k];
            wi = k;
        }
    }
    t.worst = w;
    t.worstIdx = wi;
}

__device__ __forceinline__ void dvtTopPromoteBest(DvtTopK& t) {
    uint32_t bi = 0u;
    float bd = t.d2[0];
    #pragma unroll
    for (uint32_t k = 1u; k < DVT_MS_SLOTS; ++k) {
        if (t.d2[k] < bd) {
            bd = t.d2[k];
            bi = k;
        }
    }
    if (bi != 0u) {
        const uint32_t tmpId = t.id[0]; t.id[0] = t.id[bi]; t.id[bi] = tmpId;
        const float tmpD = t.d2[0]; t.d2[0] = t.d2[bi]; t.d2[bi] = tmpD;
    }
    // Re-locate worstIdx in case worst was at slot 0.
    float w = t.d2[0];
    uint32_t wi = 0u;
    #pragma unroll
    for (uint32_t k = 1u; k < DVT_MS_SLOTS; ++k) {
        if (t.d2[k] > w) {
            w = t.d2[k];
            wi = k;
        }
    }
    t.worst = w;
    t.worstIdx = wi;
}

__device__ __forceinline__ uint32_t dvtLane4(uint4 v, uint32_t k) {
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : ((k == 2u) ? v.z : v.w));
}

__device__ __forceinline__ void dvtStoreBox32(
    DvtBox32* __restrict__ boxes, uint32_t idx, float3 lo, float3 hi, float3 o
) {
    const uint32_t blk = idx >> 5u;
    const uint32_t sl = idx & 31u;
    const bool empty = (lo.x > hi.x) || (lo.y > hi.y) || (lo.z > hi.z);
    const __half emptyLo = __float2half_rd(DVT_HALF_MAX);
    const __half emptyHi = __float2half_ru(-DVT_HALF_MAX);
    boxes[blk].minX[sl] = empty ? emptyLo : dvtHalfDown(lo.x, o.x);
    boxes[blk].minY[sl] = empty ? emptyLo : dvtHalfDown(lo.y, o.y);
    boxes[blk].minZ[sl] = empty ? emptyLo : dvtHalfDown(lo.z, o.z);
    boxes[blk].maxX[sl] = empty ? emptyHi : dvtHalfUp(hi.x, o.x);
    boxes[blk].maxY[sl] = empty ? emptyHi : dvtHalfUp(hi.y, o.y);
    boxes[blk].maxZ[sl] = empty ? emptyHi : dvtHalfUp(hi.z, o.z);
}

__device__ __forceinline__ __half2 dvtGapHalf2(
    __half2 bLo, __half2 bHi, __half2 qLo, __half2 qHi, __half2 z2
) {
#if DVT_HAS_HMNMX2
    return __hmax2(__hmax2(__hsub2(bLo, qHi), __hsub2(qLo, bHi)), z2);
#else
    const __half2 g0 = __hsub2(bLo, qHi);
    const __half2 g1 = __hsub2(qLo, bHi);
    const __half2 m0 = __hmul2(g0, __hgt2(g0, z2));
    const __half2 m1 = __hmul2(g1, __hgt2(g1, z2));
    return __hadd2(m0, m1);
#endif
}

__device__ __forceinline__ __half dvtHalfBoxDistSq(
    __half bLoX, __half bLoY, __half bLoZ, __half bHiX, __half bHiY, __half bHiZ,
    __half qLoX, __half qLoY, __half qLoZ, __half qHiX, __half qHiY, __half qHiZ
) {
#if DVT_HAS_HMNMX2
    const __half z = __float2half_rn(0.0f);
    const __half gx = __hmax(__hmax(__hsub(bLoX, qHiX), __hsub(qLoX, bHiX)), z);
    const __half gy = __hmax(__hmax(__hsub(bLoY, qHiY), __hsub(qLoY, bHiY)), z);
    const __half gz = __hmax(__hmax(__hsub(bLoZ, qHiZ), __hsub(qLoZ, bHiZ)), z);
    return __hfma(gx, gx, __hfma(gy, gy, __hmul(gz, gz)));
#else
    const __half2 z2 = __float2half2_rn(0.0f);
    const __half2 gxy = dvtGapHalf2(__halves2half2(bLoX, bLoY), __halves2half2(bHiX, bHiY),
                                    __halves2half2(qLoX, qLoY), __halves2half2(qHiX, qHiY), z2);
    const __half2 gzz = dvtGapHalf2(__halves2half2(bLoZ, bLoZ), __halves2half2(bHiZ, bHiZ),
                                    __halves2half2(qLoZ, qLoZ), __halves2half2(qHiZ, qHiZ), z2);
    const __half2 sq = __hmul2(gxy, gxy);
    const __half2 sqz = __hmul2(gzz, gzz);
    return __hadd(__hadd(__low2half(sq), __high2half(sq)), __low2half(sqz));
#endif
}

__device__ __forceinline__ void dvtTriBoxDistSq4(
    const DvtTriBox4* __restrict__ tb,
    __half2 qLoX2, __half2 qHiX2,
    __half2 qLoY2, __half2 qHiY2,
    __half2 qLoZ2, __half2 qHiZ2,
    __half2& d01, __half2& d23
) {
    const __half2 z2 = __float2half2_rn(0.0f);
    const __half2 gx0 = dvtGapHalf2(__ldg(&tb->minX[0]), __ldg(&tb->maxX[0]), qLoX2, qHiX2, z2);
    const __half2 gy0 = dvtGapHalf2(__ldg(&tb->minY[0]), __ldg(&tb->maxY[0]), qLoY2, qHiY2, z2);
    const __half2 gz0 = dvtGapHalf2(__ldg(&tb->minZ[0]), __ldg(&tb->maxZ[0]), qLoZ2, qHiZ2, z2);
    d01 = __hfma2(gx0, gx0, __hfma2(gy0, gy0, __hmul2(gz0, gz0)));

    const __half2 gx1 = dvtGapHalf2(__ldg(&tb->minX[1]), __ldg(&tb->maxX[1]), qLoX2, qHiX2, z2);
    const __half2 gy1 = dvtGapHalf2(__ldg(&tb->minY[1]), __ldg(&tb->maxY[1]), qLoY2, qHiY2, z2);
    const __half2 gz1 = dvtGapHalf2(__ldg(&tb->minZ[1]), __ldg(&tb->maxZ[1]), qLoZ2, qHiZ2, z2);
    d23 = __hfma2(gx1, gx1, __hfma2(gy1, gy1, __hmul2(gz1, gz1)));
}

__device__ __forceinline__ uint32_t dvtMask4(__half2 d01, __half2 d23, __half2 thresh2) {
    const __half2 c01 = __hle2(d01, thresh2);
    const __half2 c23 = __hle2(d23, thresh2);
    const uint32_t m01 = *reinterpret_cast<const uint32_t*>(&c01);
    const uint32_t m23 = *reinterpret_cast<const uint32_t*>(&c23);
    return ((m01 & 0x00000400u) >> 10u) | ((m01 & 0x04000000u) >> 25u)
         | ((m23 & 0x00000400u) >> 8u)  | ((m23 & 0x04000000u) >> 23u);
}

template <bool USE_GROUPS>
__device__ __forceinline__ void dvtTestFaceSlot(
    uint32_t slot,
    uint32_t maxSlot,
    uint32_t faceCount,
    float3 myP,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ targetPos4,
    const uint32_t* __restrict__ faceGroupIds,
    uint32_t myGroup,
    DvtTopK& top
) {
    if (slot >= maxSlot || dvtTopContains(top, slot)) return;
    const uint4 fv = __ldg(meshletFaceReordVerts + slot);
    if (fv.w >= faceCount) return;
    if constexpr (USE_GROUPS) {
        if (faceGroupIds && __ldg(faceGroupIds + fv.w) == myGroup) return;
    }
    const float4 pa4 = __ldg(targetPos4 + fv.x);
    const float4 pb4 = __ldg(targetPos4 + fv.y);
    const float4 pc4 = __ldg(targetPos4 + fv.z);
    const float3 pa = make_float3(pa4.x, pa4.y, pa4.z);
    const float3 pb = make_float3(pb4.x, pb4.y, pb4.z);
    const float3 pc = make_float3(pc4.x, pc4.y, pc4.z);
    if (f3_non_finite(pa) || f3_non_finite(pb) || f3_non_finite(pc)) return;
    const float d2 = fcd_tri_dist_sq_bounded_branchless(pa, pb, pc, myP, top.worst);
    if (d2 < top.worst) {
        dvtTopInsert(top, slot, d2);
    }
}

__device__ __forceinline__ void dvtEmitTopK(
    bool active,
    uint32_t globalQ,
    uint32_t faceBase,
    uint32_t maxSlot,
    uint32_t faceCount,
    uint32_t maxVtPairs,
    float emitRadiusSq,
    const DvtTopK& top,
    const uint4* __restrict__ meshletFaceReordVerts,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairQ,
    uint32_t* __restrict__ vtPairF
) {
    uint32_t outF[DVT_MS_SLOTS];
    uint32_t cnt = 0u;
    if (active) {
        #pragma unroll
        for (uint32_t k = 0u; k < DVT_MS_SLOTS; ++k) {
            const uint32_t sl = top.id[k];
            if (sl < maxSlot && top.d2[k] < emitRadiusSq) {
                const uint32_t f = __ldg(meshletFaceReordVerts + sl).w;
                if (f < faceCount) {
                    outF[cnt++] = faceBase + f;
                }
            }
        }
    }
    uint32_t baseSlot = 0u;
    warpReserveSlots(cnt, &pairCounts[0], baseSlot);
    for (uint32_t k = 0u; k < cnt; ++k) {
        const uint32_t slot = baseSlot + k;
        if (slot < maxVtPairs) {
            vtPairQ[slot] = globalQ;
            vtPairF[slot] = outF[k];
        }
    }
}

// Kernel 1 (Meshlet): Gather reordered target positions & evaluate per-world CFL flags
// directly against queryXyz (no redundant queryPos4 copy).
__global__ void dvt_ms_gather_cfl_kernel(
    DVT_GRID_CONSTANT const DvtMeshletParams u,
    const float* __restrict__ targetXyz,
    const float* __restrict__ queryXyz,
    const uint8_t* __restrict__ activeQueries,
    const uint32_t* __restrict__ reordToOrigV,
    const uint32_t* __restrict__ reordToOrigQ,
    float4* __restrict__ allTargetPos4,
    const float4* __restrict__ allTargetPrevDisc4,
    const float4* __restrict__ allQueryPrevDisc4,
    DvtWorldState* __restrict__ worldStates,
    uint32_t* __restrict__ pairCounts
) {
    const uint32_t w = blockIdx.y;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;

    if (pairCounts && w == 0u && tgId == 0u && lid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }

    DvtWorldState* ws = worldStates + w;
    const uint32_t curStep = ws->step;
    const uint32_t flagSlot = curStep & 1u;

    const float* targetWorld = targetXyz + static_cast<size_t>(w) * u.targetVertexCount * 3u;
    const float* queryWorld = queryXyz + static_cast<size_t>(w) * u.queryCount * 3u;
    float4* targetPos4 = allTargetPos4 + static_cast<size_t>(w) * u.targetVertexCount;
    const float4* targetPrevDisc4 = allTargetPrevDisc4 + static_cast<size_t>(w) * u.targetVertexCount;
    const float4* queryPrevDisc4 = allQueryPrevDisc4 + static_cast<size_t>(w) * u.queryCount;

    if (tgId == 0u && lid == 0u) {
        ws->doDisc[flagSlot ^ 1u] = 0u;
        const uint32_t anchorOrigV = __ldg(reordToOrigV + u.anchorRv);
        const float3 origin = dvtWorldOriginFromTarget(targetWorld, anchorOrigV);
        ws->originXBits = __float_as_uint(origin.x);
        ws->originYBits = __float_as_uint(origin.y);
        ws->originZBits = __float_as_uint(origin.z);

        const float prevR2 = __uint_as_float(ws->lastRadiusSqBits);
        if (curStep == 0u || (ws->sinceDisc + 1u) >= u.stride || u.queryRadiusSq > prevR2) {
            atomicExch(&ws->doDisc[flagSlot], 1u);
        }
    }

    const uint32_t idx = tgId * 256u + lid;
    bool fast = false;

    if (idx < u.targetVertexCount) {
        const uint32_t origV = __ldg(reordToOrigV + idx);
        const float3 p = readV3(targetWorld, origV);
        if (curStep != 0u) {
            const float4 prevStep = targetPos4[idx];
            const float4 prevDisc = __ldg(targetPrevDisc4 + idx);
            const float3 dpStep = make_float3(p.x - prevStep.x, p.y - prevStep.y, p.z - prevStep.z);
            const float3 dpCum  = make_float3(p.x - prevDisc.x, p.y - prevDisc.y, p.z - prevDisc.z);
            if (f3_dot(dpStep, dpStep) > u.cflStepSq ||
                f3_dot(dpCum, dpCum)   > u.cflCumSq  ||
                f3_non_finite(p) ||
                f3_non_finite(make_float3(prevStep.x, prevStep.y, prevStep.z)) ||
                f3_non_finite(make_float3(prevDisc.x, prevDisc.y, prevDisc.z))) {
                fast = true;
            }
        }
        targetPos4[idx] = make_float4(p.x, p.y, p.z, 0.0f);
    }

    if (curStep != 0u && idx < u.queryCount) {
        const uint32_t origQ = __ldg(reordToOrigQ + idx);
        const uint32_t globalQ = w * u.queryCount + origQ;
        const bool isAct = (!activeQueries) || (__ldg(activeQueries + globalQ) != 0u);
        if (isAct) {
            const float4 prevDisc = __ldg(queryPrevDisc4 + idx);
            if (prevDisc.w <= 0.5f) {
                fast = true;
            } else {
                const float3 p = readV3(queryWorld, origQ);
                const float3 dpCum = make_float3(p.x - prevDisc.x, p.y - prevDisc.y, p.z - prevDisc.z);
                if (f3_dot(dpCum, dpCum) > u.cflCumSq ||
                    f3_non_finite(p) ||
                    f3_non_finite(make_float3(prevDisc.x, prevDisc.y, prevDisc.z))) {
                    fast = true;
                }
            }
        }
    }

    if (__any_sync(0xFFFFFFFFu, fast) && lane == 0u) {
        atomicExch(&ws->doDisc[flagSlot], 1u);
    }
}

// Kernel 2 (Meshlet): Build TriBox4 + MeshletBox32 + SuperBox32 per world (discovery worlds only).
__global__ void dvt_ms_build_boxes_kernel(
    DVT_GRID_CONSTANT const DvtMeshletParams u,
    const uint32_t* __restrict__ meshletReordVerts,
    const uint32_t* __restrict__ meshletFaceCount,
    const uint32_t* __restrict__ meshletFacesLocal,
    const float4* __restrict__ allTargetPos4,
    float4* __restrict__ allTargetPrevDisc4,
    DvtTriBox4* __restrict__ allTriBoxes,
    DvtBox32* __restrict__ allMeshletBoxes32,
    DvtBox32* __restrict__ allSuperBoxes,
    const DvtWorldState* __restrict__ worldStates
) {
    const uint32_t w = blockIdx.y;
    const DvtWorldState& ws = worldStates[w];
    if (ws.doDisc[ws.step & 1u] == 0u) return;

    const uint32_t blk = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t sgId = lid >> 5u;
    const uint32_t lane = lid & 31u;

    const float4* targetPos4 = allTargetPos4 + static_cast<size_t>(w) * u.targetVertexCount;
    float4* targetPrevDisc4 = allTargetPrevDisc4 + static_cast<size_t>(w) * u.targetVertexCount;

    // Record discovery-step target positions for CFL on subsequent reuse steps.
    const uint32_t totalThreads = u.numBlk * 256u;
    for (uint32_t rv = blk * 256u + lid; rv < u.targetVertexCount; rv += totalThreads) {
        targetPrevDisc4[rv] = targetPos4[rv];
    }

    if (blk >= u.numBlk) return;

    const float3 origin = make_float3(
        __uint_as_float(ws.originXBits),
        __uint_as_float(ws.originYBits),
        __uint_as_float(ws.originZBits)
    );

    DvtTriBox4* triBoxes = allTriBoxes + static_cast<size_t>(w) * u.meshletCount * 8u;
    DvtBox32* meshletBoxes32 = allMeshletBoxes32 + static_cast<size_t>(w) * u.numBlk;
    DvtBox32* superBoxes = allSuperBoxes + static_cast<size_t>(w) * u.numSuperBlk;

    __shared__ float sVx[8][32], sVy[8][32], sVz[8][32];
    __shared__ float3 sLo[8], sHi[8];
    float3 sgLo = make_float3(DVT_FLT_MAX, DVT_FLT_MAX, DVT_FLT_MAX);
    float3 sgHi = make_float3(-DVT_FLT_MAX, -DVT_FLT_MAX, -DVT_FLT_MAX);

    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t m = (blk << 5u) + it * 8u + sgId;
        if (m < u.meshletCount) {
            const uint32_t rv = __ldg(meshletReordVerts + m * 32u + lane);
            const float4 p4 = (rv < u.targetVertexCount) ? __ldg(targetPos4 + rv) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float3 p = make_float3(p4.x, p4.y, p4.z);
            sVx[sgId][lane] = p.x; sVy[sgId][lane] = p.y; sVz[sgId][lane] = p.z;
            const bool pFinite = (rv < u.targetVertexCount) && !f3_non_finite(p);
            const bool anyFinite = __any_sync(0xFFFFFFFFu, pFinite);
            const float3 lo = dvtWarpMinFloat3(pFinite ? p : make_float3(DVT_FLT_MAX, DVT_FLT_MAX, DVT_FLT_MAX));
            const float3 hi = dvtWarpMaxFloat3(pFinite ? p : make_float3(-DVT_FLT_MAX, -DVT_FLT_MAX, -DVT_FLT_MAX));
            __syncwarp();

            const uint32_t fCnt = __ldg(meshletFaceCount + m);
            __half tLoX = __float2half_rd(DVT_HALF_MAX), tLoY = tLoX, tLoZ = tLoX;
            __half tHiX = __float2half_ru(-DVT_HALF_MAX), tHiY = tHiX, tHiZ = tHiX;
            if (lane < fCnt) {
                const uint32_t fp = __ldg(meshletFacesLocal + m * 32u + lane);
                const uint32_t ia = fp & 31u, ib = (fp >> 8u) & 31u, ic = (fp >> 16u) & 31u;
                const float3 a = make_float3(sVx[sgId][ia], sVy[sgId][ia], sVz[sgId][ia]);
                const float3 b = make_float3(sVx[sgId][ib], sVy[sgId][ib], sVz[sgId][ib]);
                const float3 c = make_float3(sVx[sgId][ic], sVy[sgId][ic], sVz[sgId][ic]);
                if (!f3_non_finite(a) && !f3_non_finite(b) && !f3_non_finite(c)) {
                    const float3 fLo = f3_min(a, f3_min(b, c));
                    const float3 fHi = f3_max(a, f3_max(b, c));
                    tLoX = dvtHalfDown(fLo.x, origin.x); tLoY = dvtHalfDown(fLo.y, origin.y); tLoZ = dvtHalfDown(fLo.z, origin.z);
                    tHiX = dvtHalfUp(fHi.x, origin.x);   tHiY = dvtHalfUp(fHi.y, origin.y);   tHiZ = dvtHalfUp(fHi.z, origin.z);
                }
            }
            const int baseL = static_cast<int>(lane & ~3u);
            DvtTriBox4 tb;
            tb.minX[0] = __halves2half2(tLoX, dvtShflHalf(tLoX, baseL + 1));
            tb.minX[1] = __halves2half2(dvtShflHalf(tLoX, baseL + 2), dvtShflHalf(tLoX, baseL + 3));
            tb.minY[0] = __halves2half2(tLoY, dvtShflHalf(tLoY, baseL + 1));
            tb.minY[1] = __halves2half2(dvtShflHalf(tLoY, baseL + 2), dvtShflHalf(tLoY, baseL + 3));
            tb.minZ[0] = __halves2half2(tLoZ, dvtShflHalf(tLoZ, baseL + 1));
            tb.minZ[1] = __halves2half2(dvtShflHalf(tLoZ, baseL + 2), dvtShflHalf(tLoZ, baseL + 3));
            tb.maxX[0] = __halves2half2(tHiX, dvtShflHalf(tHiX, baseL + 1));
            tb.maxX[1] = __halves2half2(dvtShflHalf(tHiX, baseL + 2), dvtShflHalf(tHiX, baseL + 3));
            tb.maxY[0] = __halves2half2(tHiY, dvtShflHalf(tHiY, baseL + 1));
            tb.maxY[1] = __halves2half2(dvtShflHalf(tHiY, baseL + 2), dvtShflHalf(tHiY, baseL + 3));
            tb.maxZ[0] = __halves2half2(tHiZ, dvtShflHalf(tHiZ, baseL + 1));
            tb.maxZ[1] = __halves2half2(dvtShflHalf(tHiZ, baseL + 2), dvtShflHalf(tHiZ, baseL + 3));
            if ((lane & 3u) == 0u) triBoxes[m * 8u + (lane >> 2u)] = tb;
            if (lane == 0u) {
                dvtStoreBox32(meshletBoxes32, m, lo, hi, origin);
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
        dvtStoreBox32(superBoxes, blk, outLo, outHi, origin);
    }
}

template <bool USE_GROUPS>
__device__ __forceinline__ void dvtFlushMeshletCandList(
    const uint32_t* sCand, uint32_t head, uint32_t tail,
    bool active, uint32_t faceCount, float3 myP,
    __half myLoX, __half myLoY, __half myLoZ,
    __half myHiX, __half myHiY, __half myHiZ,
    const DvtBox32* __restrict__ meshletBoxes32,
    const DvtTriBox4* __restrict__ triBoxes,
    const uint4* __restrict__ meshletFaceReordVerts,
    const float4* __restrict__ targetPos4,
    const uint32_t* __restrict__ faceGroupIds,
    uint32_t myGroup,
    DvtTopK& top, __half& worstD2H
) {
    const __half2 loX2 = __half2half2(myLoX), loY2 = __half2half2(myLoY), loZ2 = __half2half2(myLoZ);
    const __half2 hiX2 = __half2half2(myHiX), hiY2 = __half2half2(myHiY), hiZ2 = __half2half2(myHiZ);

    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t lo = (pass == 0u) ? 0u : tail;
        const uint32_t hi = (pass == 0u) ? head : DVT_MS_CAND_CAP;
        for (uint32_t i = lo; i < hi; ++i) {
            const uint32_t m = sCand[i];
            const uint32_t blk = m >> 5u;
            const uint32_t sl = m & 31u;
            const DvtBox32* mb = meshletBoxes32 + blk;
            const bool laneHit = active && (top.worst > 0.0f) && __hle(
                dvtHalfBoxDistSq(
                    __ldg(&mb->minX[sl]), __ldg(&mb->minY[sl]), __ldg(&mb->minZ[sl]),
                    __ldg(&mb->maxX[sl]), __ldg(&mb->maxY[sl]), __ldg(&mb->maxZ[sl]),
                    myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ
                ),
                worstD2H
            );
            if (!__any_sync(0xFFFFFFFFu, laneHit)) continue;

            uint32_t passMask = 0u;
            const uint32_t fBaseSlot = m << 5u;
            if (laneHit) {
                const uint32_t tbBase = m << 3u;
                const __half2 worst2 = __half2half2(worstD2H);
                #pragma unroll
                for (uint32_t g = 0u; g < 8u; ++g) {
                    __half2 d01, d23;
                    dvtTriBoxDistSq4(triBoxes + (tbBase + g), loX2, hiX2, loY2, hiY2, loZ2, hiZ2, d01, d23);
                    passMask |= (dvtMask4(d01, d23, worst2) << (g << 2u));
                }
                #pragma unroll
                for (uint32_t k = 0u; k < DVT_MS_SLOTS; ++k) {
                    const uint32_t id = top.id[k];
                    if ((id ^ fBaseSlot) < 32u) passMask &= ~(1u << (id & 31u));
                }
            }
            if (!__any_sync(0xFFFFFFFFu, passMask != 0u)) continue;

            while (passMask != 0u && top.worst > 0.0f) {
                const uint32_t fi = static_cast<uint32_t>(__ffs(static_cast<int>(passMask)) - 1);
                passMask &= (passMask - 1u);
                const uint32_t slot = fBaseSlot + fi;
                const uint4 fv = __ldg(meshletFaceReordVerts + slot);
                if (fv.w >= faceCount) continue;
                if constexpr (USE_GROUPS) {
                    if (faceGroupIds && __ldg(faceGroupIds + fv.w) == myGroup) continue;
                }
                const float4 pa4 = __ldg(targetPos4 + fv.x);
                const float4 pb4 = __ldg(targetPos4 + fv.y);
                const float4 pc4 = __ldg(targetPos4 + fv.z);
                const float d2 = fcd_tri_dist_sq_bounded_branchless(
                    make_float3(pa4.x, pa4.y, pa4.z),
                    make_float3(pb4.x, pb4.y, pb4.z),
                    make_float3(pc4.x, pc4.y, pc4.z),
                    myP, top.worst
                );
                if (d2 < top.worst) {
                    dvtTopInsert(top, slot, d2);
                    worstD2H = __float2half_ru(fminf(top.worst * 1.005f + 1.0e-6f, DVT_HALF_MAX));
                }
            }
        }
    }
}

// Kernel 3 (Meshlet): World-local directed VT discovery (discovery worlds only).
template <bool NEAREST_ONLY, bool USE_GROUPS>
__global__ void dvt_ms_query_vt_kernel(
    DVT_GRID_CONSTANT const DvtMeshletParams u,
    const float4* __restrict__ allTargetPos4,
    const float* __restrict__ queryXyz,
    const uint8_t* __restrict__ activeQueries,
    float4* __restrict__ allQueryPrevDisc4,
    const uint2* __restrict__ clusterSpans,
    const uint32_t* __restrict__ reordToOrigQ,
    const uint32_t* __restrict__ queryGroupIds,
    const uint32_t* __restrict__ faceGroupIds,
    const uint32_t* __restrict__ groupsEnabled,
    const uint4* __restrict__ meshletFaceReordVerts,
    const uint4* __restrict__ faceAdj4,
    const DvtTriBox4* __restrict__ allTriBoxes,
    const DvtBox32* __restrict__ allMeshletBoxes32,
    const DvtBox32* __restrict__ allSuperBoxes,
    uint4* __restrict__ allVtTopK,
    const DvtWorldState* __restrict__ worldStates,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairQ,
    uint32_t* __restrict__ vtPairF,
    int32_t* __restrict__ nearestFace,
    float* __restrict__ nearestDist2
) {
    const uint32_t w = blockIdx.y;
    const DvtWorldState& ws = worldStates[w];
    if (ws.doDisc[ws.step & 1u] == 0u) return;

    const uint32_t lid = threadIdx.x;
    const uint32_t sgId = lid >> 5u;
    const uint32_t lane = lid & 31u;
    const uint32_t qCluster = blockIdx.x * DVT_MS_VT_SG_PER_TG + sgId;
    if (qCluster >= u.queryClusterCount) return;

    __shared__ uint32_t sWork[DVT_MS_VT_SG_PER_TG][DVT_MS_CAND_CAP];

    const float4* targetPos4 = allTargetPos4 + static_cast<size_t>(w) * u.targetVertexCount;
    const float* queryWorld = queryXyz + static_cast<size_t>(w) * u.queryCount * 3u;
    float4* queryPrevDisc4 = allQueryPrevDisc4 + static_cast<size_t>(w) * u.queryCount;
    uint4* vtTopK = allVtTopK + static_cast<size_t>(w) * u.queryCount * DVT_MS_STRIDE4;

    const uint2 span = __ldg(clusterSpans + qCluster);
    const uint32_t qStart = span.x;
    const uint32_t qCnt = min(span.y, 32u);
    const bool slotActive = (lane < qCnt) && (qStart + lane < u.queryCount);
    const uint32_t myRq = slotActive ? (qStart + lane) : min(qStart, u.queryCount - 1u);

    const uint32_t origQ = slotActive ? __ldg(reordToOrigQ + myRq) : 0u;
    const uint32_t myGlobalQ = w * u.queryCount + origQ;
    const bool maskOn = slotActive && ((!activeQueries) || (__ldg(activeQueries + myGlobalQ) != 0u));
    const float3 myP = maskOn ? readV3(queryWorld, origQ) : make_float3(0.0f, 0.0f, 0.0f);
    if (slotActive) {
        queryPrevDisc4[myRq] = make_float4(myP.x, myP.y, myP.z, maskOn ? 1.0f : 0.0f);
    }
    const bool active = maskOn && !f3_non_finite(myP);
    const bool useGroups = USE_GROUPS && (queryGroupIds != nullptr && faceGroupIds != nullptr &&
                            (groupsEnabled == nullptr || __ldg(groupsEnabled) != 0u));
    const uint32_t* __restrict__ activeFaceGroups = useGroups ? faceGroupIds : nullptr;
    const uint32_t myGroup = (active && useGroups) ? __ldg(queryGroupIds + origQ) : 0u;

    if (!__any_sync(0xFFFFFFFFu, active)) {
        if (slotActive) {
            vtTopK[myRq * DVT_MS_STRIDE4] = make_uint4(DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
            vtTopK[myRq * 2u + 1u] = make_uint4(DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID);
#endif
            if constexpr (NEAREST_ONLY) {
                nearestFace[myGlobalQ] = -1;
                if (nearestDist2) nearestDist2[myGlobalQ] = u.queryRadiusSq;
            }
        }
        return;
    }

    const float3 origin = make_float3(
        __uint_as_float(ws.originXBits),
        __uint_as_float(ws.originYBits),
        __uint_as_float(ws.originZBits)
    );
    const float3 safeP = active ? myP : origin;
    const __half myLoX = dvtHalfDown(safeP.x, origin.x), myLoY = dvtHalfDown(safeP.y, origin.y), myLoZ = dvtHalfDown(safeP.z, origin.z);
    const __half myHiX = dvtHalfUp(safeP.x, origin.x),   myHiY = dvtHalfUp(safeP.y, origin.y),   myHiZ = dvtHalfUp(safeP.z, origin.z);

    const float3 qLo = dvtWarpMinFloat3(active ? myP : make_float3(DVT_FLT_MAX, DVT_FLT_MAX, DVT_FLT_MAX));
    const float3 qHi = dvtWarpMaxFloat3(active ? myP : make_float3(-DVT_FLT_MAX, -DVT_FLT_MAX, -DVT_FLT_MAX));
    const __half qLoX = dvtHalfDown(qLo.x, origin.x), qLoY = dvtHalfDown(qLo.y, origin.y), qLoZ = dvtHalfDown(qLo.z, origin.z);
    const __half qHiX = dvtHalfUp(qHi.x, origin.x),   qHiY = dvtHalfUp(qHi.y, origin.y),   qHiZ = dvtHalfUp(qHi.z, origin.z);

    const uint32_t maxSlot = u.meshletCount * 32u;
    DvtTopK top = dvtTopInit(u.discRadiusSq);

    // Warm-start from prior cached witnesses & warp neighbors before scanning boxes.
    uint32_t prevX = DVT_INVALID_ID;
    if (active) {
        const uint4 prev0 = __ldg(vtTopK + myRq * DVT_MS_STRIDE4);
        prevX = prev0.x;
        if (prevX < maxSlot) {
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                dvtTestFaceSlot<USE_GROUPS>(dvtLane4(prev0, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
            }
#if FCD_ST_KNN_SLOTS == 8
            const uint4 prev1 = __ldg(vtTopK + myRq * 2u + 1u);
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                dvtTestFaceSlot<USE_GROUPS>(dvtLane4(prev1, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
            }
#endif
        }
    }
    const uint32_t nbr1 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 1);
    const uint32_t nbr4 = __shfl_xor_sync(0xFFFFFFFFu, prevX, 4);
    if (active && top.worst > 0.25f * u.discRadiusSq) {
        dvtTestFaceSlot<USE_GROUPS>(nbr1, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
        dvtTestFaceSlot<USE_GROUPS>(nbr4, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
    }
    if (active) {
        dvtTopPromoteBest(top);
        const uint32_t s0 = top.id[0];
        if (s0 < maxSlot) {
            const uint4 fa = __ldg(faceAdj4 + s0);
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                dvtTestFaceSlot<USE_GROUPS>(dvtLane4(fa, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
            }
        }
    }

    const DvtTriBox4* triBoxes = allTriBoxes + static_cast<size_t>(w) * u.meshletCount * 8u;
    const DvtBox32* meshletBoxes32 = allMeshletBoxes32 + static_cast<size_t>(w) * u.numBlk;
    const DvtBox32* superBoxes = allSuperBoxes + static_cast<size_t>(w) * u.numSuperBlk;

    __half worstD2H = __float2half_ru(fminf(top.worst * 1.005f + 1.0e-6f, DVT_HALF_MAX));
    __half sgMaxWorstH = __float2half_ru(fminf(dvtWarpMaxFloat(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f, DVT_HALF_MAX));
    const uint32_t laneMaskLt = (1u << lane) - 1u;
    uint32_t head = 0u, tail = DVT_MS_CAND_CAP;

    for (uint32_t sb = 0u; sb < u.numSuperBlk; ++sb) {
        const uint32_t s = (sb << 5u) + lane;
        bool sHit = false;
        if (s < u.numBlk) {
            const DvtBox32* sbPtr = superBoxes + sb;
            const __half d2 = dvtHalfBoxDistSq(
                __ldg(&sbPtr->minX[lane]), __ldg(&sbPtr->minY[lane]), __ldg(&sbPtr->minZ[lane]),
                __ldg(&sbPtr->maxX[lane]), __ldg(&sbPtr->maxY[lane]), __ldg(&sbPtr->maxZ[lane]),
                qLoX, qLoY, qLoZ, qHiX, qHiY, qHiZ
            );
            sHit = __hle(d2, sgMaxWorstH);
        }
        uint32_t sMask = __ballot_sync(0xFFFFFFFFu, sHit);
        while (sMask != 0u) {
            const uint32_t blk = (sb << 5u) + static_cast<uint32_t>(__ffs(static_cast<int>(sMask)) - 1);
            sMask &= (sMask - 1u);
            const uint32_t m = (blk << 5u) + lane;
            bool hitZero = false, hitFar = false;
            if (m < u.meshletCount) {
                const DvtBox32* mb = meshletBoxes32 + blk;
                const __half cd2 = dvtHalfBoxDistSq(
                    __ldg(&mb->minX[lane]), __ldg(&mb->minY[lane]), __ldg(&mb->minZ[lane]),
                    __ldg(&mb->maxX[lane]), __ldg(&mb->maxY[lane]), __ldg(&mb->maxZ[lane]),
                    qLoX, qLoY, qLoZ, qHiX, qHiY, qHiZ
                );
                const __half zeroH = __float2half_rn(0.0f);
                hitZero = __heq(cd2, zeroH);
                hitFar  = __hgt(cd2, zeroH) && __hle(cd2, sgMaxWorstH);
            }
            const uint32_t zMask = __ballot_sync(0xFFFFFFFFu, hitZero);
            const uint32_t fMask = __ballot_sync(0xFFFFFFFFu, hitFar);
            const uint32_t nZ = static_cast<uint32_t>(__popc(zMask));
            const uint32_t nF = static_cast<uint32_t>(__popc(fMask));
            if (nZ + nF > 0u) {
                if (head + nZ + (DVT_MS_CAND_CAP - tail) + nF > DVT_MS_CAND_CAP) {
                    __syncwarp();
                    dvtFlushMeshletCandList<USE_GROUPS>(
                        sWork[sgId], head, tail, active, u.faceCount, myP,
                        myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ,
                        meshletBoxes32, triBoxes, meshletFaceReordVerts, targetPos4,
                        activeFaceGroups, myGroup,
                        top, worstD2H
                    );
                    head = 0u;
                    tail = DVT_MS_CAND_CAP;
                    sgMaxWorstH = __float2half_ru(fminf(dvtWarpMaxFloat(active ? top.worst : 0.0f) * 1.005f + 1.0e-6f, DVT_HALF_MAX));
                }
                if (hitZero) {
                    const uint32_t rank = static_cast<uint32_t>(__popc(zMask & laneMaskLt));
                    sWork[sgId][head + rank] = m;
                }
                head += nZ;
                if (hitFar) {
                    const uint32_t rank = static_cast<uint32_t>(__popc(fMask & laneMaskLt));
                    sWork[sgId][tail - 1u - rank] = m;
                }
                tail -= nF;
            }
        }
    }

    if (head > 0u || tail < DVT_MS_CAND_CAP) {
        __syncwarp();
        dvtFlushMeshletCandList<USE_GROUPS>(
            sWork[sgId], head, tail, active, u.faceCount, myP,
            myLoX, myLoY, myLoZ, myHiX, myHiY, myHiZ,
            meshletBoxes32, triBoxes, meshletFaceReordVerts, targetPos4,
            activeFaceGroups, myGroup,
            top, worstD2H
        );
    }

    if (active) {
        dvtTopPromoteBest(top);
    }
    if (slotActive) {
        if (active) {
            vtTopK[myRq * DVT_MS_STRIDE4] = make_uint4(top.id[0], top.id[1], top.id[2], top.id[3]);
#if FCD_ST_KNN_SLOTS == 8
            vtTopK[myRq * 2u + 1u] = make_uint4(top.id[4], top.id[5], top.id[6], top.id[7]);
#endif
        } else {
            vtTopK[myRq * DVT_MS_STRIDE4] = make_uint4(DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID);
#if FCD_ST_KNN_SLOTS == 8
            vtTopK[myRq * 2u + 1u] = make_uint4(DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID);
#endif
        }
    }

    if constexpr (NEAREST_ONLY) {
        if (slotActive) {
            int32_t outF = -1;
            float outD2 = u.queryRadiusSq;
            if (active && top.id[0] < maxSlot && top.d2[0] < u.queryRadiusSq) {
                const uint32_t f = __ldg(meshletFaceReordVerts + top.id[0]).w;
                if (f < u.faceCount) {
                    outF = static_cast<int32_t>(f);
                    outD2 = top.d2[0];
                }
            }
            nearestFace[myGlobalQ] = outF;
            if (nearestDist2) nearestDist2[myGlobalQ] = outD2;
        }
    } else {
        const uint32_t globalQ = active ? myGlobalQ : 0u;
        dvtEmitTopK(
            active, globalQ, w * u.faceCount, maxSlot, u.faceCount, u.maxVtPairs,
            u.queryRadiusSq, top, meshletFaceReordVerts, pairCounts, vtPairQ, vtPairF
        );
    }
}

// Kernel 4 (Meshlet): Fast CFL temporal reuse + warp-neighbor + 1-ring face expansion (reuse worlds only).
template <bool NEAREST_ONLY, bool USE_GROUPS>
__global__ void dvt_ms_reuse_vt_kernel(
    DVT_GRID_CONSTANT const DvtMeshletParams u,
    const float4* __restrict__ allTargetPos4,
    const float* __restrict__ queryXyz,
    const uint8_t* __restrict__ activeQueries,
    const uint32_t* __restrict__ reordToOrigQ,
    const uint32_t* __restrict__ queryGroupIds,
    const uint32_t* __restrict__ faceGroupIds,
    const uint32_t* __restrict__ groupsEnabled,
    const uint4* __restrict__ meshletFaceReordVerts,
    const uint4* __restrict__ faceAdj4,
    uint4* __restrict__ allVtTopK,
    const DvtWorldState* __restrict__ worldStates,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairQ,
    uint32_t* __restrict__ vtPairF,
    int32_t* __restrict__ nearestFace,
    float* __restrict__ nearestDist2
) {
    const uint32_t w = blockIdx.y;
    const DvtWorldState& ws = worldStates[w];
    if (ws.doDisc[ws.step & 1u] != 0u) return;

    const uint32_t rq = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t maxSlot = u.meshletCount * 32u;

    const float4* targetPos4 = allTargetPos4 + static_cast<size_t>(w) * u.targetVertexCount;
    const float* queryWorld = queryXyz + static_cast<size_t>(w) * u.queryCount * 3u;
    uint4* vtTopK = allVtTopK + static_cast<size_t>(w) * u.queryCount * DVT_MS_STRIDE4;

    const bool inRange = (rq < u.queryCount);
    const uint32_t origQ = inRange ? __ldg(reordToOrigQ + rq) : 0u;
    const uint32_t myGlobalQ = w * u.queryCount + origQ;
    const bool maskOn = inRange && ((!activeQueries) || (__ldg(activeQueries + myGlobalQ) != 0u));

    const uint4 own0 = maskOn ? __ldg(vtTopK + rq * DVT_MS_STRIDE4)
                              : make_uint4(DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID, DVT_INVALID_ID);
    const uint32_t own0Id = own0.x;
    const uint32_t simdN1 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 1);
    const uint32_t simdN2 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 2);
    const uint32_t simdN4 = __shfl_xor_sync(0xFFFFFFFFu, own0Id, 4);

    // Synchronize warp shuffles before any in-place write to vtTopK.
    __syncwarp();

    DvtTopK top = dvtTopInit(u.discRadiusSq);
    bool doEmit = false;
    uint32_t globalQ = 0u;

    if (maskOn) {
        const bool hasSeed = (own0Id < maxSlot) || (simdN1 < maxSlot) || (simdN2 < maxSlot) || (simdN4 < maxSlot);
        if (hasSeed) {
            const float3 myP = readV3(queryWorld, origQ);
            if (!f3_non_finite(myP)) {
                const bool useGroups = USE_GROUPS && (queryGroupIds != nullptr && faceGroupIds != nullptr &&
                                        (groupsEnabled == nullptr || __ldg(groupsEnabled) != 0u));
                const uint32_t* __restrict__ activeFaceGroups = useGroups ? faceGroupIds : nullptr;
                const uint32_t myGroup = useGroups ? __ldg(queryGroupIds + origQ) : 0u;
                if (own0Id < maxSlot) {
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        dvtTestFaceSlot<USE_GROUPS>(dvtLane4(own0, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
                    }
#if FCD_ST_KNN_SLOTS == 8
                    const uint4 own1 = __ldg(vtTopK + rq * 2u + 1u);
                    #pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        dvtTestFaceSlot<USE_GROUPS>(dvtLane4(own1, k), maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
                    }
#endif
                }
                if (top.worst > 0.0f) {
                    if (simdN1 < maxSlot) dvtTestFaceSlot<USE_GROUPS>(simdN1, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
                    if (simdN2 < maxSlot && simdN2 != simdN1) dvtTestFaceSlot<USE_GROUPS>(simdN2, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
                    if (simdN4 < maxSlot && simdN4 != simdN1 && simdN4 != simdN2) dvtTestFaceSlot<USE_GROUPS>(simdN4, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
                }
                dvtTopPromoteBest(top);

                // Expand 1-ring face neighbors around up to 4 surviving witnesses to track sliding contacts.
                uint32_t seeds[4] = { top.id[0], top.id[1], top.id[2], top.id[3] };
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (top.worst <= 0.0f) break;
                    const uint32_t s = seeds[j];
                    if (s >= maxSlot) continue;
                    const uint4 fa = __ldg(faceAdj4 + s);
                    const uint32_t mLim = (j == 0u) ? 4u : 3u;
                    for (uint32_t m = 0u; m < mLim; ++m) {
                        const uint32_t nf = dvtLane4(fa, m);
                        if (nf >= maxSlot) break;
                        dvtTestFaceSlot<USE_GROUPS>(nf, maxSlot, u.faceCount, myP, meshletFaceReordVerts, targetPos4, activeFaceGroups, myGroup, top);
                    }
                }
                dvtTopPromoteBest(top);

                vtTopK[rq * DVT_MS_STRIDE4] = make_uint4(top.id[0], top.id[1], top.id[2], top.id[3]);
#if FCD_ST_KNN_SLOTS == 8
                vtTopK[rq * 2u + 1u] = make_uint4(top.id[4], top.id[5], top.id[6], top.id[7]);
#endif
                globalQ = myGlobalQ;
                doEmit = true;
            }
        }
    }

    if constexpr (NEAREST_ONLY) {
        if (inRange) {
            int32_t outF = -1;
            float outD2 = u.queryRadiusSq;
            if (doEmit && top.id[0] < maxSlot && top.d2[0] < u.queryRadiusSq) {
                const uint32_t f = __ldg(meshletFaceReordVerts + top.id[0]).w;
                if (f < u.faceCount) {
                    outF = static_cast<int32_t>(f);
                    outD2 = top.d2[0];
                }
            }
            nearestFace[myGlobalQ] = outF;
            if (nearestDist2) nearestDist2[myGlobalQ] = outD2;
        }
    } else {
        dvtEmitTopK(
            doEmit, globalQ, w * u.faceCount, maxSlot, u.faceCount, u.maxVtPairs,
            u.queryRadiusSq, top, meshletFaceReordVerts, pairCounts, vtPairQ, vtPairF
        );
    }
}

// Kernel 5 (Meshlet): Advance per-world step/stride counters on GPU (single-step CUDA Graph safe).
__global__ void dvt_ms_advance_state_kernel(
    uint32_t worldCount,
    uint32_t curRadiusSqBits,
    DvtWorldState* __restrict__ worldStates
) {
    const uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= worldCount) return;
    DvtWorldState& ws = worldStates[w];
    const uint32_t didDisc = ws.doDisc[ws.step & 1u];
    ws.step = ws.step + 1u;
    ws.lastRadiusSqBits = curRadiusSqBits;
    if (didDisc != 0u) {
        ws.sinceDisc = 0u;
    } else {
        ws.sinceDisc = ws.sinceDisc + 1u;
    }
}

// Build spatially coherent query clusters (<= 32 points each, split when diagonal exceeds maxDiag).
static std::vector<uint2> buildQueryClusters(
    const float* restQueryXyz,
    const std::vector<uint32_t>& queryOrder,
    float maxDiag
) {
    std::vector<uint2> spans;
    const uint32_t n = static_cast<uint32_t>(queryOrder.size());
    const float maxDiagSq = maxDiag * maxDiag;
    uint32_t off = 0u;
    while (off < n) {
        uint32_t cnt = 0u;
        float loX = DVT_FLT_MAX, loY = DVT_FLT_MAX, loZ = DVT_FLT_MAX;
        float hiX = -DVT_FLT_MAX, hiY = -DVT_FLT_MAX, hiZ = -DVT_FLT_MAX;
        while (off + cnt < n && cnt < 32u) {
            const uint32_t origQ = queryOrder[off + cnt];
            const float px = restQueryXyz[origQ * 3u + 0u];
            const float py = restQueryXyz[origQ * 3u + 1u];
            const float pz = restQueryXyz[origQ * 3u + 2u];
            const float nLoX = std::min(loX, px), nLoY = std::min(loY, py), nLoZ = std::min(loZ, pz);
            const float nHiX = std::max(hiX, px), nHiY = std::max(hiY, py), nHiZ = std::max(hiZ, pz);
            const float dx = nHiX - nLoX, dy = nHiY - nLoY, dz = nHiZ - nLoZ;
            if (maxDiag > 0.0f && cnt >= 4u && (dx * dx + dy * dy + dz * dz) > maxDiagSq) break;
            loX = nLoX; loY = nLoY; loZ = nLoZ;
            hiX = nHiX; hiY = nHiY; hiZ = nHiZ;
            ++cnt;
        }
        spans.push_back(make_uint2(off, cnt));
        off += cnt;
    }
    return spans;
}

static uint32_t pickCentralVertex(const float* xyz, uint32_t count) {
    if (count == 0u) return 0u;
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (uint32_t i = 0u; i < count; ++i) {
        sx += xyz[i * 3u + 0u];
        sy += xyz[i * 3u + 1u];
        sz += xyz[i * 3u + 2u];
    }
    const double cx = sx / count, cy = sy / count, cz = sz / count;
    uint32_t best = 0u;
    double bestD2 = std::numeric_limits<double>::max();
    for (uint32_t i = 0u; i < count; ++i) {
        const double dx = xyz[i * 3u + 0u] - cx;
        const double dy = xyz[i * 3u + 1u] - cy;
        const double dz = xyz[i * 3u + 2u] - cz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) {
            bestD2 = d2;
            best = i;
        }
    }
    return best;
}

struct DvtStandaloneBuffers {
    float*    d_targetXyz = nullptr;
    float*    d_queryXyz = nullptr;
    float*    h_targetXyz = nullptr;
    float*    h_queryXyz = nullptr;
    uint32_t* d_vtQ = nullptr;
    uint32_t* d_vtF = nullptr;
    uint32_t* d_counts = nullptr;
    uint32_t* h_counts = nullptr;
    cudaEvent_t evStart = nullptr;
    cudaEvent_t evStop = nullptr;

    ~DvtStandaloneBuffers() {
        cudaFree(d_targetXyz);
        cudaFree(d_queryXyz);
        cudaFree(d_vtQ);
        cudaFree(d_vtF);
        cudaFree(d_counts);
        if (h_targetXyz) cudaFreeHost(h_targetXyz);
        if (h_queryXyz) cudaFreeHost(h_queryXyz);
        if (h_counts) cudaFreeHost(h_counts);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    }

    bool init(size_t totalTargetVerts, size_t totalQueries, uint32_t maxVt) {
        d_targetXyz = dvtAllocDevice<float>(totalTargetVerts * 3u);
        d_queryXyz = dvtAllocDevice<float>(totalQueries * 3u);
        d_vtQ = dvtAllocDevice<uint32_t>(maxVt);
        d_vtF = dvtAllocDevice<uint32_t>(maxVt);
        d_counts = dvtAllocDevice<uint32_t>(16u); // every search zeroes the counters itself
        if (!d_targetXyz || !d_queryXyz || !d_vtQ || !d_vtF || !d_counts) return false;
        if (!dvtCudaOk(cudaHostAlloc(&h_targetXyz, std::max<size_t>(16u, totalTargetVerts * 3u * sizeof(float)), cudaHostAllocDefault)) ||
            !dvtCudaOk(cudaHostAlloc(&h_queryXyz,  std::max<size_t>(16u, totalQueries * 3u * sizeof(float)),     cudaHostAllocDefault)) ||
            !dvtCudaOk(cudaHostAlloc(&h_counts,    16u * sizeof(uint32_t),                                       cudaHostAllocDefault)) ||
            !dvtCudaOk(cudaEventCreate(&evStart)) || !dvtCudaOk(cudaEventCreate(&evStop))) {
            return false;
        }
        return true;
    }
};

} // namespace

// ============================================================================
// DirectedVtCudaEngine::Impl
// ============================================================================
struct DirectedVtCudaEngine::Impl {
    std::vector<float> restTargetXyz;
    std::vector<uint32_t> faces;
    std::vector<float> restQueryXyz;
    uint32_t targetVertexCount = 0u;
    uint32_t faceCount = 0u;
    uint32_t queryCount = 0u;
    uint32_t worldCount = 0u;
    int bvhTopK = 4;
    int deviceId = 0;
    cudaStream_t stream = nullptr;

    // Shared query spatial ordering (reused by both BVH8 and Meshlet-kNN).
    std::vector<uint32_t> hostQueryOrder;
    uint32_t* d_queryOrder = nullptr;

    // Optional per-query / per-face exclusion group IDs (shared read-only across worlds).
    // Once allocated on the first setGroups() call, device addresses remain stable until
    // detector destruction so replaying a previously captured CUDA Graph can never UAF.
    uint32_t* d_queryGroupIds = nullptr;
    uint32_t* d_faceGroupIds = nullptr;
    uint32_t* d_groupsEnabled = nullptr;
    bool groupsEnabled = false;

    // BVH8 state (shared read-only topology + per-world dynamic buffers).
    bool bvhReady = false;
    DvtBvh8Params bvhParams{};
    uint4* d_bvhFaceVertsOrdered = nullptr;
    Bvh8Node* d_bvhFaceNodes = nullptr;
    BvhBounds* d_bvhScratchA = nullptr;
    BvhBounds* d_bvhScratchB = nullptr;
    float4* d_bvhTargetPos4 = nullptr;
    float4* d_bvhWorldOrigins = nullptr;

    // Meshlet-kNN state (shared read-only topology + per-world dynamic buffers).
    bool msReady = false;
    DvtMeshletParams msParams{};
    uint32_t* d_msReordToOrigV = nullptr;
    uint32_t* d_msMeshletReordVerts = nullptr;
    uint32_t* d_msMeshletFaceCount = nullptr;
    uint32_t* d_msMeshletFacesLocal = nullptr;
    uint4* d_msMeshletFaceReordVerts = nullptr;
    uint4* d_msFaceAdj4 = nullptr;
    uint2* d_msClusterSpans = nullptr;
    float4* d_msTargetPos4 = nullptr;
    float4* d_msTargetPrevDisc4 = nullptr;
    float4* d_msQueryPrevDisc4 = nullptr;
    DvtTriBox4* d_msTriBoxes = nullptr;
    DvtBox32* d_msMeshletBoxes32 = nullptr;
    DvtBox32* d_msSuperBoxes = nullptr;
    uint4* d_msVtTopK = nullptr;
    DvtWorldState* d_msWorldStates = nullptr;

    std::unique_ptr<DvtStandaloneBuffers> standalone;

    ~Impl() {
        DvtScopedDevice guard(deviceId);
        standalone.reset();
        freeBvh8();
        freeMeshlet();
        cudaFree(d_queryGroupIds);
        cudaFree(d_faceGroupIds);
        cudaFree(d_groupsEnabled);
        cudaFree(d_queryOrder);
        if (stream) cudaStreamDestroy(stream);
    }

    void freeBvh8() {
        cudaFree(d_bvhFaceVertsOrdered); d_bvhFaceVertsOrdered = nullptr;
        cudaFree(d_bvhFaceNodes);        d_bvhFaceNodes = nullptr;
        cudaFree(d_bvhScratchA);         d_bvhScratchA = nullptr;
        cudaFree(d_bvhScratchB);         d_bvhScratchB = nullptr;
        cudaFree(d_bvhTargetPos4);       d_bvhTargetPos4 = nullptr;
        cudaFree(d_bvhWorldOrigins);     d_bvhWorldOrigins = nullptr;
        bvhReady = false;
    }

    void freeMeshlet() {
        cudaFree(d_msReordToOrigV);          d_msReordToOrigV = nullptr;
        cudaFree(d_msMeshletReordVerts);     d_msMeshletReordVerts = nullptr;
        cudaFree(d_msMeshletFaceCount);      d_msMeshletFaceCount = nullptr;
        cudaFree(d_msMeshletFacesLocal);     d_msMeshletFacesLocal = nullptr;
        cudaFree(d_msMeshletFaceReordVerts); d_msMeshletFaceReordVerts = nullptr;
        cudaFree(d_msFaceAdj4);              d_msFaceAdj4 = nullptr;
        cudaFree(d_msClusterSpans);          d_msClusterSpans = nullptr;
        cudaFree(d_msTargetPos4);            d_msTargetPos4 = nullptr;
        cudaFree(d_msTargetPrevDisc4);       d_msTargetPrevDisc4 = nullptr;
        cudaFree(d_msQueryPrevDisc4);        d_msQueryPrevDisc4 = nullptr;
        cudaFree(d_msTriBoxes);              d_msTriBoxes = nullptr;
        cudaFree(d_msMeshletBoxes32);        d_msMeshletBoxes32 = nullptr;
        cudaFree(d_msSuperBoxes);            d_msSuperBoxes = nullptr;
        cudaFree(d_msVtTopK);                d_msVtTopK = nullptr;
        cudaFree(d_msWorldStates);           d_msWorldStates = nullptr;
        msReady = false;
    }

    bool ensureQueryOrderUploaded() {
        if (d_queryOrder) return true;
        Bvh8CudaParams qLayout{};
        fcd_core_build_bvh8_layout(queryCount, queryCount, 0u, 0.0f, &qLayout, nullptr);
        hostQueryOrder.resize(queryCount);
        fcd_core_build_bvh8_order(
            restQueryXyz.data(), nullptr, queryCount,
            static_cast<int32_t>(qLayout.numLevels), hostQueryOrder.data()
        );
        d_queryOrder = dvtUploadDevice(hostQueryOrder);
        return d_queryOrder != nullptr;
    }

    bool initBvh8(uint32_t maxVtPairs, float queryRadius) {
        if (bvhReady) return true;
        if (!ensureQueryOrderUploaded()) return false;

        uint32_t totalNodes = 0u;
        fcd_core_build_bvh8_layout(faceCount, targetVertexCount, maxVtPairs, queryRadius, &bvhParams.faceU, &totalNodes);
        uint32_t scratchA = 0u, scratchB = 0u;
        fcd_core_bvh8_scratch_counts(faceCount, &scratchA, &scratchB);
        bvhParams.targetVertexCount = targetVertexCount;
        bvhParams.queryCount = queryCount;
        bvhParams.worldCount = worldCount;
        bvhParams.totalNodes = totalNodes;
        bvhParams.scratchAStride = scratchA;
        bvhParams.scratchBStride = scratchB;
        bvhParams.anchorV = pickCentralVertex(restTargetXyz.data(), targetVertexCount);

        std::vector<uint32_t> faceVertsOrdered(static_cast<size_t>(faceCount) * 4u, 0u);
        fcd_core_build_bvh8_geometry_raw(
            restTargetXyz.data(), targetVertexCount,
            faces.data(), faceCount,
            nullptr, 0u, nullptr,
            bvhParams.faceU.numLevels, 0u,
            faceVertsOrdered.data(), nullptr, nullptr, nullptr, nullptr
        );

        std::vector<uint4> fv4(faceCount);
        for (uint32_t i = 0u; i < faceCount; ++i) {
            fv4[i] = make_uint4(
                faceVertsOrdered[i * 4u + 0u],
                faceVertsOrdered[i * 4u + 1u],
                faceVertsOrdered[i * 4u + 2u],
                faceVertsOrdered[i * 4u + 3u]
            );
        }

        d_bvhFaceVertsOrdered = dvtUploadDevice(fv4);
        d_bvhFaceNodes        = dvtAllocDevice<Bvh8Node>(static_cast<size_t>(worldCount) * totalNodes);
        d_bvhScratchA         = dvtAllocDevice<BvhBounds>(static_cast<size_t>(worldCount) * scratchA);
        d_bvhScratchB         = dvtAllocDevice<BvhBounds>(static_cast<size_t>(worldCount) * scratchB);
        d_bvhTargetPos4       = dvtAllocDevice<float4>(static_cast<size_t>(worldCount) * targetVertexCount);
        d_bvhWorldOrigins     = dvtAllocDevice<float4>(worldCount);

        if (!d_bvhFaceVertsOrdered || !d_bvhFaceNodes || !d_bvhScratchA || !d_bvhScratchB ||
            !d_bvhTargetPos4 || !d_bvhWorldOrigins) {
            freeBvh8();
            return false;
        }
        bvhReady = true;
        return true;
    }

    bool initMeshlet(uint32_t maxVtPairs, float queryRadius, uint32_t highRecall) {
        if (msReady) return true;
        if (!ensureQueryOrderUploaded()) return false;

        CollisionMesh targetMesh(restTargetXyz.data(), targetVertexCount, faces.data(), faceCount);
        FcdCoreMeshletData* built = fcd_core_meshlet_build(
            restTargetXyz.data(), targetVertexCount,
            faces.data(), faceCount,
            targetMesh.edges.data(), targetMesh.edgeCount,
            targetMesh.faceEdges.data(),
            targetMesh.vertAdj8.data(),
            targetMesh.edgeAdj8.data(),
            targetMesh.compIds.data(),
            targetMesh.avgEdgeLen,
            queryRadius,
            static_cast<int32_t>(highRecall != 0u ? 1 : 0),
            0
        );
        if (!built) return false;
        const FcdCoreMeshletView v = fcd_core_meshlet_view(built);

        msParams.targetVertexCount = targetVertexCount;
        msParams.faceCount = faceCount;
        msParams.queryCount = queryCount;
        msParams.worldCount = worldCount;
        msParams.meshletCount = std::max<uint32_t>(1u, v.meshlet_count);
        msParams.numBlk = (msParams.meshletCount + 31u) >> 5u;
        msParams.numSuperBlk = (msParams.numBlk + 31u) >> 5u;
        msParams.maxVtPairs = maxVtPairs;
        msParams.stride = DVT_MS_DISC_STRIDE;

        // Pick central reordered target vertex for world-local FP16 box frame.
        const uint32_t centralOrigV = pickCentralVertex(restTargetXyz.data(), targetVertexCount);
        msParams.anchorRv = 0u;
        for (uint32_t rv = 0u; rv < targetVertexCount; ++rv) {
            if (v.reord_to_orig_v[rv] == centralOrigV) {
                msParams.anchorRv = rv;
                break;
            }
        }

        const float clusterMaxDiag = 14.0f * std::max(queryRadius, targetMesh.avgEdgeLen);
        const std::vector<uint2> clusters = buildQueryClusters(restQueryXyz.data(), hostQueryOrder, clusterMaxDiag);
        msParams.queryClusterCount = static_cast<uint32_t>(clusters.size());

        const uint32_t slotCount = msParams.meshletCount * 32u;
        std::vector<uint32_t> reordToOrigV(v.reord_to_orig_v, v.reord_to_orig_v + targetVertexCount);
        std::vector<uint32_t> meshletReordVerts(v.meshlet_reord_verts, v.meshlet_reord_verts + slotCount);
        std::vector<uint32_t> meshletFaceCount(v.meshlet_face_count, v.meshlet_face_count + msParams.meshletCount);
        std::vector<uint32_t> meshletFacesLocal(v.meshlet_faces_local, v.meshlet_faces_local + slotCount);
        std::vector<uint4> faceReordVerts(slotCount);
        std::vector<uint4> faceAdj4(slotCount);
        for (uint32_t i = 0u; i < slotCount; ++i) {
            faceReordVerts[i] = make_uint4(
                v.meshlet_face_reord_verts[i * 4u + 0u],
                v.meshlet_face_reord_verts[i * 4u + 1u],
                v.meshlet_face_reord_verts[i * 4u + 2u],
                v.meshlet_face_reord_verts[i * 4u + 3u]
            );
            faceAdj4[i] = make_uint4(
                v.face_adj4[i * 4u + 0u],
                v.face_adj4[i * 4u + 1u],
                v.face_adj4[i * 4u + 2u],
                v.face_adj4[i * 4u + 3u]
            );
        }
        fcd_core_meshlet_destroy(built);

        d_msReordToOrigV          = dvtUploadDevice(reordToOrigV);
        d_msMeshletReordVerts     = dvtUploadDevice(meshletReordVerts);
        d_msMeshletFaceCount      = dvtUploadDevice(meshletFaceCount);
        d_msMeshletFacesLocal     = dvtUploadDevice(meshletFacesLocal);
        d_msMeshletFaceReordVerts = dvtUploadDevice(faceReordVerts);
        d_msFaceAdj4              = dvtUploadDevice(faceAdj4);
        d_msClusterSpans          = dvtUploadDevice(clusters);

        const size_t W = worldCount;
        d_msTargetPos4      = dvtAllocZeroDevice<float4>(W * targetVertexCount);
        d_msTargetPrevDisc4 = dvtAllocZeroDevice<float4>(W * targetVertexCount);
        d_msQueryPrevDisc4  = dvtAllocZeroDevice<float4>(W * queryCount);
        d_msTriBoxes        = dvtAllocDevice<DvtTriBox4>(W * msParams.meshletCount * 8u);
        d_msMeshletBoxes32  = dvtAllocDevice<DvtBox32>(W * msParams.numBlk);
        d_msSuperBoxes      = dvtAllocDevice<DvtBox32>(W * msParams.numSuperBlk);
        d_msVtTopK          = dvtAllocDevice<uint4>(W * queryCount * DVT_MS_STRIDE4);
        d_msWorldStates     = dvtAllocZeroDevice<DvtWorldState>(W);

        if (!d_msReordToOrigV || !d_msMeshletReordVerts || !d_msMeshletFaceCount ||
            !d_msMeshletFacesLocal || !d_msMeshletFaceReordVerts || !d_msFaceAdj4 || !d_msClusterSpans ||
            !d_msTargetPos4 || !d_msTargetPrevDisc4 || !d_msQueryPrevDisc4 ||
            !d_msTriBoxes || !d_msMeshletBoxes32 || !d_msSuperBoxes || !d_msVtTopK || !d_msWorldStates) {
            freeMeshlet();
            return false;
        }
        if (!dvtCudaOk(cudaMemset(d_msVtTopK, 0xFF, W * queryCount * DVT_MS_STRIDE4 * sizeof(uint4)))) {
            freeMeshlet();
            return false;
        }
        msReady = true;
        return true;
    }

    void resetMeshlet(cudaStream_t targetStream) {
        if (!msReady) return;
        const size_t W = worldCount;
        (void)cudaMemsetAsync(d_msWorldStates, 0, W * sizeof(DvtWorldState), targetStream);
        (void)cudaMemsetAsync(d_msVtTopK, 0xFF, W * queryCount * DVT_MS_STRIDE4 * sizeof(uint4), targetStream);
        (void)cudaMemsetAsync(d_msQueryPrevDisc4, 0, W * queryCount * sizeof(float4), targetStream);
    }
};

// ============================================================================
// DirectedVtCudaEngine public methods
// ============================================================================
DirectedVtCudaEngine::DirectedVtCudaEngine(
    const float* restTargetXyz,
    uint32_t targetVCount,
    const uint32_t* faces,
    uint32_t fCount,
    const float* restQueryXyz,
    uint32_t qCount,
    uint32_t wCount,
    const FcdConfig& cfg
)
    : config(cfg),
      targetVertexCount(targetVCount),
      faceCount(fCount),
      queryCount(qCount),
      worldCount(wCount)
{
    if (cfg.backend != FCD_BACKEND_BVH8 && cfg.backend != FCD_BACKEND_MESHLET_KNN) return;
    if (targetVCount == 0u || fCount == 0u || qCount == 0u || wCount == 0u) return;
    // Flat output indices (w * Q + q, w * F + f) must fit in uint32_t.
    if (static_cast<uint64_t>(wCount) * qCount > UINT32_MAX) return;
    if (static_cast<uint64_t>(wCount) * fCount > UINT32_MAX) return;
    // CUDA gridDim.y limit is 65535.
    if (wCount > 65535u) return;

    config.query_radius = fcd_core_resolve_query_radius(cfg.query_radius);
    if (!std::isfinite(config.query_radius) || config.query_radius <= 0.0f) return;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    deviceId = dev;

#ifdef FCD_BVH_TOP_K
    const uint32_t bvhTopK = fcd_core_resolve_bvh_top_k(config.bvh_stride, FCD_BVH_TOP_K);
#else
    const uint32_t bvhTopK = fcd_core_resolve_bvh_top_k(config.bvh_stride, 0u);
#endif
    const uint32_t totalQueries = wCount * qCount;
    maxVtPairs = fcd_core_resolve_max_pairs(totalQueries, config.max_vt_pairs, bvhTopK);

    impl = new (std::nothrow) Impl();
    if (!impl) return;
    impl->targetVertexCount = targetVCount;
    impl->faceCount = fCount;
    impl->queryCount = qCount;
    impl->worldCount = wCount;
    impl->bvhTopK = static_cast<int>(bvhTopK);
    impl->deviceId = dev;
    impl->restTargetXyz.assign(restTargetXyz, restTargetXyz + static_cast<size_t>(targetVCount) * 3u);
    impl->faces.assign(faces, faces + static_cast<size_t>(fCount) * 3u);
    impl->restQueryXyz.assign(restQueryXyz, restQueryXyz + static_cast<size_t>(qCount) * 3u);

    if (!dvtCudaOk(cudaStreamCreateWithFlags(&impl->stream, cudaStreamNonBlocking))) {
        delete impl;
        impl = nullptr;
        return;
    }

    // Init fills the buffers on the default stream, which a nonblocking stream does not wait for.
    const bool ok = (config.backend == FCD_BACKEND_BVH8)
        ? impl->initBvh8(maxVtPairs, config.query_radius)
        : impl->initMeshlet(maxVtPairs, config.query_radius, config.meshlet_high_recall);
    if (!ok || !dvtCudaOk(cudaStreamSynchronize(nullptr))) {
        delete impl;
        impl = nullptr;
        return;
    }
    valid = true;
}

DirectedVtCudaEngine::~DirectedVtCudaEngine() {
    delete impl;
    impl = nullptr;
}

void DirectedVtCudaEngine::setBackend(FcdBackend backend) {
    if (!valid || !impl) return;
    if (backend != FCD_BACKEND_BVH8 && backend != FCD_BACKEND_MESHLET_KNN) return;
    if (backend == config.backend) return;
    DvtScopedDevice guard(deviceId);
    if (!guard.ok) return;
    const bool ok = (backend == FCD_BACKEND_BVH8)
        ? impl->initBvh8(maxVtPairs, config.query_radius)
        : impl->initMeshlet(maxVtPairs, config.query_radius, config.meshlet_high_recall);
    if (!ok || !dvtCudaOk(cudaStreamSynchronize(nullptr))) return;
    config.backend = backend;
    if (backend == FCD_BACKEND_MESHLET_KNN) {
        impl->resetMeshlet(impl->stream);
        (void)cudaStreamSynchronize(impl->stream);
    }
}

void DirectedVtCudaEngine::reset() {
    if (!valid || !impl) return;
    DvtScopedDevice guard(deviceId);
    if (!guard.ok) return;
    foundVt = 0u;
    if (impl->msReady) {
        impl->resetMeshlet(impl->stream);
        (void)cudaStreamSynchronize(impl->stream);
    }
}

int32_t DirectedVtCudaEngine::setGroups(const uint32_t* queryGroupIds, const uint32_t* faceGroupIds) {
    if (!valid || !impl) return -1;
    if ((queryGroupIds == nullptr) != (faceGroupIds == nullptr)) return -1;
    DvtScopedDevice guard(deviceId);
    if (!guard.ok) return -1;

    if (queryGroupIds == nullptr) {
        // Keep previously allocated device buffers alive at their stable addresses so any
        // previously captured CUDA Graph replays safely with filtering disabled (no UAF).
        // Synchronize impl->stream before returning so nonblocking caller streams observe
        // the cleared flag immediately.
        if (impl->d_groupsEnabled) {
            const uint32_t zero = 0u;
            if (!dvtCudaOk(cudaMemcpyAsync(impl->d_groupsEnabled, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice, impl->stream))) {
                return -1;
            }
        }
        impl->groupsEnabled = false;
        foundVt = 0u;
        if (impl->msReady) {
            impl->resetMeshlet(impl->stream);
        }
        if (!dvtCudaOk(cudaStreamSynchronize(impl->stream))) return -1;
        return 0;
    }

    if (!impl->d_queryGroupIds) {
        uint32_t* newQ = dvtAllocDevice<uint32_t>(queryCount);
        uint32_t* newF = dvtAllocDevice<uint32_t>(faceCount);
        uint32_t* newE = dvtAllocDevice<uint32_t>(1u);
        if (!newQ || !newF || !newE) {
            cudaFree(newQ);
            cudaFree(newF);
            cudaFree(newE);
            return -1;
        }
        impl->d_queryGroupIds = newQ;
        impl->d_faceGroupIds  = newF;
        impl->d_groupsEnabled = newE;
    }

    const uint32_t one = 1u;
    if (!dvtCudaOk(cudaMemcpyAsync(impl->d_queryGroupIds, queryGroupIds, static_cast<size_t>(queryCount) * sizeof(uint32_t), cudaMemcpyHostToDevice, impl->stream)) ||
        !dvtCudaOk(cudaMemcpyAsync(impl->d_faceGroupIds,  faceGroupIds,  static_cast<size_t>(faceCount)  * sizeof(uint32_t), cudaMemcpyHostToDevice, impl->stream)) ||
        !dvtCudaOk(cudaMemcpyAsync(impl->d_groupsEnabled, &one, sizeof(uint32_t), cudaMemcpyHostToDevice, impl->stream))) {
        return -1;
    }

    impl->groupsEnabled = true;
    foundVt = 0u;
    if (impl->msReady) {
        impl->resetMeshlet(impl->stream);
    }
    if (!dvtCudaOk(cudaStreamSynchronize(impl->stream))) return -1;
    return 0;
}

int32_t DirectedVtCudaEngine::encodeDetect(
    const float* d_targetXyz,
    const float* d_queryXyz,
    const uint8_t* d_activeQueries,
    float queryRadius,
    uint32_t* d_vtQ,
    uint32_t* d_vtF,
    uint32_t* d_counters,
    uint32_t overrideMaxVt,
    cudaStream_t stream
) {
    if (!valid || !impl || !d_targetXyz || !d_queryXyz || !d_vtQ || !d_vtF || !d_counters) {
        return -1;
    }
    const float qR = (queryRadius > 0.0f) ? queryRadius : config.query_radius;
    if (!std::isfinite(qR) || qR <= 0.0f) return -1;
    const uint32_t vtCap = (overrideMaxVt > 0u) ? overrideMaxVt : maxVtPairs;

    if (config.backend == FCD_BACKEND_BVH8) {
        if (!impl->bvhReady) return -1;
        DvtBvh8Params p = impl->bvhParams;
        p.faceU.queryRadius = qR;
        p.faceU.queryRadiusSq = qR * qR;
        p.faceU.maxPairs = vtCap;

        const uint32_t faceTg = (faceCount + 511u) / 512u;
        const uint32_t vertTg = (targetVertexCount + 511u) / 512u;
        const dim3 bottomGrid(faceTg + vertTg, worldCount, 1u);
        dvt_bvh8_refit_bottom_kernel<<<bottomGrid, 512, 0, stream>>>(
            p, d_targetXyz, impl->d_bvhFaceVertsOrdered,
            impl->d_bvhFaceNodes, impl->d_bvhScratchA,
            impl->d_bvhTargetPos4, impl->d_bvhWorldOrigins,
            d_counters
        );

        BvhBounds* curIn = impl->d_bvhScratchA;
        BvhBounds* curOut = impl->d_bvhScratchB;
        uint32_t inStride = p.scratchAStride;
        uint32_t outStride = p.scratchBStride;
        for (uint32_t lvl = 3u; lvl < p.faceU.numLevels; lvl += 3u) {
            const uint32_t inCount = p.faceU.levelCount[lvl - 1u];
            const uint32_t groups = (inCount + 511u) / 512u;
            const dim3 upperGrid(std::max<uint32_t>(1u, groups), worldCount, 1u);
            dvt_bvh8_refit_upper_kernel<<<upperGrid, 512, 0, stream>>>(
                p, lvl, inCount, inStride, outStride,
                curIn, impl->d_bvhFaceNodes, curOut, impl->d_bvhWorldOrigins
            );
            std::swap(curIn, curOut);
            std::swap(inStride, outStride);
        }

        const dim3 queryGrid((queryCount + 127u) / 128u, worldCount, 1u);
        const bool boxTest = (qR < FCD_BVH8_BOX_TEST_RADIUS);
        auto launchQ = [&](auto topKTag) {
            constexpr int K = decltype(topKTag)::value;
            const uint32_t* qGrp = impl->groupsEnabled ? impl->d_queryGroupIds : nullptr;
            const uint32_t* fGrp = impl->groupsEnabled ? impl->d_faceGroupIds  : nullptr;
            const uint32_t* gEn  = impl->groupsEnabled ? impl->d_groupsEnabled : nullptr;
            if (boxTest) {
                dvt_bvh8_query_kernel<K, true><<<queryGrid, 128, 0, stream>>>(
                    p, d_queryXyz, d_activeQueries, impl->d_queryOrder,
                    qGrp, fGrp, gEn,
                    impl->d_bvhTargetPos4, impl->d_bvhFaceVertsOrdered,
                    impl->d_bvhFaceNodes, impl->d_bvhWorldOrigins,
                    d_counters, d_vtQ, d_vtF
                );
            } else {
                dvt_bvh8_query_kernel<K, false><<<queryGrid, 128, 0, stream>>>(
                    p, d_queryXyz, d_activeQueries, impl->d_queryOrder,
                    qGrp, fGrp, gEn,
                    impl->d_bvhTargetPos4, impl->d_bvhFaceVertsOrdered,
                    impl->d_bvhFaceNodes, impl->d_bvhWorldOrigins,
                    d_counters, d_vtQ, d_vtF
                );
            }
        };
        if (impl->bvhTopK >= 16) {
            launchQ(std::integral_constant<int, 16>{});
        } else if (impl->bvhTopK >= 8) {
            launchQ(std::integral_constant<int, 8>{});
        } else {
            launchQ(std::integral_constant<int, 4>{});
        }
        return dvtCudaOk(cudaGetLastError()) ? 1 : -1;
    }

    // FCD_BACKEND_MESHLET_KNN
    if (!impl->msReady) return -1;
    DvtMeshletParams u = impl->msParams;
    u.maxVtPairs = vtCap;
    u.queryRadiusSq = qR * qR;
    const bool highRecall = (config.meshlet_high_recall != 0u);
    const float discScale = highRecall ? 1.50f : 1.25f;
    const float cflStepScale = highRecall ? 0.35f : 0.45f;
    const float cflCumScale  = highRecall ? 0.25f : 0.45f;
    u.discRadiusSq = (qR * discScale) * (qR * discScale);
    u.cflStepSq    = (qR * cflStepScale) * (qR * cflStepScale);
    u.cflCumSq     = (qR * cflCumScale) * (qR * cflCumScale);

    const uint32_t maxGatherN = std::max(targetVertexCount, queryCount);
    const dim3 gatherGrid(std::max<uint32_t>(1u, (maxGatherN + 255u) / 256u), worldCount, 1u);
    dvt_ms_gather_cfl_kernel<<<gatherGrid, 256, 0, stream>>>(
        u, d_targetXyz, d_queryXyz, d_activeQueries,
        impl->d_msReordToOrigV, impl->d_queryOrder,
        impl->d_msTargetPos4, impl->d_msTargetPrevDisc4,
        impl->d_msQueryPrevDisc4,
        impl->d_msWorldStates, d_counters
    );

    const dim3 boxGrid(std::max<uint32_t>(1u, u.numBlk), worldCount, 1u);
    dvt_ms_build_boxes_kernel<<<boxGrid, 256, 0, stream>>>(
        u, impl->d_msMeshletReordVerts, impl->d_msMeshletFaceCount,
        impl->d_msMeshletFacesLocal, impl->d_msTargetPos4, impl->d_msTargetPrevDisc4,
        impl->d_msTriBoxes, impl->d_msMeshletBoxes32, impl->d_msSuperBoxes,
        impl->d_msWorldStates
    );

    const dim3 discGrid(
        std::max<uint32_t>(1u, (u.queryClusterCount + DVT_MS_VT_SG_PER_TG - 1u) / DVT_MS_VT_SG_PER_TG),
        worldCount, 1u
    );
    const uint32_t* qGrp = impl->groupsEnabled ? impl->d_queryGroupIds : nullptr;
    const uint32_t* fGrp = impl->groupsEnabled ? impl->d_faceGroupIds  : nullptr;
    const uint32_t* gEn  = impl->groupsEnabled ? impl->d_groupsEnabled : nullptr;
    const dim3 reuseGrid(
        std::max<uint32_t>(1u, (queryCount + DVT_MS_REUSE_TG_SIZE - 1u) / DVT_MS_REUSE_TG_SIZE),
        worldCount, 1u
    );
    if (impl->groupsEnabled) {
        dvt_ms_query_vt_kernel<false, true><<<discGrid, DVT_MS_VT_SG_PER_TG * 32u, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_msQueryPrevDisc4,
            impl->d_msClusterSpans, impl->d_queryOrder,
            qGrp, fGrp, gEn,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msTriBoxes, impl->d_msMeshletBoxes32, impl->d_msSuperBoxes,
            impl->d_msVtTopK, impl->d_msWorldStates,
            d_counters, d_vtQ, d_vtF, nullptr, nullptr
        );
        dvt_ms_reuse_vt_kernel<false, true><<<reuseGrid, DVT_MS_REUSE_TG_SIZE, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_queryOrder,
            qGrp, fGrp, gEn,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msVtTopK, impl->d_msWorldStates,
            d_counters, d_vtQ, d_vtF, nullptr, nullptr
        );
    } else {
        dvt_ms_query_vt_kernel<false, false><<<discGrid, DVT_MS_VT_SG_PER_TG * 32u, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_msQueryPrevDisc4,
            impl->d_msClusterSpans, impl->d_queryOrder,
            nullptr, nullptr, nullptr,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msTriBoxes, impl->d_msMeshletBoxes32, impl->d_msSuperBoxes,
            impl->d_msVtTopK, impl->d_msWorldStates,
            d_counters, d_vtQ, d_vtF, nullptr, nullptr
        );
        dvt_ms_reuse_vt_kernel<false, false><<<reuseGrid, DVT_MS_REUSE_TG_SIZE, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_queryOrder,
            nullptr, nullptr, nullptr,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msVtTopK, impl->d_msWorldStates,
            d_counters, d_vtQ, d_vtF, nullptr, nullptr
        );
    }

    uint32_t curRadiusSqBits = 0u;
    std::memcpy(&curRadiusSqBits, &u.queryRadiusSq, sizeof(uint32_t));
    const uint32_t advBlocks = std::max<uint32_t>(1u, (worldCount + 255u) / 256u);
    dvt_ms_advance_state_kernel<<<advBlocks, 256, 0, stream>>>(
        worldCount, curRadiusSqBits, impl->d_msWorldStates
    );

    return dvtCudaOk(cudaGetLastError()) ? 1 : -1;
}

int32_t DirectedVtCudaEngine::encodeDetectNearest(
    const float* d_targetXyz,
    const float* d_queryXyz,
    const uint8_t* d_activeQueries,
    float queryRadius,
    int32_t* d_nearestFace,
    float* d_nearestDist2,
    cudaStream_t stream
) {
    if (!valid || !impl || !d_targetXyz || !d_queryXyz || !d_nearestFace) {
        return -1;
    }
    const float qR = (queryRadius > 0.0f) ? queryRadius : config.query_radius;
    if (!std::isfinite(qR) || qR <= 0.0f) return -1;

    if (config.backend == FCD_BACKEND_BVH8) {
        if (!impl->bvhReady) return -1;
        DvtBvh8Params p = impl->bvhParams;
        p.faceU.queryRadius = qR;
        p.faceU.queryRadiusSq = qR * qR;
        p.faceU.maxPairs = 0u;

        const uint32_t faceTg = (faceCount + 511u) / 512u;
        const uint32_t vertTg = (targetVertexCount + 511u) / 512u;
        const dim3 bottomGrid(faceTg + vertTg, worldCount, 1u);
        dvt_bvh8_refit_bottom_kernel<<<bottomGrid, 512, 0, stream>>>(
            p, d_targetXyz, impl->d_bvhFaceVertsOrdered,
            impl->d_bvhFaceNodes, impl->d_bvhScratchA,
            impl->d_bvhTargetPos4, impl->d_bvhWorldOrigins,
            nullptr
        );

        BvhBounds* curIn = impl->d_bvhScratchA;
        BvhBounds* curOut = impl->d_bvhScratchB;
        uint32_t inStride = p.scratchAStride;
        uint32_t outStride = p.scratchBStride;
        for (uint32_t lvl = 3u; lvl < p.faceU.numLevels; lvl += 3u) {
            const uint32_t inCount = p.faceU.levelCount[lvl - 1u];
            const uint32_t groups = (inCount + 511u) / 512u;
            const dim3 upperGrid(std::max<uint32_t>(1u, groups), worldCount, 1u);
            dvt_bvh8_refit_upper_kernel<<<upperGrid, 512, 0, stream>>>(
                p, lvl, inCount, inStride, outStride,
                curIn, impl->d_bvhFaceNodes, curOut, impl->d_bvhWorldOrigins
            );
            std::swap(curIn, curOut);
            std::swap(inStride, outStride);
        }

        const dim3 queryGrid((queryCount + 127u) / 128u, worldCount, 1u);
        const bool boxTest = (qR < FCD_BVH8_BOX_TEST_RADIUS);
        const uint32_t* qGrp = impl->groupsEnabled ? impl->d_queryGroupIds : nullptr;
        const uint32_t* fGrp = impl->groupsEnabled ? impl->d_faceGroupIds  : nullptr;
        const uint32_t* gEn  = impl->groupsEnabled ? impl->d_groupsEnabled : nullptr;
        if (boxTest) {
            dvt_bvh8_query_nearest_kernel<true><<<queryGrid, 128, 0, stream>>>(
                p, d_queryXyz, d_activeQueries, impl->d_queryOrder,
                qGrp, fGrp, gEn,
                impl->d_bvhTargetPos4, impl->d_bvhFaceVertsOrdered,
                impl->d_bvhFaceNodes, impl->d_bvhWorldOrigins,
                d_nearestFace, d_nearestDist2
            );
        } else {
            dvt_bvh8_query_nearest_kernel<false><<<queryGrid, 128, 0, stream>>>(
                p, d_queryXyz, d_activeQueries, impl->d_queryOrder,
                qGrp, fGrp, gEn,
                impl->d_bvhTargetPos4, impl->d_bvhFaceVertsOrdered,
                impl->d_bvhFaceNodes, impl->d_bvhWorldOrigins,
                d_nearestFace, d_nearestDist2
            );
        }
        return dvtCudaOk(cudaGetLastError()) ? 1 : -1;
    }

    // FCD_BACKEND_MESHLET_KNN
    if (!impl->msReady) return -1;
    DvtMeshletParams u = impl->msParams;
    u.maxVtPairs = 0u;
    u.queryRadiusSq = qR * qR;
    const bool highRecall = (config.meshlet_high_recall != 0u);
    const float discScale = highRecall ? 1.50f : 1.25f;
    const float cflStepScale = highRecall ? 0.35f : 0.45f;
    const float cflCumScale  = highRecall ? 0.25f : 0.45f;
    u.discRadiusSq = (qR * discScale) * (qR * discScale);
    u.cflStepSq    = (qR * cflStepScale) * (qR * cflStepScale);
    u.cflCumSq     = (qR * cflCumScale) * (qR * cflCumScale);

    const uint32_t maxGatherN = std::max(targetVertexCount, queryCount);
    const dim3 gatherGrid(std::max<uint32_t>(1u, (maxGatherN + 255u) / 256u), worldCount, 1u);
    dvt_ms_gather_cfl_kernel<<<gatherGrid, 256, 0, stream>>>(
        u, d_targetXyz, d_queryXyz, d_activeQueries,
        impl->d_msReordToOrigV, impl->d_queryOrder,
        impl->d_msTargetPos4, impl->d_msTargetPrevDisc4,
        impl->d_msQueryPrevDisc4,
        impl->d_msWorldStates, nullptr
    );

    const dim3 boxGrid(std::max<uint32_t>(1u, u.numBlk), worldCount, 1u);
    dvt_ms_build_boxes_kernel<<<boxGrid, 256, 0, stream>>>(
        u, impl->d_msMeshletReordVerts, impl->d_msMeshletFaceCount,
        impl->d_msMeshletFacesLocal, impl->d_msTargetPos4, impl->d_msTargetPrevDisc4,
        impl->d_msTriBoxes, impl->d_msMeshletBoxes32, impl->d_msSuperBoxes,
        impl->d_msWorldStates
    );

    const dim3 discGrid(
        std::max<uint32_t>(1u, (u.queryClusterCount + DVT_MS_VT_SG_PER_TG - 1u) / DVT_MS_VT_SG_PER_TG),
        worldCount, 1u
    );
    const uint32_t* qGrp = impl->groupsEnabled ? impl->d_queryGroupIds : nullptr;
    const uint32_t* fGrp = impl->groupsEnabled ? impl->d_faceGroupIds  : nullptr;
    const uint32_t* gEn  = impl->groupsEnabled ? impl->d_groupsEnabled : nullptr;
    const dim3 reuseGrid(
        std::max<uint32_t>(1u, (queryCount + DVT_MS_REUSE_TG_SIZE - 1u) / DVT_MS_REUSE_TG_SIZE),
        worldCount, 1u
    );
    if (impl->groupsEnabled) {
        dvt_ms_query_vt_kernel<true, true><<<discGrid, DVT_MS_VT_SG_PER_TG * 32u, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_msQueryPrevDisc4,
            impl->d_msClusterSpans, impl->d_queryOrder,
            qGrp, fGrp, gEn,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msTriBoxes, impl->d_msMeshletBoxes32, impl->d_msSuperBoxes,
            impl->d_msVtTopK, impl->d_msWorldStates,
            nullptr, nullptr, nullptr, d_nearestFace, d_nearestDist2
        );
        dvt_ms_reuse_vt_kernel<true, true><<<reuseGrid, DVT_MS_REUSE_TG_SIZE, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_queryOrder,
            qGrp, fGrp, gEn,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msVtTopK, impl->d_msWorldStates,
            nullptr, nullptr, nullptr, d_nearestFace, d_nearestDist2
        );
    } else {
        dvt_ms_query_vt_kernel<true, false><<<discGrid, DVT_MS_VT_SG_PER_TG * 32u, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_msQueryPrevDisc4,
            impl->d_msClusterSpans, impl->d_queryOrder,
            nullptr, nullptr, nullptr,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msTriBoxes, impl->d_msMeshletBoxes32, impl->d_msSuperBoxes,
            impl->d_msVtTopK, impl->d_msWorldStates,
            nullptr, nullptr, nullptr, d_nearestFace, d_nearestDist2
        );
        dvt_ms_reuse_vt_kernel<true, false><<<reuseGrid, DVT_MS_REUSE_TG_SIZE, 0, stream>>>(
            u, impl->d_msTargetPos4, d_queryXyz, d_activeQueries, impl->d_queryOrder,
            nullptr, nullptr, nullptr,
            impl->d_msMeshletFaceReordVerts, impl->d_msFaceAdj4,
            impl->d_msVtTopK, impl->d_msWorldStates,
            nullptr, nullptr, nullptr, d_nearestFace, d_nearestDist2
        );
    }

    uint32_t curRadiusSqBits = 0u;
    std::memcpy(&curRadiusSqBits, &u.queryRadiusSq, sizeof(uint32_t));
    const uint32_t advBlocks = std::max<uint32_t>(1u, (worldCount + 255u) / 256u);
    dvt_ms_advance_state_kernel<<<advBlocks, 256, 0, stream>>>(
        worldCount, curRadiusSqBits, impl->d_msWorldStates
    );

    return dvtCudaOk(cudaGetLastError()) ? 1 : -1;
}

int32_t DirectedVtCudaEngine::detectRaw(
    const float* targetXyz,
    const float* queryXyz,
    float queryRadius,
    uint32_t* outVtQ,
    uint32_t* outVtF,
    FcdDetectStats* outStats
) {
    foundVt = 0u;
    if (!valid || !impl || !targetXyz || !queryXyz) return -1;
    DvtScopedDevice guard(deviceId);
    if (!guard.ok) return -1;

    const size_t totalTargetVerts = static_cast<size_t>(worldCount) * targetVertexCount;
    const size_t totalQueries = static_cast<size_t>(worldCount) * queryCount;
    if (!impl->standalone) {
        std::unique_ptr<DvtStandaloneBuffers> fresh(new (std::nothrow) DvtStandaloneBuffers());
        if (!fresh || !fresh->init(totalTargetVerts, totalQueries, maxVtPairs)) {
            if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
            return -1;
        }
        impl->standalone = std::move(fresh);
    }
    auto& io = *impl->standalone;
    const size_t targetBytes = totalTargetVerts * 3u * sizeof(float);
    const size_t queryBytes = totalQueries * 3u * sizeof(float);

    std::memcpy(io.h_targetXyz, targetXyz, targetBytes);
    std::memcpy(io.h_queryXyz, queryXyz, queryBytes);
    if (!dvtCudaOk(cudaMemcpyAsync(io.d_targetXyz, io.h_targetXyz, targetBytes, cudaMemcpyHostToDevice, impl->stream)) ||
        !dvtCudaOk(cudaMemcpyAsync(io.d_queryXyz,  io.h_queryXyz,  queryBytes,  cudaMemcpyHostToDevice, impl->stream))) {
        return -1;
    }

    cudaEventRecord(io.evStart, impl->stream);
    const int32_t encoded = encodeDetect(
        io.d_targetXyz, io.d_queryXyz, nullptr,
        queryRadius, io.d_vtQ, io.d_vtF, io.d_counts,
        0u, impl->stream
    );
    if (encoded < 0) return -1;
    cudaEventRecord(io.evStop, impl->stream);
    cudaMemcpyAsync(io.h_counts, io.d_counts, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, impl->stream);
    if (!dvtCudaOk(cudaStreamSynchronize(impl->stream))) return -1;

    float elapsedMs = 0.0f;
    cudaEventElapsedTime(&elapsedMs, io.evStart, io.evStop);

    foundVt = io.h_counts[0];
    const uint32_t vtCnt = std::min(foundVt, maxVtPairs);
    if (outVtQ && outVtF && vtCnt > 0u) {
        cudaMemcpyAsync(outVtQ, io.d_vtQ, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, impl->stream);
        cudaMemcpyAsync(outVtF, io.d_vtF, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, impl->stream);
        if (!dvtCudaOk(cudaStreamSynchronize(impl->stream))) return -1;
    }

    if (outStats) {
        outStats->vt_count = vtCnt;
        outStats->ee_count = 0u;
        outStats->gpu_ms = static_cast<double>(elapsedMs);
    }
    return 0;
}

} // namespace fcd
