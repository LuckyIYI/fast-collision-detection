#include "fcd_internal.cuh"
#include "fcd_core.h"

namespace fcd {

// Hardware IEEE-754 directed FP32->FP16 rounding: strictly conservative bounds
// (`float(roundDownHalf(x)) <= x` and `float(roundUpHalf(x)) >= x` for all finite cloth coords).
__device__ __forceinline__ __half roundDownHalf(float v) {
    return __float2half_rd(v);
}

__device__ __forceinline__ __half roundUpHalf(float v) {
    return __float2half_ru(v);
}

__device__ __forceinline__ __half2 roundDownHalf2(float a, float b) {
    return __halves2half2(__float2half_rd(a), __float2half_rd(b));
}

__device__ __forceinline__ __half2 roundUpHalf2(float a, float b) {
    return __halves2half2(__float2half_ru(a), __float2half_ru(b));
}

__device__ __forceinline__ float bvhTriDistSq(float3 a, float3 b, float3 c, float3 p) {
    return fcd_tri_dist_sq(a, b, c, p);
}

// Largest exponent field of the given components: 0x7f800000 iff one of them is NaN or Inf.
__device__ __forceinline__ uint32_t bvhExpMax(float4 a, float4 b) {
    const uint32_t e = 0x7f800000u;
    return max(max(max(__float_as_uint(a.x) & e, __float_as_uint(a.y) & e), __float_as_uint(a.z) & e),
               max(max(__float_as_uint(b.x) & e, __float_as_uint(b.y) & e), __float_as_uint(b.z) & e));
}

__device__ __forceinline__ float bvhTriDistSqBounded(float3 a, float3 b, float3 c, float3 p, float r2) {
    return fcd_tri_dist_sq_bounded(a, b, c, p, r2);
}

__device__ __forceinline__ float bvhEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA, float3 p2, float3 q2
) {
    return fcd_edge_dist_sq_bvh(p1, d1, a, invA, p2, q2);
}

// Each node buffer holds the compact tree, then one node-sized slot starting with the frame origin
// (one float4), then a second compact tree with the same bounds relative to that origin.
// Far from zero an FP16 ULP approaches the query radius; refit fills the relative tree when the
// origin is nonzero.
__device__ __forceinline__ size_t bvh8FrameSlot(const Bvh8CudaParams& u) {
    // Static indices: a dynamic one would copy the kernel parameters to local memory.
    uint32_t total = 0u;
    #pragma unroll
    for (uint32_t lvl = 0u; lvl < 8u; ++lvl) {
        if (lvl + 1u == u.numLevels) total = u.levelOffset[lvl] + u.levelCount[lvl];
    }
    return static_cast<size_t>(total) * (sizeof(Bvh8Node) / sizeof(float4));
}

// Metal bvh8StoreCompact with an origin. Directed FP32 subtraction keeps the FP16 bounds conservative.
__device__ __forceinline__ void bvh8StoreRelative(
    Bvh8Node& dst, const float3* sLo, const float3* sHi, uint32_t base, float3 o
) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float3 lo0 = sLo[base + 2u * i], lo1 = sLo[base + 2u * i + 1u];
        const float3 hi0 = sHi[base + 2u * i], hi1 = sHi[base + 2u * i + 1u];
        dst.minX[i] = roundDownHalf2(__fsub_rd(lo0.x, o.x), __fsub_rd(lo1.x, o.x));
        dst.minY[i] = roundDownHalf2(__fsub_rd(lo0.y, o.y), __fsub_rd(lo1.y, o.y));
        dst.minZ[i] = roundDownHalf2(__fsub_rd(lo0.z, o.z), __fsub_rd(lo1.z, o.z));
        dst.maxX[i] = roundUpHalf2(__fsub_ru(hi0.x, o.x), __fsub_ru(hi1.x, o.x));
        dst.maxY[i] = roundUpHalf2(__fsub_ru(hi0.y, o.y), __fsub_ru(hi1.y, o.y));
        dst.maxZ[i] = roundUpHalf2(__fsub_ru(hi0.z, o.z), __fsub_ru(hi1.z, o.z));
    }
}

__device__ __forceinline__ void bvh8PackNode(
    Bvh8Node& dst,
    const float3* sLo,
    const float3* sHi,
    uint32_t base,
    float3& outLo,
    float3& outHi,
    float3 origin,
    Bvh8Node* local
) {
    if (local) bvh8StoreRelative(*local, sLo, sHi, base, origin);
    const float3 lo0 = sLo[base + 0u], hi0 = sHi[base + 0u];
    const float3 lo1 = sLo[base + 1u], hi1 = sHi[base + 1u];
    const float3 lo2 = sLo[base + 2u], hi2 = sHi[base + 2u];
    const float3 lo3 = sLo[base + 3u], hi3 = sHi[base + 3u];
    const float3 lo4 = sLo[base + 4u], hi4 = sHi[base + 4u];
    const float3 lo5 = sLo[base + 5u], hi5 = sHi[base + 5u];
    const float3 lo6 = sLo[base + 6u], hi6 = sHi[base + 6u];
    const float3 lo7 = sLo[base + 7u], hi7 = sHi[base + 7u];

    dst.minX[0] = roundDownHalf2(lo0.x, lo1.x);
    dst.minX[1] = roundDownHalf2(lo2.x, lo3.x);
    dst.minX[2] = roundDownHalf2(lo4.x, lo5.x);
    dst.minX[3] = roundDownHalf2(lo6.x, lo7.x);

    dst.minY[0] = roundDownHalf2(lo0.y, lo1.y);
    dst.minY[1] = roundDownHalf2(lo2.y, lo3.y);
    dst.minY[2] = roundDownHalf2(lo4.y, lo5.y);
    dst.minY[3] = roundDownHalf2(lo6.y, lo7.y);

    dst.minZ[0] = roundDownHalf2(lo0.z, lo1.z);
    dst.minZ[1] = roundDownHalf2(lo2.z, lo3.z);
    dst.minZ[2] = roundDownHalf2(lo4.z, lo5.z);
    dst.minZ[3] = roundDownHalf2(lo6.z, lo7.z);

    dst.maxX[0] = roundUpHalf2(hi0.x, hi1.x);
    dst.maxX[1] = roundUpHalf2(hi2.x, hi3.x);
    dst.maxX[2] = roundUpHalf2(hi4.x, hi5.x);
    dst.maxX[3] = roundUpHalf2(hi6.x, hi7.x);

    dst.maxY[0] = roundUpHalf2(hi0.y, hi1.y);
    dst.maxY[1] = roundUpHalf2(hi2.y, hi3.y);
    dst.maxY[2] = roundUpHalf2(hi4.y, hi5.y);
    dst.maxY[3] = roundUpHalf2(hi6.y, hi7.y);

    dst.maxZ[0] = roundUpHalf2(hi0.z, hi1.z);
    dst.maxZ[1] = roundUpHalf2(hi2.z, hi3.z);
    dst.maxZ[2] = roundUpHalf2(hi4.z, hi5.z);
    dst.maxZ[3] = roundUpHalf2(hi6.z, hi7.z);

    const float3 aLo = f3_min(f3_min(lo0, lo1), f3_min(lo2, lo3));
    const float3 bLo = f3_min(f3_min(lo4, lo5), f3_min(lo6, lo7));
    const float3 aHi = f3_max(f3_max(hi0, hi1), f3_max(hi2, hi3));
    const float3 bHi = f3_max(f3_max(hi4, hi5), f3_max(hi6, hi7));
    outLo = f3_min(aLo, bLo);
    outHi = f3_max(aHi, bHi);
}

// ---------- Kernel 1: 512 threads/block builds L0 (64) + L1 (8) + L2 (1) + packs pos4 ----------
// Dynamic levelOffset indexing (and the face/edge parameter select in refit) takes the address of these
// read-only parameters.
// Keep them in grid parameter storage instead of making a per-thread local copy.
// __grid_constant__ requires CUDA 11.7+ and compute capability 7.0+.
#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 11) || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7)) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define FCD_BVH_GRID_CONSTANT __grid_constant__
#else
#define FCD_BVH_GRID_CONSTANT
#endif

__device__ __forceinline__ bool bvh8JustRecovered(float3 p, float4 prev) {
    return f3_non_finite(make_float3(prev.x, prev.y, prev.z)) && !f3_non_finite(p);
}

// A vertex that has just become finite has no usable motion. It counts as still, so the swept pass keeps
// its current position instead of extrapolating to NaN or infinity.
__device__ __forceinline__ float3 bvh8StepMotion(float3 p, float4 prev) {
    return bvh8JustRecovered(p, prev) ? make_float3(0.0f, 0.0f, 0.0f)
                                      : f3_sub(p, make_float3(prev.x, prev.y, prev.z));
}

template <bool SWEPT, bool FULL_LOOKAHEAD = false>
__global__ void bvh8_refit_both_bottom_kernel(
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams faceU,
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams edgeU,
    const float* __restrict__ pos,
    const float4* __restrict__ prevPos4,
    const uint4* __restrict__ faceVertsOrdered,
    const uint4* __restrict__ edgeVertsOrdered,
    Bvh8Node* __restrict__ faceNodes,
    Bvh8Node* __restrict__ edgeNodes,
    BvhBounds* __restrict__ faceScratchOut,
    BvhBounds* __restrict__ edgeScratchOut,
    float4* __restrict__ pos4Out,
    float4* __restrict__ predPos4Out,
    uint32_t* __restrict__ fastFlag,
    uint32_t* __restrict__ pairCounts
) {
    waitForStream();
    const bool isSecondPass = (faceU.predictScale < 0.0f);
    if ((faceU.predictScale <= 0.0f) && fastFlag && (*fastFlag == 0u)) return;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    if (!isSecondPass && tgId == 0u && lid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }

    const uint32_t fTg = (faceU.primCount + 511u) >> 9u;
    const uint32_t eTg = (edgeU.primCount + 511u) >> 9u;

    if (tgId >= fTg + eTg) {
        const uint32_t v = (tgId - fTg - eTg) * 512u + lid;
        if (v < faceU.vertexCount) {
            const uint32_t o = v * 3u;
            const float3 p = make_float3(__ldg(pos + o), __ldg(pos + o + 1u), __ldg(pos + o + 2u));
            if (!isSecondPass && pos4Out) {
                pos4Out[v] = make_float4(p.x, p.y, p.z, 0.0f);
            }
            if constexpr (SWEPT) {
                const bool currentPoseSecondPass = isSecondPass && (fabsf(faceU.predictScale) < 1.0e-20f);
                const float pScale = currentPoseSecondPass ? 0.0f : fabsf(faceU.predictScale);
                if (pScale > 0.0f) {
                    const float4 prev = __ldg(prevPos4 + v);
                    const float3 dv = bvh8StepMotion(p, prev);
                    const float3 pEval = f3_fma(dv, pScale, p);
                    predPos4Out[v] = make_float4(pEval.x, pEval.y, pEval.z, 0.0f);
                    if (!isSecondPass && fastFlag) {
                        const float fullMul = FULL_LOOKAHEAD ? pScale : (2.0f * pScale);
                        const float3 dpFull = f3_mul(dv, fullMul);
                        // The real motion of a recovered vertex is unknown, so it counts as fast.
                        if (bvh8JustRecovered(p, prev) ||
                            f3_dot(dpFull, dpFull) > 0.25f * faceU.queryRadiusSq) {
                            atomicExch(fastFlag, 1u);
                        }
                    }
                } else if (!currentPoseSecondPass) {
                    predPos4Out[v] = make_float4(p.x, p.y, p.z, 0.0f);
                }
            }
        }
        return;
    }

    __shared__ float3 sLo[512];
    __shared__ float3 sHi[512];
    __shared__ float3 l0Lo[64];
    __shared__ float3 l0Hi[64];
    __shared__ float3 l1Lo[8];
    __shared__ float3 l1Hi[8];

    const bool isFace = (tgId < fTg);
    const uint32_t localTg = isFace ? tgId : (tgId - fTg);
    const Bvh8CudaParams& u = isFace ? faceU : edgeU;
    Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    BvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    // Frame origin: vertex 0 rounded to integers, once it is far enough from zero.
    float4* frameOut = reinterpret_cast<float4*>(nodes) + bvh8FrameSlot(u);
    const float3 reference = readV3(pos, 0u);
    const bool farReference = fabsf(reference.x) * (1.0f / 1024.0f) >= u.queryRadius
                           || fabsf(reference.y) * (1.0f / 1024.0f) >= u.queryRadius
                           || fabsf(reference.z) * (1.0f / 1024.0f) >= u.queryRadius;
    const float3 origin = farReference ? make_float3(rintf(reference.x), rintf(reference.y), rintf(reference.z))
                                       : make_float3(0.0f, 0.0f, 0.0f);
    if (localTg == 0u && lid == 0u) *frameOut = make_float4(origin.x, origin.y, origin.z, 0.0f);
    Bvh8Node* localNodes = (origin.x != 0.0f || origin.y != 0.0f || origin.z != 0.0f)
                         ? reinterpret_cast<Bvh8Node*>(frameOut + sizeof(Bvh8Node) / sizeof(float4)) : nullptr;

    const uint32_t idx = localTg * 512u + lid;
    float3 lo = make_float3(INFINITY, INFINITY, INFINITY);
    float3 hi = make_float3(-INFINITY, -INFINITY, -INFINITY);
    if (idx < u.primCount) {
        if (isFace) {
            const uint4 fv = __ldg(faceVertsOrdered + idx);
            float3 a = readV3(pos, fv.x);
            float3 b = readV3(pos, fv.y);
            float3 c = readV3(pos, fv.z);
            if constexpr (SWEPT) {
                const float pScale = (isSecondPass && fabsf(u.predictScale) < 1.0e-20f) ? 0.0f : fabsf(u.predictScale);
                if (pScale > 0.0f) {
                    const float4 pa = __ldg(prevPos4 + fv.x);
                    const float4 pb = __ldg(prevPos4 + fv.y);
                    const float4 pc = __ldg(prevPos4 + fv.z);
                    a = f3_fma(bvh8StepMotion(a, pa), pScale, a);
                    b = f3_fma(bvh8StepMotion(b, pb), pScale, b);
                    c = f3_fma(bvh8StepMotion(c, pc), pScale, c);
                }
            }
            lo = f3_min(a, f3_min(b, c));
            hi = f3_max(a, f3_max(b, c));
            // An inverted box hides a face with a non-finite vertex from every query.
            if (f3_non_finite(a) || f3_non_finite(b) || f3_non_finite(c)) {
                lo = make_float3(INFINITY, INFINITY, INFINITY);
                hi = make_float3(-INFINITY, -INFINITY, -INFINITY);
            }
        } else {
            const uint4 ev = __ldg(edgeVertsOrdered + idx);
            float3 a = readV3(pos, ev.x);
            float3 b = readV3(pos, ev.y);
            if constexpr (SWEPT) {
                const float pScale = (isSecondPass && fabsf(u.predictScale) < 1.0e-20f) ? 0.0f : fabsf(u.predictScale);
                if (pScale > 0.0f) {
                    const float4 pa = __ldg(prevPos4 + ev.x);
                    const float4 pb = __ldg(prevPos4 + ev.y);
                    a = f3_fma(bvh8StepMotion(a, pa), pScale, a);
                    b = f3_fma(bvh8StepMotion(b, pb), pScale, b);
                }
            }
            lo = f3_min(a, b);
            hi = f3_max(a, b);
            if (f3_non_finite(a) || f3_non_finite(b)) {
                lo = make_float3(INFINITY, INFINITY, INFINITY);
                hi = make_float3(-INFINITY, -INFINITY, -INFINITY);
            }
        }
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    __syncthreads();

    if (lid < 64u) {
        const uint32_t n0 = localTg * 64u + lid;
        float3 uLo = make_float3(INFINITY, INFINITY, INFINITY);
        float3 uHi = make_float3(-INFINITY, -INFINITY, -INFINITY);
        if (n0 < u.levelCount[0]) {
            const uint32_t node = u.levelOffset[0] + n0;
            bvh8PackNode(nodes[node], sLo, sHi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    __syncthreads();

    if (u.numLevels > 1u && lid < 8u) {
        const uint32_t n1 = localTg * 8u + lid;
        float3 uLo = make_float3(INFINITY, INFINITY, INFINITY);
        float3 uHi = make_float3(-INFINITY, -INFINITY, -INFINITY);
        if (n1 < u.levelCount[1]) {
            const uint32_t node = u.levelOffset[1] + n1;
            bvh8PackNode(nodes[node], l0Lo, l0Hi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    __syncthreads();

    if (u.numLevels > 2u && lid == 0u) {
        if (localTg < u.levelCount[2]) {
            float3 rLo, rHi;
            const uint32_t node = u.levelOffset[2] + localTg;
            bvh8PackNode(nodes[node], l1Lo, l1Hi, 0u, rLo, rHi, origin, localNodes ? localNodes + node : nullptr);
            scratchOut[localTg].loX = rLo.x; scratchOut[localTg].loY = rLo.y; scratchOut[localTg].loZ = rLo.z;
            scratchOut[localTg].hiX = rHi.x; scratchOut[localTg].hiY = rHi.y; scratchOut[localTg].hiZ = rHi.z;
        }
    }
}

// ---------- Kernel 2: 512 threads/block builds 512 -> 64 -> 8 -> 1 upper subtrees (PR #5 fix) ----------
__global__ void bvh8_refit_both_upper_kernel(
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams faceU,
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams edgeU,
    Bvh8UpperParams up,
    const BvhBounds* __restrict__ faceScratchIn,
    const BvhBounds* __restrict__ edgeScratchIn,
    Bvh8Node* __restrict__ faceNodes,
    Bvh8Node* __restrict__ edgeNodes,
    BvhBounds* __restrict__ faceScratchOut,
    BvhBounds* __restrict__ edgeScratchOut,
    const uint32_t* __restrict__ fastFlag
) {
    waitForStream();
    if (fastFlag && (*fastFlag == 0u)) return;
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;

    const bool isFace = (tgId < up.faceTgCount);
    const uint32_t localTg = isFace ? tgId : (tgId - up.faceTgCount);
    const uint32_t inCount = isFace ? up.faceInCount : up.edgeInCount;
    const Bvh8CudaParams& u = isFace ? faceU : edgeU;
    const BvhBounds* scratchIn = isFace ? faceScratchIn : edgeScratchIn;
    Bvh8Node* nodes = isFace ? faceNodes : edgeNodes;
    BvhBounds* scratchOut = isFace ? faceScratchOut : edgeScratchOut;

    __shared__ float3 sLo[512];
    __shared__ float3 sHi[512];
    __shared__ float3 l0Lo[64];
    __shared__ float3 l0Hi[64];
    __shared__ float3 l1Lo[8];
    __shared__ float3 l1Hi[8];

    float4* frameOut = reinterpret_cast<float4*>(nodes) + bvh8FrameSlot(u);
    const float4 frame = *frameOut;
    const float3 origin = make_float3(frame.x, frame.y, frame.z);
    Bvh8Node* localNodes = (origin.x != 0.0f || origin.y != 0.0f || origin.z != 0.0f)
                         ? reinterpret_cast<Bvh8Node*>(frameOut + sizeof(Bvh8Node) / sizeof(float4)) : nullptr;

    const uint32_t idx = localTg * 512u + lid;
    float3 lo = make_float3(INFINITY, INFINITY, INFINITY);
    float3 hi = make_float3(-INFINITY, -INFINITY, -INFINITY);
    if (idx < inCount) {
        const BvhBounds b = scratchIn[idx];
        lo = make_float3(b.loX, b.loY, b.loZ);
        hi = make_float3(b.hiX, b.hiY, b.hiZ);
    }
    sLo[lid] = lo;
    sHi[lid] = hi;
    __syncthreads();

    const uint32_t lvl0 = up.startLevel;
    if (lvl0 < u.numLevels && lid < 64u) {
        const uint32_t n0 = localTg * 64u + lid;
        float3 uLo = make_float3(INFINITY, INFINITY, INFINITY);
        float3 uHi = make_float3(-INFINITY, -INFINITY, -INFINITY);
        if (n0 < u.levelCount[lvl0]) {
            const uint32_t node = u.levelOffset[lvl0] + n0;
            bvh8PackNode(nodes[node], sLo, sHi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l0Lo[lid] = uLo;
        l0Hi[lid] = uHi;
    }
    __syncthreads();

    const uint32_t lvl1 = lvl0 + 1u;
    if (lvl1 < u.numLevels && lid < 8u) {
        const uint32_t n1 = localTg * 8u + lid;
        float3 uLo = make_float3(INFINITY, INFINITY, INFINITY);
        float3 uHi = make_float3(-INFINITY, -INFINITY, -INFINITY);
        if (n1 < u.levelCount[lvl1]) {
            const uint32_t node = u.levelOffset[lvl1] + n1;
            bvh8PackNode(nodes[node], l0Lo, l0Hi, lid * 8u, uLo, uHi, origin, localNodes ? localNodes + node : nullptr);
        }
        l1Lo[lid] = uLo;
        l1Hi[lid] = uHi;
    }
    __syncthreads();

    const uint32_t lvl2 = lvl0 + 2u;
    if (lvl2 < u.numLevels && lid == 0u) {
        if (localTg < u.levelCount[lvl2]) {
            float3 rLo, rHi;
            const uint32_t node = u.levelOffset[lvl2] + localTg;
            bvh8PackNode(nodes[node], l1Lo, l1Hi, 0u, rLo, rHi, origin, localNodes ? localNodes + node : nullptr);
            scratchOut[localTg].loX = rLo.x; scratchOut[localTg].loY = rLo.y; scratchOut[localTg].loZ = rLo.z;
            scratchOut[localTg].hiX = rHi.x; scratchOut[localTg].hiY = rHi.y; scratchOut[localTg].hiZ = rHi.z;
        }
    }
}

__device__ __forceinline__ bool anyEq4(uint4 v, uint32_t target) {
    return (v.x == target) || (v.y == target) || (v.z == target) || (v.w == target);
}

template <int TOP_K>
__device__ __forceinline__ uint32_t bvh8WorstIdx(const float* d, float& worst) {
    if constexpr (TOP_K == 4) {
        return fcd_bvh8_worst_idx_4(d, worst);
    } else {
        return fcd_bvh8_worst_idx_k(d, static_cast<uint32_t>(TOP_K), worst);
    }
}

__device__ __forceinline__ float3 bvh8BoxPad(float3 lo, float3 hi, float radius) {
    const float mx = fmaxf(fmaxf(fabsf(lo.x), fabsf(hi.x)), radius);
    const float my = fmaxf(fmaxf(fabsf(lo.y), fabsf(hi.y)), radius);
    const float mz = fmaxf(fmaxf(fabsf(lo.z), fabsf(hi.z)), radius);
    return make_float3(
        radius + fmaxf(mx * 1.0e-6f, 1.0e-12f),
        radius + fmaxf(my * 1.0e-6f, 1.0e-12f),
        radius + fmaxf(mz * 1.0e-6f, 1.0e-12f)
    );
}

__device__ __forceinline__ void bvh8SetBoxBounds(
    float3 lo, float3 hi, float radius,
    __half2& loX, __half2& loY, __half2& loZ,
    __half2& hiX, __half2& hiY, __half2& hiZ
) {
    const float3 pad = bvh8BoxPad(lo, hi, radius);
    loX = __half2half2(roundDownHalf(lo.x - pad.x));
    loY = __half2half2(roundDownHalf(lo.y - pad.y));
    loZ = __half2half2(roundDownHalf(lo.z - pad.z));
    hiX = __half2half2(roundUpHalf(hi.x + pad.x));
    hiY = __half2half2(roundUpHalf(hi.y + pad.y));
    hiZ = __half2half2(roundUpHalf(hi.z + pad.z));
}

__device__ __forceinline__ uint32_t bvh8TestChildrenBoxStream(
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

// FP32 gap math on FP16 child bounds (half -> float is exact). Pascal-class GPUs (sm_61)
// run FP16 arithmetic at a small fraction of FP32 rate, and FP32 squaring cannot underflow
// for sub-mm gaps. The per-child lower-bound distances feed closest-child-first descent
// and the leaf crease reject when WANT_D2 is set.
template <bool WANT_D2>
__device__ __forceinline__ uint32_t bvh8TestChildrenStreamF32(
    const Bvh8Node* __restrict__ nd,
    float3 lo, float3 hi,
    float r2T,
    float* d2c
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
        const float gx0 = fmaxf(fmaxf(mnX.x - hi.x, lo.x - mxX.x), 0.0f);
        const float gy0 = fmaxf(fmaxf(mnY.x - hi.y, lo.y - mxY.x), 0.0f);
        const float gz0 = fmaxf(fmaxf(mnZ.x - hi.z, lo.z - mxZ.x), 0.0f);
        const float gx1 = fmaxf(fmaxf(mnX.y - hi.x, lo.x - mxX.y), 0.0f);
        const float gy1 = fmaxf(fmaxf(mnY.y - hi.y, lo.y - mxY.y), 0.0f);
        const float gz1 = fmaxf(fmaxf(mnZ.y - hi.z, lo.z - mxZ.y), 0.0f);
        const float d0 = fmaf(gx0, gx0, fmaf(gy0, gy0, gz0 * gz0));
        const float d1 = fmaf(gx1, gx1, fmaf(gy1, gy1, gz1 * gz1));
        if (WANT_D2) { d2c[i * 2] = d0; d2c[i * 2 + 1] = d1; }
        // A padded child (min=+inf, max=-inf) or one with NaN bounds is never a candidate, even when
        // fmaxf has turned its gap to 0. Descending into one walks past the node array.
        if (mnX.x <= mxX.x && d0 <= r2T) mask |= (1u << (i * 2));
        if (mnX.y <= mxX.y && d1 <= r2T) mask |= (1u << (i * 2 + 1));
    }
    return mask;
}

// Closest-child-first: pick the set bit with the smallest box distance (ties -> lowest index).
__device__ __forceinline__ uint32_t bvh8ArgMinChild(uint32_t mask, const float* d2c) {
    uint32_t best = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
    float bestD2 = 3.402823466e38f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const bool take = ((mask >> c) & 1u) && (d2c[c] < bestD2);
        bestD2 = take ? d2c[c] : bestD2;
        best = take ? static_cast<uint32_t>(c) : best;
    }
    return best;
}

__device__ __forceinline__ uint32_t bvh8MaskGreater8(uint4 lo, uint4 hi, uint32_t threshold) {
    return (lo.x > threshold ? 1u : 0u)
         | (lo.y > threshold ? 2u : 0u)
         | (lo.z > threshold ? 4u : 0u)
         | (lo.w > threshold ? 8u : 0u)
         | (hi.x > threshold ? 16u : 0u)
         | (hi.y > threshold ? 32u : 0u)
         | (hi.z > threshold ? 64u : 0u)
         | (hi.w > threshold ? 128u : 0u);
}

// The traversal visits its lowest hit first, then pops the remaining hits in descending order.
// When a filter removes that first hit, the next-lowest must not be promoted (Metal bvh8TakeFirstChild).
__device__ __forceinline__ uint32_t bvh8TakeFirstChild(uint32_t& mask, uint32_t original) {
    uint32_t first = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
    if (first != static_cast<uint32_t>(__ffs(static_cast<int>(original)) - 1)) {
        first = 31u - static_cast<uint32_t>(__clz(static_cast<int>(mask)));
        mask ^= 1u << first;
    } else {
        mask &= (mask - 1u);
    }
    return first;
}

// Clear leaf bits for primitives already seeded into topSlot during warm start.
template <int TOP_K>
__device__ __forceinline__ void bvh8ClearWarmSlots(uint32_t& mask, uint32_t pBase, const uint32_t* topSlot) {
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const uint32_t diff = topSlot[k] - pBase;
        mask &= ~((diff < 8u) ? (1u << diff) : 0u);
    }
}

// Each pose already has unique partners for this owner (PR #47). The midpoint output
// survives the refit, so only endpoint partners absent from its span need slots.
template <int TOP_K>
__device__ __forceinline__ uint32_t bvh8RemoveMidpointPartners(
    uint32_t* ids,
    uint32_t count,
    const uint32_t* __restrict__ partners,
    uint2 span
) {
    if (count == 0u || span.y == 0u) return count;
    uint32_t previous[TOP_K];
    for (uint32_t i = 0u; i < span.y; ++i) previous[i] = partners[span.x + i];
    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t id = ids[i];
        bool found = false;
        for (uint32_t j = 0u; j < span.y; ++j) found |= (previous[j] == id);
        if (!found) ids[kept++] = id;
    }
    return kept;
}

// The implicit eight-way tree encodes the ancestor path in the node index.
// Keep eight pending-sibling bits per level, and retain the original LIFO order.
__device__ __forceinline__ void bvh8PopTrail(
    unsigned long long& trail, uint32_t& level, uint32_t& index
) {
    const uint32_t nextLevel = static_cast<uint32_t>(__ffsll(trail) - 1) >> 3u;
    const uint32_t siblings = static_cast<uint32_t>(trail >> (nextLevel * 8u)) & 0xFFu;
    const uint32_t child = 31u - static_cast<uint32_t>(__clz(siblings));
    trail &= ~(1ull << (nextLevel * 8u + child));
    index = ((index >> (3u * (nextLevel - level))) & ~7u) | child;
    level = nextLevel;
}

// Query edges longer than this many radii are compared with the children of a node a second time.
static constexpr float kLongEdgeRadii = 8.0f;

// Children of `mask` within `radius` of the edge p + t d. The box around a long diagonal edge covers far more than the
// edge: the diagonal of a ground made of two triangles would visit every node above the ground. Compares the edge
// itself with the ball around each child box.
__device__ __forceinline__ uint32_t bvh8ChildrenNearEdge(
    uint32_t mask, const Bvh8Node* __restrict__ nd, float3 p, float3 d, float invLen2, float radius
) {
    for (uint32_t left = mask; left != 0u; left &= left - 1u) {
        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(left)) - 1), i = c >> 1u;
        const bool high = (c & 1u) != 0u;
        auto bound = [&](const __half2* at) {
            const __half2 h = __ldg(at + i);
            return __half2float(high ? __high2half(h) : __low2half(h));
        };
        const float3 lo = make_float3(bound(nd->minX), bound(nd->minY), bound(nd->minZ));
        const float3 hi = make_float3(bound(nd->maxX), bound(nd->maxY), bound(nd->maxZ));
        const float3 center = f3_mul(f3_add(lo, hi), 0.5f), half = f3_sub(hi, center), to = f3_sub(center, p);
        const float3 gap = f3_sub(to, f3_mul(d, fcd_clamp01(f3_dot(to, d) * invLen2)));
        // The rounding errors of `gap` add up to less than 2e-6 of the largest coordinate.
        const float3 q = f3_add(p, d);
        const float error = 2.0e-6f * sqrtf(fmaxf(f3_dot(center, center), fmaxf(f3_dot(p, p), f3_dot(q, q))));
        const float reach = sqrtf(f3_dot(half, half)) + radius + error;
        if (f3_dot(gap, gap) > reach * reach * 1.005f) mask &= ~(1u << c);
    }
    return mask;
}

// ---------- Kernel 3: 8-wide BVH8 VT + EE Traversal (FP16 nodes, FP32 distance math) ----------
template <int TOP_K, bool boxTest, bool RingMore>
__global__ void bvh8_query_both_kernel(
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams faceU,
    FCD_BVH_GRID_CONSTANT const Bvh8CudaParams edgeU,
    uint32_t vtTgCount,
    const float4* __restrict__ pos4,
    const uint32_t* __restrict__ vertOrder,
    const uint4* __restrict__ faceVertsOrdered,
    const uint4* __restrict__ edgeVertsOrdered,
    const uint4* __restrict__ edgeChildMaxIDs,
    const Bvh8Node* __restrict__ faceNodes,
    const Bvh8Node* __restrict__ edgeNodes,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ fastFlag,
    uint32_t* __restrict__ prevVt,
    uint32_t* __restrict__ prevEe,
    uint2* __restrict__ sweptRanges
) {
    waitForStream();
    const bool endpoint = (faceU.predictScale < 0.0f);
    if ((faceU.predictScale <= 0.0f) && fastFlag && (*fastFlag == 0u)) return;
    const bool midpoint = (faceU.predictScale > 0.0f) && fastFlag && (*fastFlag != 0u);
    const uint32_t tgId = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t tgSize = blockDim.x;
    const bool vtBlock = (tgId < vtTgCount);

    unsigned long long trail = 0ull;
    uint32_t topId[TOP_K];
    uint32_t topSlot[TOP_K];
    float topD2[TOP_K];
    uint32_t topCnt = 0u;
    uint32_t worstIdx = 0u;

    if (vtBlock) {
        const uint32_t tid = tgId * tgSize + lid;
        const bool active = (tid < faceU.vertexCount);
        const uint32_t v = active ? __ldg(vertOrder + tid) : 0u;
        const uint4 adj0 = active ? __ldg(vertAdj8 + v * 2u) : make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        const uint4 adj1 = active ? __ldg(vertAdj8 + v * 2u + 1u) : make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        const float4 p4 = active ? __ldg(pos4 + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float3 p = make_float3(p4.x, p4.y, p4.z);
        const bool finiteQuery = !f3_non_finite(p);
        float r2 = faceU.queryRadiusSq;

        // A vertex queries the relative tree if it is far from zero, fits the frame at the radius
        // resolution, and its world bounds are representable. Within 512 of the frame the subtraction
        // rounds by at most 2^-16, which the box padding, FCD_BVH8_R2H_SCALE and FCD_BVH8_R2H_EPS cover.
        // Each axis is tested on its own, so a frame with a NaN coordinate never fits.
        const float4* faceFrame = reinterpret_cast<const float4*>(faceNodes) + bvh8FrameSlot(faceU);
        const float4 frame = __ldg(faceFrame);
        uint32_t nodeBase = 0u;
        float3 q = p;
        if (frame.x != 0.0f || frame.y != 0.0f || frame.z != 0.0f) {
            const float R = faceU.queryRadius, k = 1.0f / 1024.0f;
            const float m = fmaxf(fabsf(p.x), fmaxf(fabsf(p.y), fabsf(p.z)));
            const float reach = fminf(R * 1024.0f, 512.0f);
            const bool fits = fabsf(p.x - frame.x) < reach && fabsf(p.y - frame.y) < reach
                           && fabsf(p.z - frame.z) < reach;
            if (fits && m * k >= R && m + R < 65504.0f) {
                nodeBase = static_cast<uint32_t>(bvh8FrameSlot(faceU) / (sizeof(Bvh8Node) / sizeof(float4))) + 1u;
                q = f3_sub(p, make_float3(frame.x, frame.y, frame.z));
            }
        }

        // boxTest uses the FP16 padded box; the distance test uses FP32 bounds and r2T.
        [[maybe_unused]] __half2 loX, loY, loZ, hiX, hiY, hiZ;
        [[maybe_unused]] float r2T = 0.0f;
        if constexpr (boxTest) {
            bvh8SetBoxBounds(q, q, faceU.queryRadius, loX, loY, loZ, hiX, hiY, hiZ);
        } else {
            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
        }

        uint32_t curLvl = faceU.numLevels - 1u;
        uint32_t curIdx = 0u;
        bool hasNode = active && finiteQuery;
        bool hasWarm = false;
        uint32_t prevCnt = 0u;
        bool topChanged = false;

        if (active && finiteQuery && prevVt) {
            const size_t vtStride = static_cast<size_t>(faceU.vertexCount);
            for (int i = 0; i < TOP_K; ++i) {
                const uint32_t sl = prevVt[static_cast<size_t>(i) * vtStride + tid];
                if (sl == INVALID_ID) break;
                ++prevCnt;
                const uint4 fv = __ldg(faceVertsOrdered + sl);
                const uint32_t a = fv.x, b = fv.y, cc = fv.z;
                if (v == a || v == b || v == cc) continue;
                const float4 pa4 = __ldg(pos4 + a);
                const float4 pb4 = __ldg(pos4 + b);
                const float4 pc4 = __ldg(pos4 + cc);
                const uint32_t expMax = max(bvhExpMax(pa4, pb4), bvhExpMax(pc4, pc4));
                const float d2 = bvhTriDistSqBounded(
                    make_float3(pa4.x, pa4.y, pa4.z), make_float3(pb4.x, pb4.y, pb4.z),
                    make_float3(pc4.x, pc4.y, pc4.z), p, r2);
                if (d2 < r2) {
                    // Warm slots skip the refit boxes, which hide faces with a non-finite vertex.
                    if (expMax == 0x7f800000u) continue;
                    if (d2 >= LOCAL_CREASE_R2
                        && (fcdRingHas<RingMore>(a, adj0, adj1, vertAdj8)
                         || fcdRingHas<RingMore>(b, adj0, adj1, vertAdj8)
                         || fcdRingHas<RingMore>(cc, adj0, adj1, vertAdj8))) continue;
                    topId[topCnt] = fv.w;
                    topSlot[topCnt] = sl;
                    topD2[topCnt] = d2;
                    ++topCnt;
                }
            }
            hasWarm = (topCnt > 0u);
            if (hasWarm) {
                for (uint32_t i = topCnt; i < static_cast<uint32_t>(TOP_K); ++i) topSlot[i] = INVALID_ID;
            }
            if (topCnt == static_cast<uint32_t>(TOP_K)) {
                worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                if (r2 == 0.0f) {
                    hasNode = false;
                } else {
                    if constexpr (boxTest) {
                        bvh8SetBoxBounds(q, q, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                    } else {
                        r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                    }
                }
            }
        }

        [[maybe_unused]] float cd2[8];
        while (hasNode) {
            uint32_t mask;
            if constexpr (boxTest) {
                mask = bvh8TestChildrenBoxStream(faceNodes + (nodeBase + faceU.levelOffset[curLvl] + curIdx), loX, loY, loZ, hiX, hiY, hiZ);
            } else {
                mask = bvh8TestChildrenStreamF32<true>(faceNodes + (nodeBase + faceU.levelOffset[curLvl] + curIdx), q, q, r2T, cd2);
            }

            if (curLvl == 0u) {
                const uint32_t pBase = curIdx << 3u;
                if (hasWarm && mask != 0u) bvh8ClearWarmSlots<TOP_K>(mask, pBase, topSlot);
                // Early AABB crease reject: the child box distance lower-bounds the triangle
                // distance, so 1-ring faces whose box is already past the crease radius skip it.
                uint32_t creaseFar = 0u;
                if constexpr (!boxTest) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        creaseFar |= (cd2[c] > LOCAL_CREASE_R2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS) ? (1u << c) : 0u;
                    }
                }
                if (mask != 0u) {
                    while (mask != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                        mask &= (mask - 1u);
                        const uint4 fv = __ldg(faceVertsOrdered + pBase + c);
                        const uint32_t a = fv.x, b = fv.y, cc = fv.z;
                        if (v == a || v == b || v == cc) continue;
                        const bool isAdj = fcdRingHas<RingMore>(a, adj0, adj1, vertAdj8)
                                        || fcdRingHas<RingMore>(b, adj0, adj1, vertAdj8)
                                        || fcdRingHas<RingMore>(cc, adj0, adj1, vertAdj8);
                        if (isAdj && ((creaseFar >> c) & 1u)) continue;
                        const float4 pa4 = __ldg(pos4 + a);
                        const float4 pb4 = __ldg(pos4 + b);
                        const float4 pc4 = __ldg(pos4 + cc);
                        const float d2 = bvhTriDistSqBounded(
                            make_float3(pa4.x, pa4.y, pa4.z),
                            make_float3(pb4.x, pb4.y, pb4.z),
                            make_float3(pc4.x, pc4.y, pc4.z),
                            p, r2
                        );
                        // Keep 1-ring pairs inside the crease radius (PR #6, matching ST-kNN & oracle).
                        if (isAdj && d2 >= LOCAL_CREASE_R2) continue;
                        if (d2 < r2) {
                            topChanged = true;
                            if (topCnt < static_cast<uint32_t>(TOP_K)) {
                                topId[topCnt] = fv.w;
                                topSlot[topCnt] = pBase + c;
                                topD2[topCnt] = d2;
                                ++topCnt;
                                if (topCnt == static_cast<uint32_t>(TOP_K)) {
                                    worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                                    if constexpr (boxTest) {
                                        bvh8SetBoxBounds(q, q, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                                    } else {
                                        r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                                    }
                                }
                            } else {
                                topId[worstIdx] = fv.w;
                                topSlot[worstIdx] = pBase + c;
                                topD2[worstIdx] = d2;
                                worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                                if constexpr (boxTest) {
                                    bvh8SetBoxBounds(q, q, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                                } else {
                                    r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                                }
                            }
                        }
                    }
                }
                if (trail != 0ull) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            } else {
                if (mask != 0u) {
                    const uint32_t nextLvl = curLvl - 1u;
                    const uint32_t cBase = curIdx << 3u;
                    uint32_t firstC;
                    if constexpr (boxTest) {
                        firstC = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                    } else {
                        firstC = bvh8ArgMinChild(mask, cd2);
                    }
                    mask &= ~(1u << firstC);
                    if (mask != 0u) {
                        trail |= static_cast<unsigned long long>(mask) << (nextLvl * 8u);
                    }
                    curLvl = nextLvl;
                    curIdx = cBase + firstC;
                } else if (trail != 0ull) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }

        uint32_t baseSlot = 0u;
        if (active && prevVt && (topChanged || topCnt != prevCnt)) {
            const size_t vtStride = static_cast<size_t>(faceU.vertexCount);
            for (uint32_t i = 0u; i < topCnt; ++i) prevVt[static_cast<size_t>(i) * vtStride + tid] = topSlot[i];
            if (topCnt < static_cast<uint32_t>(TOP_K)) {
                prevVt[static_cast<size_t>(topCnt) * vtStride + tid] = INVALID_ID;
            }
        }
        if (active && endpoint && sweptRanges) {
            topCnt = bvh8RemoveMidpointPartners<TOP_K>(topId, topCnt, vtPairF, sweptRanges[tid]);
        }
        warpReserveSlots(topCnt, pairCounts + 0, baseSlot);
        for (uint32_t i = 0u; i < topCnt; ++i) {
            const uint32_t s = baseSlot + i;
            if (s < faceU.maxPairs) {
                vtPairV[s] = v;
                vtPairF[s] = topId[i];
            }
        }
        if (active && midpoint && sweptRanges) {
            const uint32_t begin = min(baseSlot, faceU.maxPairs);
            sweptRanges[tid] = make_uint2(begin, min(topCnt, faceU.maxPairs - begin));
        }
    } else {
        const uint32_t qIdx = (tgId - vtTgCount) * tgSize + lid;
        const bool active = (qIdx < edgeU.primCount);
        const uint4 ev = active ? __ldg(edgeVertsOrdered + qIdx) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t u0 = ev.x, u1 = ev.y, origE = ev.z;
        const uint4 u0a0 = active ? __ldg(vertAdj8 + u0 * 2u) : make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        const uint4 u0a1 = active ? __ldg(vertAdj8 + u0 * 2u + 1u) : make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        const uint4 u1a0 = active ? __ldg(vertAdj8 + u1 * 2u) : make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        const uint4 u1a1 = active ? __ldg(vertAdj8 + u1 * 2u + 1u) : make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        const float4 p04 = active ? __ldg(pos4 + u0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 p14 = active ? __ldg(pos4 + u1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float3 p0 = make_float3(p04.x, p04.y, p04.z);
        const float3 p1 = make_float3(p14.x, p14.y, p14.z);
        const uint32_t firstCandidate = ev.w;
        const float3 d1 = f3_sub(p1, p0);
        const float aLen2 = f3_dot(d1, d1);
        const float invA = fcd_edge_inv_len_sq(aLen2);

        const float3 loE = f3_min(p0, p1);
        const float3 hiE = f3_max(p0, p1);
        // Distant or disconnected components may be less precise in the local frame. A warp queries
        // the relative tree only if all its edges fit the refit's edge frame, their world bounds are
        // representable, and one is far from zero. Every lane votes; inactive lanes use vertex 0.
        const float4* edgeFrame = reinterpret_cast<const float4*>(edgeNodes) + bvh8FrameSlot(edgeU);
        const float4 frame = __ldg(edgeFrame);
        bool localEdges = false;
        if (frame.x != 0.0f || frame.y != 0.0f || frame.z != 0.0f) {
            const float4 s0 = active ? p04 : __ldg(pos4);
            const float4 s1 = active ? p14 : s0;
            const float R = edgeU.queryRadius, k = 1.0f / 1024.0f;
            const float mx = fmaxf(fabsf(s0.x), fabsf(s1.x));
            const float my = fmaxf(fabsf(s0.y), fabsf(s1.y));
            const float mz = fmaxf(fabsf(s0.z), fabsf(s1.z));
            const float ex = fmaxf(fabsf(s0.x - frame.x), fabsf(s1.x - frame.x));
            const float ey = fmaxf(fabsf(s0.y - frame.y), fabsf(s1.y - frame.y));
            const float ez = fmaxf(fabsf(s0.z - frame.z), fabsf(s1.z - frame.z));
            const bool fits = ex * k < R && ey * k < R && ez * k < R
                           && mx + R < 65504.0f && my + R < 65504.0f && mz + R < 65504.0f;
            const bool isFar = mx * k >= R || my * k >= R || mz * k >= R;
            localEdges = __all_sync(0xFFFFFFFFu, fits) && __any_sync(0xFFFFFFFFu, isFar);
        }
        // Computed again where it is needed, so that the traversal does not hold one more register.
        const auto longEdge = [&]() { return aLen2 > kLongEdgeRadii * kLongEdgeRadii * edgeU.queryRadiusSq; };
        const bool secondTest = localEdges || longEdge();
        const float3 qLo = localEdges
            ? make_float3(__fsub_rd(loE.x, frame.x), __fsub_rd(loE.y, frame.y), __fsub_rd(loE.z, frame.z))
            : loE;
        const float3 qHi = localEdges
            ? make_float3(__fsub_ru(hiE.x, frame.x), __fsub_ru(hiE.y, frame.y), __fsub_ru(hiE.z, frame.z))
            : hiE;
        // boxTest uses the FP16 padded box; the distance test uses FP32 bounds and r2T.
        [[maybe_unused]] __half2 loX, loY, loZ, hiX, hiY, hiZ;
        const Bvh8Node* queryNodes = localEdges ? reinterpret_cast<const Bvh8Node*>(edgeFrame + sizeof(Bvh8Node) / sizeof(float4)) : edgeNodes;
        float r2 = edgeU.queryRadiusSq;
        [[maybe_unused]] float r2T = 0.0f;
        if constexpr (boxTest) {
            bvh8SetBoxBounds(qLo, qHi, edgeU.queryRadius, loX, loY, loZ, hiX, hiY, hiZ);
        } else {
            r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
        }

        uint32_t curLvl = edgeU.numLevels - 1u;
        uint32_t curIdx = 0u;
        // A non-finite endpoint yields no pairs and never traverses.
        const bool finiteQuery = !f3_non_finite(p0) && !f3_non_finite(p1);
        bool hasNode = active && finiteQuery;
        bool hasWarm = false;
        uint32_t prevCnt = 0u;
        bool topChanged = false;

        if (active && finiteQuery && prevEe) {
            const size_t eeStride = static_cast<size_t>(edgeU.primCount);
            for (int i = 0; i < TOP_K; ++i) {
                const uint32_t sl = prevEe[static_cast<size_t>(i) * eeStride + qIdx];
                if (sl == INVALID_ID) break;
                ++prevCnt;
                const uint4 ov = __ldg(edgeVertsOrdered + sl);
                if (!EE_BOTH_SIDES && ov.z <= origE) continue;
                const uint32_t v0 = ov.x, v1 = ov.y;
                if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                const float4 q04 = __ldg(pos4 + v0);
                const float4 q14 = __ldg(pos4 + v1);
                const uint32_t expMax = bvhExpMax(q04, q14);
                const float d2 = bvhEdgeDistSqFast(p0, d1, aLen2, invA,
                    make_float3(q04.x, q04.y, q04.z), make_float3(q14.x, q14.y, q14.z));
                if (d2 < r2) {
                    // Warm slots skip the refit boxes, which hide edges with a non-finite vertex.
                    if (expMax == 0x7f800000u) continue;
                    if (d2 >= LOCAL_CREASE_R2
                        && (fcdRingHas<RingMore>(v0, u0a0, u0a1, vertAdj8) || fcdRingHas<RingMore>(v0, u1a0, u1a1, vertAdj8)
                         || fcdRingHas<RingMore>(v1, u0a0, u0a1, vertAdj8) || fcdRingHas<RingMore>(v1, u1a0, u1a1, vertAdj8))) continue;
                    topId[topCnt] = ov.z;
                    topSlot[topCnt] = sl;
                    topD2[topCnt] = d2;
                    ++topCnt;
                }
            }
            hasWarm = (topCnt > 0u);
            if (hasWarm) {
                for (uint32_t i = topCnt; i < static_cast<uint32_t>(TOP_K); ++i) topSlot[i] = INVALID_ID;
            }
            if (topCnt == static_cast<uint32_t>(TOP_K)) {
                worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                if (r2 == 0.0f) {
                    hasNode = false;
                } else {
                    if constexpr (boxTest) {
                        bvh8SetBoxBounds(qLo, qHi, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                    } else {
                        r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                    }
                }
            }
        }

        // Park lanes at leaves while their neighbors finish internal traversal.
        // Every lane participates in the votes, including inactive owners.
        while (__any_sync(0xFFFFFFFFu, hasNode)) {
            while (__any_sync(0xFFFFFFFFu, hasNode && curLvl != 0u)) {
                if (hasNode && curLvl != 0u) {
                    const uint32_t nodeIdx = edgeU.levelOffset[curLvl] + curIdx;
                    uint32_t mask;
                    if constexpr (boxTest) {
                        mask = bvh8TestChildrenBoxStream(queryNodes + nodeIdx, loX, loY, loZ, hiX, hiY, hiZ);
                    } else {
                        mask = bvh8TestChildrenStreamF32<false>(queryNodes + nodeIdx, qLo, qHi, r2T, nullptr);
                    }
                    const uint32_t cBase = curIdx << 3u;
                    const uint32_t minChild = EE_BOTH_SIDES ? 0u : firstCandidate >> (3u * curLvl);
                    if (minChild > cBase) {
                        const uint32_t skip = min(8u, minChild - cBase);
                        mask &= (0xFFu << skip);
                    }
                    uint32_t original = mask;
                    if (secondTest && mask != 0u) {
                        if (localEdges) {
                            // Preserve the world tree's first child when the tighter relative mask removes siblings.
                            // Reload p1 rather than keep the world-space query bounds live across the traversal.
                            const float4 w1 = __ldg(pos4 + u1);
                            const float3 wLo = f3_min(p0, make_float3(w1.x, w1.y, w1.z));
                            const float3 wHi = f3_max(p0, make_float3(w1.x, w1.y, w1.z));
                            if constexpr (boxTest) {
                                __half2 wLoX, wLoY, wLoZ, wHiX, wHiY, wHiZ;
                                bvh8SetBoxBounds(wLo, wHi, sqrtf(r2), wLoX, wLoY, wLoZ, wHiX, wHiY, wHiZ);
                                original = bvh8TestChildrenBoxStream(edgeNodes + nodeIdx, wLoX, wLoY, wLoZ, wHiX, wHiY, wHiZ);
                            } else {
                                original = bvh8TestChildrenStreamF32<false>(edgeNodes + nodeIdx, wLo, wHi, r2T, nullptr);
                            }
                            if (minChild > cBase) original &= (0xFFu << min(8u, minChild - cBase));
                            mask &= original;
                        }
                        if (longEdge() && mask != 0u) {
                            const float4 fr = localEdges ? __ldg(edgeFrame) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            const float3 start = f3_sub(p0, make_float3(fr.x, fr.y, fr.z));
                            mask = bvh8ChildrenNearEdge(mask, queryNodes + nodeIdx, start, d1, invA, sqrtf(r2));
                        }
                    }
                    if constexpr (EE_BOTH_SIDES) {
                        const uint32_t childCount = edgeU.levelCount[curLvl - 1u];
                        const uint32_t validChildren = cBase < childCount ? min(8u, childCount - cBase) : 0u;
                        mask &= (1u << validChildren) - 1u;
                    } else if (mask != 0u) {
                        // Discard subtrees whose largest original edge ID cannot own a pair with origE (PR #41).
                        const uint32_t internalIdx = nodeIdx - edgeU.levelCount[0];
                        const uint4* maxIDs = edgeChildMaxIDs + internalIdx * 2u;
                        mask &= bvh8MaskGreater8(__ldg(maxIDs), __ldg(maxIDs + 1), origE);
                    }
                    if (mask != 0u) {
                        const uint32_t nextLvl = curLvl - 1u;
                        const uint32_t firstC = bvh8TakeFirstChild(mask, original);
                        if (mask != 0u) {
                            trail |= static_cast<unsigned long long>(mask) << (nextLvl * 8u);
                        }
                        curLvl = nextLvl;
                        curIdx = cBase + firstC;
                    } else if (trail != 0ull) {
                        bvh8PopTrail(trail, curLvl, curIdx);
                    } else {
                        hasNode = false;
                    }
                }
            }
            if (hasNode) {
                const uint32_t nodeIdx = edgeU.levelOffset[curLvl] + curIdx;
                uint32_t mask;
                if constexpr (boxTest) {
                    mask = bvh8TestChildrenBoxStream(queryNodes + nodeIdx, loX, loY, loZ, hiX, hiY, hiZ);
                } else {
                    mask = bvh8TestChildrenStreamF32<false>(queryNodes + nodeIdx, qLo, qHi, r2T, nullptr);
                }
                const uint32_t pBase = curIdx << 3u;
                if constexpr (EE_BOTH_SIDES) {
                    // The ID mask below also excludes padded leaves in the canonical traversal.
                    const uint32_t validSlots = pBase < edgeU.primCount ? min(8u, edgeU.primCount - pBase) : 0u;
                    mask &= (1u << validSlots) - 1u;
                } else {
                    if (firstCandidate > pBase) {
                        const uint32_t skip = min(8u, firstCandidate - pBase);
                        mask &= (0xFFu << skip);
                    }
                    if (mask != 0u) {
                        // Reject backward and padded slots before loading candidate endpoints (PR #46).
                        const uint4* leafIDs = edgeVertsOrdered + edgeU.primCount + curIdx * 2u;
                        mask &= bvh8MaskGreater8(__ldg(leafIDs), __ldg(leafIDs + 1), origE);
                    }
                }
                if (hasWarm && mask != 0u) bvh8ClearWarmSlots<TOP_K>(mask, pBase, topSlot);
                if (mask != 0u) {
                    while (mask != 0u) {
                        const uint32_t c = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                        mask &= (mask - 1u);
                        const uint4 ov = __ldg(edgeVertsOrdered + pBase + c);
                        const uint32_t v0 = ov.x, v1 = ov.y;
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) continue;
                        const float4 q04 = __ldg(pos4 + v0);
                        const float4 q14 = __ldg(pos4 + v1);
                        const float d2 = bvhEdgeDistSqFast(
                            p0, d1, aLen2, invA,
                            make_float3(q04.x, q04.y, q04.z),
                            make_float3(q14.x, q14.y, q14.z)
                        );
                        if (d2 < r2) {
                            if (d2 >= LOCAL_CREASE_R2
                                && (fcdRingHas<RingMore>(v0, u0a0, u0a1, vertAdj8) || fcdRingHas<RingMore>(v0, u1a0, u1a1, vertAdj8)
                                 || fcdRingHas<RingMore>(v1, u0a0, u0a1, vertAdj8) || fcdRingHas<RingMore>(v1, u1a0, u1a1, vertAdj8))) continue;
                            topChanged = true;
                            if (topCnt < static_cast<uint32_t>(TOP_K)) {
                                topId[topCnt] = ov.z;
                                topSlot[topCnt] = pBase + c;
                                topD2[topCnt] = d2;
                                ++topCnt;
                            } else {
                                topId[worstIdx] = ov.z;
                                topSlot[worstIdx] = pBase + c;
                                topD2[worstIdx] = d2;
                            }
                            if (topCnt == static_cast<uint32_t>(TOP_K)) {
                                worstIdx = bvh8WorstIdx<TOP_K>(topD2, r2);
                                if constexpr (boxTest) {
                                    const float4 w1 = __ldg(pos4 + u1);
                                    float3 uLo = f3_min(p0, make_float3(w1.x, w1.y, w1.z));
                                    float3 uHi = f3_max(p0, make_float3(w1.x, w1.y, w1.z));
                                    if (localEdges) {
                                        const float4 fr = __ldg(edgeFrame);
                                        uLo = make_float3(__fsub_rd(uLo.x, fr.x), __fsub_rd(uLo.y, fr.y), __fsub_rd(uLo.z, fr.z));
                                        uHi = make_float3(__fsub_ru(uHi.x, fr.x), __fsub_ru(uHi.y, fr.y), __fsub_ru(uHi.z, fr.z));
                                    }
                                    bvh8SetBoxBounds(uLo, uHi, sqrtf(r2), loX, loY, loZ, hiX, hiY, hiZ);
                                } else {
                                    r2T = r2 * FCD_BVH8_R2H_SCALE + FCD_BVH8_R2H_EPS;
                                }
                            }
                        }
                    }
                }
                if (trail != 0ull) {
                    bvh8PopTrail(trail, curLvl, curIdx);
                } else {
                    hasNode = false;
                }
            }
        }

        uint32_t baseSlot = 0u;
        if (active && prevEe && (topChanged || topCnt != prevCnt)) {
            const size_t eeStride = static_cast<size_t>(edgeU.primCount);
            for (uint32_t i = 0u; i < topCnt; ++i) prevEe[static_cast<size_t>(i) * eeStride + qIdx] = topSlot[i];
            if (topCnt < static_cast<uint32_t>(TOP_K)) {
                prevEe[static_cast<size_t>(topCnt) * eeStride + qIdx] = INVALID_ID;
            }
        }
        if (active && endpoint && sweptRanges) {
            topCnt = bvh8RemoveMidpointPartners<TOP_K>(topId, topCnt, eePair1, sweptRanges[faceU.vertexCount + qIdx]);
        }
        warpReserveSlots(topCnt, pairCounts + 1, baseSlot);
        for (uint32_t i = 0u; i < topCnt; ++i) {
            const uint32_t s = baseSlot + i;
            if (s < edgeU.maxPairs) {
                eePair0[s] = origE;
                eePair1[s] = topId[i];
            }
        }
        if (active && midpoint && sweptRanges) {
            const uint32_t begin = min(baseSlot, edgeU.maxPairs);
            sweptRanges[faceU.vertexCount + qIdx] = make_uint2(begin, min(topCnt, edgeU.maxPairs - begin));
        }
    }
}

#undef FCD_BVH_GRID_CONSTANT

__global__ void bvh8_clear_fast_flag_kernel(uint32_t* __restrict__ fastFlag) {
    waitForStream();
    if (fastFlag) *fastFlag = 0u;
}

__global__ void bvh8_check_pred_cfl_kernel(
    const float* __restrict__ pos,
    const float4* __restrict__ predPos4,
    uint32_t vertexCount,
    float threshSq,
    uint32_t* __restrict__ fastFlag
) {
    waitForStream();
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= vertexCount) return;
    const float3 p = readV3(pos, tid);
    const float4 pred4 = __ldg(predPos4 + tid);
    const float3 pred = make_float3(pred4.x, pred4.y, pred4.z);
    const float3 err = f3_sub(p, pred);
    if (f3_non_finite(p) || f3_non_finite(pred) || f3_dot(err, err) > threshSq) {
        atomicExch(fastFlag, 1u);
    }
}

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
    bool ringMore,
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
    cudaStream_t stream,
    bool runCflPass,
    bool savePredOnExact,
    bool oddPredCflStep
) {
    const uint32_t fTg = (faceU.primCount + 511u) / 512u;
    const uint32_t eTg = (edgeU.primCount + 511u) / 512u;
    const uint32_t vTg = (faceU.vertexCount + 511u) / 512u;
    constexpr uint32_t qTgSize = 128u;
    const uint32_t vtTgCount = (faceU.vertexCount + qTgSize - 1u) / qTgSize;
    const uint32_t eeTgCount = (edgeU.primCount + qTgSize - 1u) / qTgSize;
    const uint32_t totalBlocks = vtTgCount + eeTgCount;
    const bool boxTest = (faceU.queryRadius < FCD_BVH8_BOX_TEST_RADIUS);

    #define LAUNCH_BVH8_Q_IMPL(K, BT, FU, EU, QP, FF, PVT, PEE, SR) \
        launchKernel(stream, totalBlocks, qTgSize, ringMore ? bvh8_query_both_kernel<K, BT, true> : bvh8_query_both_kernel<K, BT, false>, \
            FU, EU, vtTgCount, QP, d_vertOrder, \
            d_faceVertsOrdered, d_edgeVertsOrdered, d_edgeChildMaxIDs, d_faceNodes, d_edgeNodes, \
            d_pairCounts, d_vtPairV, d_vtPairF, d_eePair0, d_eePair1, d_vertAdj8, FF, PVT, PEE, SR)
    #define LAUNCH_BVH8_Q(K, FU, EU, QP, FF, PVT, PEE, SR) \
        do { \
            if (boxTest) { \
                LAUNCH_BVH8_Q_IMPL(K, true, FU, EU, QP, FF, PVT, PEE, SR); \
            } else { \
                LAUNCH_BVH8_Q_IMPL(K, false, FU, EU, QP, FF, PVT, PEE, SR); \
            } \
        } while (0)

    if (oddPredCflStep) {
        const uint32_t cflBlocks = (faceU.vertexCount > 0u) ? ((faceU.vertexCount + 255u) / 256u) : 1u;
        launchKernel(stream, cflBlocks, 256, bvh8_check_pred_cfl_kernel,
            d_pos, d_predPos4, faceU.vertexCount, FCD_BVH8_PRED_CFL_R2_SCALE * faceU.queryRadiusSq, d_fastFlag
        );
        // Device-gated refresh (CUDA Graph safe, 0 host readback): leaves d_pos4 / d_prevPos4 untouched.
        launchKernel(stream, fTg + eTg + vTg, 512, bvh8_refit_both_bottom_kernel<true>,
            faceU, edgeU, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
            d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
            nullptr, d_predPos4, d_fastFlag, d_pairCounts
        );
        uint32_t startLvl = 3u;
        bool useAAsInput = true;
        Bvh8UpperParams up{};
        uint32_t totalUpperTgs = 0u;
        while (fcd_core_bvh8_upper_step(&faceU, &edgeU, startLvl, &up, &totalUpperTgs)) {
            launchKernel(stream, totalUpperTgs, 512, bvh8_refit_both_upper_kernel,
                faceU, edgeU, up,
                useAAsInput ? d_faceScratchA : d_faceScratchB,
                useAAsInput ? d_edgeScratchA : d_edgeScratchB,
                d_faceNodes, d_edgeNodes,
                useAAsInput ? d_faceScratchB : d_faceScratchA,
                useAAsInput ? d_edgeScratchB : d_edgeScratchA,
                d_fastFlag
            );
            startLvl += 3u;
            useAAsInput = !useAAsInput;
        }
        switch (bvhTopK) {
            case 4:  LAUNCH_BVH8_Q(4, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr);  break;
            case 8:  LAUNCH_BVH8_Q(8, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr);  break;
            case 12: LAUNCH_BVH8_Q(12, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr); break;
            case 16: LAUNCH_BVH8_Q(16, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr); break;
            default:
                if (bvhTopK <= 4)       { LAUNCH_BVH8_Q(4, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr); }
                else if (bvhTopK <= 8)  { LAUNCH_BVH8_Q(8, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr); }
                else if (bvhTopK <= 12) { LAUNCH_BVH8_Q(12, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr); }
                else                    { LAUNCH_BVH8_Q(16, faceU, edgeU, d_predPos4, d_fastFlag, d_prevVt, d_prevEe, nullptr); }
                break;
        }
        launchKernel(stream, 1, 1, bvh8_clear_fast_flag_kernel, d_fastFlag);
        return cudaGetLastError();
    }

    const bool swept = (faceU.predictScale > 0.0f);
    const bool useSweptRefit = swept || savePredOnExact;
    uint32_t* bottomFastFlag = (swept && runCflPass) ? d_fastFlag : nullptr;
    if (useSweptRefit) {
        if (savePredOnExact) {
            launchKernel(stream, fTg + eTg + vTg, 512, bvh8_refit_both_bottom_kernel<true, true>,
                faceU, edgeU, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
                d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
                d_pos4, d_predPos4, bottomFastFlag, d_pairCounts
            );
        } else {
            launchKernel(stream, fTg + eTg + vTg, 512, bvh8_refit_both_bottom_kernel<true, false>,
                faceU, edgeU, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
                d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
                d_pos4, d_predPos4, bottomFastFlag, d_pairCounts
            );
        }
    } else {
        launchKernel(stream, fTg + eTg + vTg, 512, bvh8_refit_both_bottom_kernel<false>,
            faceU, edgeU, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
            d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
            d_pos4, d_predPos4, nullptr, d_pairCounts
        );
    }

    uint32_t startLvl = 3u;
    bool useAAsInput = true;
    Bvh8UpperParams up{};
    uint32_t totalUpperTgs = 0u;
    while (fcd_core_bvh8_upper_step(&faceU, &edgeU, startLvl, &up, &totalUpperTgs)) {
        launchKernel(stream, totalUpperTgs, 512, bvh8_refit_both_upper_kernel,
            faceU, edgeU, up,
            useAAsInput ? d_faceScratchA : d_faceScratchB,
            useAAsInput ? d_edgeScratchA : d_edgeScratchB,
            d_faceNodes, d_edgeNodes,
            useAAsInput ? d_faceScratchB : d_faceScratchA,
            useAAsInput ? d_edgeScratchB : d_edgeScratchA,
            nullptr
        );
        startLvl += 3u;
        useAAsInput = !useAAsInput;
    }

    const float4* queryPos4 = swept ? d_predPos4 : d_pos4;
    const uint32_t* midFastFlag = (swept && runCflPass) ? d_fastFlag : nullptr;
    uint2* midRanges = (swept && runCflPass) ? d_sweptRanges : nullptr;

    switch (bvhTopK) {
        case 4:  LAUNCH_BVH8_Q(4, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges);  break;
        case 8:  LAUNCH_BVH8_Q(8, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges);  break;
        case 12: LAUNCH_BVH8_Q(12, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges); break;
        case 16: LAUNCH_BVH8_Q(16, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges); break;
        default:
            if (bvhTopK <= 4)       { LAUNCH_BVH8_Q(4, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges); }
            else if (bvhTopK <= 8)  { LAUNCH_BVH8_Q(8, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges); }
            else if (bvhTopK <= 12) { LAUNCH_BVH8_Q(12, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges); }
            else                    { LAUNCH_BVH8_Q(16, faceU, edgeU, queryPos4, midFastFlag, d_prevVt, d_prevEe, midRanges); }
            break;
    }

    if (swept && runCflPass) {
        Bvh8CudaParams faceU2 = faceU;
        Bvh8CudaParams edgeU2 = edgeU;
        const float secondScale = savePredOnExact ? FCD_BVH8_SECOND_PASS_CURRENT_POSE : (-2.0f * faceU.predictScale);
        faceU2.predictScale = secondScale;
        edgeU2.predictScale = secondScale;

        launchKernel(stream, fTg + eTg + vTg, 512, bvh8_refit_both_bottom_kernel<true>,
            faceU2, edgeU2, d_pos, d_prevPos4, d_faceVertsOrdered, d_edgeVertsOrdered,
            d_faceNodes, d_edgeNodes, d_faceScratchA, d_edgeScratchA,
            d_pos4, d_predPos4, d_fastFlag, d_pairCounts
        );

        startLvl = 3u;
        useAAsInput = true;
        while (fcd_core_bvh8_upper_step(&faceU2, &edgeU2, startLvl, &up, &totalUpperTgs)) {
            launchKernel(stream, totalUpperTgs, 512, bvh8_refit_both_upper_kernel,
                faceU2, edgeU2, up,
                useAAsInput ? d_faceScratchA : d_faceScratchB,
                useAAsInput ? d_edgeScratchA : d_edgeScratchB,
                d_faceNodes, d_edgeNodes,
                useAAsInput ? d_faceScratchB : d_faceScratchA,
                useAAsInput ? d_edgeScratchB : d_edgeScratchA,
                d_fastFlag
            );
            startLvl += 3u;
            useAAsInput = !useAAsInput;
        }

        const float4* secondQueryPos4 = savePredOnExact ? d_pos4 : d_predPos4;
        switch (bvhTopK) {
            case 4:  LAUNCH_BVH8_Q(4, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges);  break;
            case 8:  LAUNCH_BVH8_Q(8, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges);  break;
            case 12: LAUNCH_BVH8_Q(12, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges); break;
            case 16: LAUNCH_BVH8_Q(16, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges); break;
            default:
                if (bvhTopK <= 4)       { LAUNCH_BVH8_Q(4, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges); }
                else if (bvhTopK <= 8)  { LAUNCH_BVH8_Q(8, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges); }
                else if (bvhTopK <= 12) { LAUNCH_BVH8_Q(12, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges); }
                else                    { LAUNCH_BVH8_Q(16, faceU2, edgeU2, secondQueryPos4, d_fastFlag, nullptr, nullptr, d_sweptRanges); }
                break;
        }

        launchKernel(stream, 1, 1, bvh8_clear_fast_flag_kernel, d_fastFlag);
    }
    #undef LAUNCH_BVH8_Q
    #undef LAUNCH_BVH8_Q_IMPL

    return cudaGetLastError();
}

} // namespace fcd
