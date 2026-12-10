#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// Standalone 3D Dynamic Particle / Point-Cloud STNC Benchmark — CUDA Mirror
// 1:1 algorithmic & scenario mirror of bench/particles/ParticlesBench.swift
// and bench/particles/particles_kernels.metal (Issue #115).
// ============================================================================

static constexpr uint32_t P_INVALID = 0xFFFFFFFFu;
static constexpr float P_CFL_SCALE_SQ = 0.45f * 0.45f;

struct ParticleParams {
    uint32_t count;
    uint32_t hashBuckets;
    uint32_t hashMask;
    uint32_t numBlocks;
    float invCell;        // 1 / r (exact grid-hash)
    float invHashCell;    // 0.5 / r (2r rotating STNC hash)
    float radiusSq;
    uint32_t stepIdx;
    uint32_t stride;      // 0 = init-only, 1/2/4 = rebuild every N steps
    uint32_t useReverse;  // 1 = reverse-hint scatter, 0 = ablation
    uint32_t hashMode;    // 0 = 1-cell rotating 2r, 1 = 2x2x2 octant 2r
    uint32_t maxPairs;
};

__device__ __forceinline__ uint32_t pHashCell(int3 c) {
    return (static_cast<uint32_t>(c.x) * 73856093u)
         ^ (static_cast<uint32_t>(c.y) * 19349663u)
         ^ (static_cast<uint32_t>(c.z) * 83492791u);
}

__device__ __forceinline__ uint32_t pMix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float3 pRotatingShift(uint32_t phase) {
    return make_float3(
        ((phase & 1u) != 0u) ? 0.5f : 0.0f,
        ((phase & 2u) != 0u) ? 0.5f : 0.0f,
        ((phase & 4u) != 0u) ? 0.5f : 0.0f
    );
}

template <int K>
struct ParticleTopK {
    uint32_t id[K];
    float d2[K];
    float worst;
};

template <int K>
__device__ __forceinline__ ParticleTopK<K> pInitTopK(float r2) {
    ParticleTopK<K> t;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        t.id[k] = P_INVALID;
        t.d2[k] = r2;
    }
    t.worst = r2;
    return t;
}

template <int K>
__device__ __forceinline__ void pInsertTopK(ParticleTopK<K>& t, uint32_t candId, float d2) {
    if (d2 >= t.worst) return;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        if (t.id[k] == candId) return;
    }
    int maxIdx = 0;
    float maxVal = t.d2[0];
    #pragma unroll
    for (int k = 1; k < K; ++k) {
        if (t.d2[k] > maxVal) {
            maxVal = t.d2[k];
            maxIdx = k;
        }
    }
    if (d2 < maxVal) {
        t.id[maxIdx] = candId;
        t.d2[maxIdx] = d2;
        float w = t.d2[0];
        #pragma unroll
        for (int k = 1; k < K; ++k) {
            w = fmaxf(w, t.d2[k]);
        }
        t.worst = w;
    }
}

template <int K>
__device__ __forceinline__ void pPromoteTopM(ParticleTopK<K>& t, int mCount) {
    const int lim = (mCount < K) ? mCount : K;
    for (int i = 0; i < lim; ++i) {
        int best = i;
        float bestD = t.d2[i];
        for (int j = i + 1; j < K; ++j) {
            if (t.d2[j] < bestD) {
                bestD = t.d2[j];
                best = j;
            }
        }
        if (best != i) {
            uint32_t ti = t.id[i]; t.id[i] = t.id[best]; t.id[best] = ti;
            float td = t.d2[i]; t.d2[i] = t.d2[best]; t.d2[best] = td;
        }
    }
}

template <int K>
__device__ __forceinline__ void pEmitWarpPairs(
    uint32_t i, uint32_t count, const ParticleTopK<K>& top,
    uint32_t maxPairs, uint32_t* pairCount, uint32_t* outA, uint32_t* outB
) {
    uint32_t emitCnt = 0u;
    if (i < count) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            uint32_t j = top.id[k];
            if (j != P_INVALID && j > i) ++emitCnt;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t excl = emitCnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, excl, off);
        if (lane >= static_cast<uint32_t>(off)) excl += n;
    }
    uint32_t total = __shfl_sync(0xFFFFFFFFu, excl, 31);
    if (total == 0u) return;
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(pairCount, total);
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    uint32_t dst = base + (excl - emitCnt);
    if (i < count && emitCnt > 0u) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            uint32_t j = top.id[k];
            if (j != P_INVALID && j > i) {
                if (dst < maxPairs) { outA[dst] = i; outB[dst] = j; }
                ++dst;
            }
        }
    }
}

// ============================================================================
// Exact Baseline: 2-Pass Counting-Sort Uniform-Grid Spatial Hash
// ============================================================================
__global__ void p_grid_clear(ParticleParams u, uint32_t* counts, uint32_t* pairCount) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0u) *pairCount = 0u;
    if (tid < u.hashBuckets) counts[tid] = 0u;
}

__global__ void p_grid_count(ParticleParams u, const float4* __restrict__ pos, uint32_t* counts) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= u.count) return;
    float4 p = __ldg(pos + i);
    int3 c = make_int3(static_cast<int>(floorf(p.x * u.invCell)),
                       static_cast<int>(floorf(p.y * u.invCell)),
                       static_cast<int>(floorf(p.z * u.invCell)));
    atomicAdd(&counts[pHashCell(c) & u.hashMask], 1u);
}

__global__ void p_grid_scan_blocks(ParticleParams u, const uint32_t* counts, uint32_t* offsets, uint32_t* blockSums) {
    __shared__ uint32_t s[256];
    uint32_t lid = threadIdx.x;
    uint32_t idx = blockIdx.x * 256u + lid;
    uint32_t val = (idx < u.hashBuckets) ? counts[idx] : 0u;
    s[lid] = val;
    __syncthreads();
    for (uint32_t off = 1u; off < 256u; off <<= 1u) {
        uint32_t add = (lid >= off) ? s[lid - off] : 0u;
        __syncthreads();
        s[lid] += add;
        __syncthreads();
    }
    if (idx < u.hashBuckets) offsets[idx] = s[lid] - val;
    if (lid == 255u && blockIdx.x < u.numBlocks) blockSums[blockIdx.x] = s[255];
}

__global__ void p_grid_scan_top(ParticleParams u, uint32_t* blockSums) {
    if (threadIdx.x != 0u) return;
    uint32_t acc = 0u;
    for (uint32_t b = 0u; b < u.numBlocks; ++b) {
        uint32_t v = blockSums[b];
        blockSums[b] = acc;
        acc += v;
    }
}

__global__ void p_grid_add_blocks(ParticleParams u, uint32_t* offsets, const uint32_t* blockSums, uint32_t* cursors) {
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < u.hashBuckets) {
        uint32_t v = offsets[idx] + blockSums[blockIdx.x];
        offsets[idx] = v;
        cursors[idx] = v;
    }
}

__global__ void p_grid_scatter(ParticleParams u, const float4* __restrict__ pos, uint32_t* cursors, uint32_t* sortedIds) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= u.count) return;
    float4 p = __ldg(pos + i);
    int3 c = make_int3(static_cast<int>(floorf(p.x * u.invCell)),
                       static_cast<int>(floorf(p.y * u.invCell)),
                       static_cast<int>(floorf(p.z * u.invCell)));
    uint32_t dst = atomicAdd(&cursors[pHashCell(c) & u.hashMask], 1u);
    sortedIds[dst] = i;
}

template <int K>
__global__ void p_grid_query_topk(
    ParticleParams u, const float4* __restrict__ pos,
    const uint32_t* __restrict__ offsets, const uint32_t* __restrict__ counts,
    const uint32_t* __restrict__ sortedIds, uint32_t* topKOut,
    uint32_t* pairCount, uint32_t* outA, uint32_t* outB
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    ParticleTopK<K> top = pInitTopK<K>(u.radiusSq);
    if (i < u.count) {
        float4 pi = __ldg(pos + i);
        int3 cell = make_int3(static_cast<int>(floorf(pi.x * u.invCell)),
                              static_cast<int>(floorf(pi.y * u.invCell)),
                              static_cast<int>(floorf(pi.z * u.invCell)));
        for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    uint32_t b = pHashCell(make_int3(cell.x + dx, cell.y + dy, cell.z + dz)) & u.hashMask;
                    uint32_t start = __ldg(offsets + b);
                    uint32_t cnt = __ldg(counts + b);
                    for (uint32_t s = 0u; s < cnt; ++s) {
                        uint32_t j = __ldg(sortedIds + start + s);
                        if (j == i) continue;
                        float4 pj = __ldg(pos + j);
                        float dxp = pj.x - pi.x, dyp = pj.y - pi.y, dzp = pj.z - pi.z;
                        float d2 = dxp * dxp + dyp * dyp + dzp * dzp;
                        if (d2 < top.worst) pInsertTopK<K>(top, j, d2);
                    }
                }
            }
        }
        uint32_t base = i * K;
        #pragma unroll
        for (int k = 0; k < K; ++k) topKOut[base + k] = top.id[k];
    }
    pEmitWarpPairs<K>(i, u.count, top, u.maxPairs, pairCount, outA, outB);
}

// ============================================================================
// Topology-Free STNC for 3D Particles / Point Clouds
// ============================================================================
__global__ void p_stnc_cfl_clear(
    ParticleParams u, const float4* __restrict__ pos,
    const float4* __restrict__ lastHashPos, uint32_t* cflFlag, uint32_t* pairCount
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0u) {
        *pairCount = 0u;
        if (u.stepIdx == 0u) cflFlag[1] = 0u;
        uint32_t periodic = (u.stepIdx == 0u || (u.stride > 0u && (u.stepIdx % u.stride) == 0u)) ? 1u : 0u;
        cflFlag[0] = periodic;
    }
    bool fast = false;
    if (tid < u.count && u.stride > 1u && u.stepIdx > 0u) {
        float4 p = __ldg(pos + tid);
        float4 lp = __ldg(lastHashPos + tid);
        float dx = p.x - lp.x, dy = p.y - lp.y, dz = p.z - lp.z;
        fast = (dx * dx + dy * dy + dz * dz > u.radiusSq * P_CFL_SCALE_SQ);
    }
    if (__any_sync(0xFFFFFFFFu, fast) && ((threadIdx.x & 31u) == 0u)) {
        atomicExch(&cflFlag[0], 1u);
    }
}

__global__ void p_stnc_hash_clear(ParticleParams u, uint32_t* cflFlag, uint32_t* hashCounts) {
    if (cflFlag[0] == 0u) return;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid == 0u) atomicAdd(&cflFlag[1], 1u);
    if (tid < u.hashBuckets) hashCounts[tid] = 0u;
}

template <uint32_t HASH_SLOTS>
__global__ void p_stnc_hash_insert(
    ParticleParams u, const float4* __restrict__ pos, float4* lastHashPos,
    const uint32_t* cflFlag, uint32_t* hashCounts, uint32_t* hashTable
) {
    if (cflFlag[0] == 0u) return;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= u.count) return;
    float4 p4 = __ldg(pos + i);
    lastHashPos[i] = p4;
    uint32_t phase = cflFlag[1] - 1u;
    float3 shift = pRotatingShift(phase);
    int3 c = make_int3(static_cast<int>(floorf(p4.x * u.invHashCell + shift.x)),
                       static_cast<int>(floorf(p4.y * u.invHashCell + shift.y)),
                       static_cast<int>(floorf(p4.z * u.invHashCell + shift.z)));
    uint32_t b = pHashCell(c) & u.hashMask;
    uint32_t slot = atomicAdd(&hashCounts[b], 1u);
    if (slot < HASH_SLOTS) {
        hashTable[b * HASH_SLOTS + slot] = i;
    } else {
        uint32_t r = pMix32(i ^ (phase * 0x9E3779B9u) ^ b) % (slot + 1u);
        if (r < HASH_SLOTS) hashTable[b * HASH_SLOTS + r] = i;
    }
}

template <int K>
__device__ __forceinline__ void pTestCand(
    uint32_t i, float4 pi, uint32_t j, uint32_t count,
    const float4* __restrict__ pos, ParticleTopK<K>& top
) {
    if (j >= count || j == i) return;
    float4 pj = __ldg(pos + j);
    float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
    float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < top.worst) pInsertTopK<K>(top, j, d2);
}

template <int K, uint32_t HASH_SLOTS>
__global__ void p_stnc_step(
    ParticleParams u, const float4* __restrict__ pos,
    const uint32_t* __restrict__ cacheIn, uint32_t* cacheOut,
    uint32_t* revIn, uint32_t* revOut,
    const uint32_t* cflFlag, const uint32_t* __restrict__ hashCounts,
    const uint32_t* __restrict__ hashTable,
    uint32_t* pairCount, uint32_t* outA, uint32_t* outB
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    ParticleTopK<K> top = pInitTopK<K>(u.radiusSq);
    const bool doHash = (cflFlag[0] != 0u);

    if (i < u.count) {
        float4 pi = __ldg(pos + i);
        uint32_t base = i * K;

        // 1) Temporal reuse C_{t-1}(i)
        uint32_t ownCache[K];
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            uint32_t j = __ldg(cacheIn + base + k);
            ownCache[k] = j;
            pTestCand<K>(i, pi, j, u.count, pos, top);
        }

        // 2) Reverse-neighbor feedback R_{t-1}(i)
        if (u.useReverse != 0u) {
            uint32_t rBase = i * 4u;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t j = revIn[rBase + r];
                if (j != P_INVALID) {
                    revIn[rBase + r] = P_INVALID;
                    pTestCand<K>(i, pi, j, u.count, pos, top);
                }
            }
        }

        // 3) Dynamic cache-graph 2-hop propagation C_{t-1}(C_{t-1}(i))
        constexpr int nLim = (K < 8) ? K : 8;
        constexpr int pullLim = (K < 4) ? K : 4;
        uint32_t rotOff = (u.stepIdx * 2u) % static_cast<uint32_t>(K);
        for (int k = 0; k < nLim; ++k) {
            uint32_t nb = ownCache[k];
            if (nb >= u.count) continue;
            uint32_t nbBase = nb * K;
            for (int m = 0; m < pullLim; ++m) {
                pTestCand<K>(i, pi, __ldg(cacheIn + nbBase + m), u.count, pos, top);
            }
            if (K > 4) {
                uint32_t candR = __ldg(cacheIn + nbBase + ((rotOff + k) % static_cast<uint32_t>(K)));
                pTestCand<K>(i, pi, candR, u.count, pos, top);
            }
        }

        // 4) Periodic / CFL-gated rotating 2r spatial-hash reseeding
        if (doHash) {
            uint32_t phase = cflFlag[1] - 1u;
            float3 shift = pRotatingShift(phase);
            float gpx = pi.x * u.invHashCell + shift.x;
            float gpy = pi.y * u.invHashCell + shift.y;
            float gpz = pi.z * u.invHashCell + shift.z;
            int cx = static_cast<int>(floorf(gpx));
            int cy = static_cast<int>(floorf(gpy));
            int cz = static_cast<int>(floorf(gpz));
            if (u.hashMode == 0u && u.stepIdx > 0u) {
                uint32_t b = pHashCell(make_int3(cx, cy, cz)) & u.hashMask;
                uint32_t cnt = min(__ldg(hashCounts + b), HASH_SLOTS);
                uint32_t hBase = b * HASH_SLOTS;
                for (uint32_t s = 0u; s < cnt; ++s) {
                    pTestCand<K>(i, pi, __ldg(hashTable + hBase + s), u.count, pos, top);
                }
            } else {
                int ox = ((gpx - cx) < 0.5f) ? -1 : 1;
                int oy = ((gpy - cy) < 0.5f) ? -1 : 1;
                int oz = ((gpz - cz) < 0.5f) ? -1 : 1;
                for (int iz = 0; iz <= 1; ++iz) {
                    int dz = (iz == 0) ? 0 : oz;
                    for (int iy = 0; iy <= 1; ++iy) {
                        int dy = (iy == 0) ? 0 : oy;
                        for (int ix = 0; ix <= 1; ++ix) {
                            int dx = (ix == 0) ? 0 : ox;
                            uint32_t b = pHashCell(make_int3(cx + dx, cy + dy, cz + dz)) & u.hashMask;
                            uint32_t cnt = min(__ldg(hashCounts + b), HASH_SLOTS);
                            uint32_t hBase = b * HASH_SLOTS;
                            for (uint32_t s = 0u; s < cnt; ++s) {
                                pTestCand<K>(i, pi, __ldg(hashTable + hBase + s), u.count, pos, top);
                            }
                        }
                    }
                }
            }
        }

        // 5) Best-first 2-hop refinement around top-2 hits
        pPromoteTopM<K>(top, 2);
        for (int k = 0; k < 2; ++k) {
            uint32_t nb = top.id[k];
            if (nb >= u.count) continue;
            uint32_t nbBase = nb * K;
            for (int m = 0; m < pullLim; ++m) {
                pTestCand<K>(i, pi, __ldg(cacheIn + nbBase + m), u.count, pos, top);
            }
        }

        pPromoteTopM<K>(top, 4);
        #pragma unroll
        for (int k = 0; k < K; ++k) cacheOut[base + k] = top.id[k];

        // 6) Continuous reverse-hint scatter R_t
        if (u.useReverse != 0u) {
            constexpr int scatLim = (K < 4) ? K : 4;
            uint32_t slotBase = pMix32(i ^ u.stepIdx) & 3u;
            #pragma unroll
            for (int k = 0; k < scatLim; ++k) {
                uint32_t j = top.id[k];
                if (j < u.count) {
                    uint32_t slot = (slotBase + k) & 3u;
                    revOut[j * 4u + slot] = i;
                }
            }
        }
    }

    pEmitWarpPairs<K>(i, u.count, top, u.maxPairs, pairCount, outA, outB);
}

// ============================================================================
// Host Scenario Generators (Bit-for-Bit Mirror of ParticlesBench.swift)
// ============================================================================
struct SplitMix64 {
    uint64_t state;
    uint64_t next() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float nextFloat() {
        return static_cast<float>(next() >> 40) / static_cast<float>(1u << 24);
    }
};

struct ParticleScenario {
    std::string name;
    int count;
    float radius;
    int steps;
    std::vector<int> evalSteps;
    int splitIdx;
    std::vector<std::vector<float4>> frames;
};

static ParticleScenario makeShearingClouds(int count = 32768, float radius = 0.032f, int steps = 32) {
    SplitMix64 rng{0x123456789ABCDEF0ULL};
    int half = count / 2;
    std::vector<float4> base(count);
    for (int i = 0; i < half; ++i)
        base[i] = make_float4(rng.nextFloat(), rng.nextFloat(), rng.nextFloat() * 0.24f, 0.0f);
    for (int i = half; i < count; ++i)
        base[i] = make_float4(rng.nextFloat(), rng.nextFloat(), 0.22f + rng.nextFloat() * 0.24f, 0.0f);
    std::vector<std::vector<float4>> frames;
    float vStep = 0.11f * radius;
    for (int s = 0; s < steps; ++s) {
        auto f = base;
        float dx = s * vStep, dy = sinf(s * 0.25f) * 0.08f * radius;
        for (int i = half; i < count; ++i) { f[i].x += dx; f[i].y += dy; }
        frames.push_back(std::move(f));
    }
    return {"32K Shearing Clouds", count, radius, steps, {8, 16, 24, 31}, half, std::move(frames)};
}

static ParticleScenario makeCollidingClusters(int count = 32768, float radius = 0.032f, int steps = 32) {
    SplitMix64 rng{0x2468ACE013579BDFULL};
    int half = count / 2;
    std::vector<float4> base(count);
    float ballR = 0.34f;
    auto sampleBall = [&](float cx) {
        while (true) {
            float x = rng.nextFloat() * 2.0f - 1.0f;
            float y = rng.nextFloat() * 2.0f - 1.0f;
            float z = rng.nextFloat() * 2.0f - 1.0f;
            if (x * x + y * y + z * z <= 1.0f) return make_float4(cx + x * ballR, y * ballR, z * ballR, 0.0f);
        }
    };
    float gap = 2.5f * radius;
    for (int i = 0; i < half; ++i) base[i] = sampleBall(-(ballR + gap * 0.5f));
    for (int i = half; i < count; ++i) base[i] = sampleBall(+(ballR + gap * 0.5f));
    std::vector<std::vector<float4>> frames;
    float vStep = 0.11f * radius;
    for (int s = 0; s < steps; ++s) {
        auto f = base;
        float d = s * vStep;
        for (int i = 0; i < half; ++i) f[i].x += d;
        for (int i = half; i < count; ++i) f[i].x -= d;
        frames.push_back(std::move(f));
    }
    return {"32K Colliding Clusters", count, radius, steps, {14, 20, 26, 31}, half, std::move(frames)};
}

static ParticleScenario makeSwirlingVortex(int count = 32768, float radius = 0.036f, int steps = 32) {
    SplitMix64 rng{0xCAFEBABE11223344ULL};
    std::vector<float4> cur(count);
    for (int i = 0; i < count; ++i)
        cur[i] = make_float4(rng.nextFloat() - 0.5f, rng.nextFloat() - 0.5f, rng.nextFloat() - 0.5f, 0.0f);
    std::vector<std::vector<float4>> frames;
    float dt = 0.14f * radius;
    for (int s = 0; s < steps; ++s) {
        frames.push_back(cur);
        for (int i = 0; i < count; ++i) {
            float4 p = cur[i];
            float r2 = p.x * p.x + p.y * p.y + 0.04f;
            float omega = dt / sqrtf(r2);
            float vx = -p.y * omega * 0.45f;
            float vy =  p.x * omega * 0.45f;
            float vz = sinf(p.x * 6.0f + p.y * 6.0f) * dt * 0.35f;
            cur[i] = make_float4(p.x + vx, p.y + vy, p.z + vz, 0.0f);
        }
    }
    return {"32K Swirling Vortex", count, radius, steps, {8, 16, 24, 31}, 0, std::move(frames)};
}

static ParticleScenario makeGranularPile(int count = 65536, float radius = 0.028f, int steps = 32) {
    SplitMix64 rng{0xDEADBEEF87654321ULL};
    std::vector<float4> cur(count);
    for (int i = 0; i < count; ++i)
        cur[i] = make_float4(rng.nextFloat(), rng.nextFloat(), rng.nextFloat() * 0.85f, 0.0f);
    std::vector<std::vector<float4>> frames;
    float settle = 0.10f * radius;
    for (int s = 0; s < steps; ++s) {
        frames.push_back(cur);
        float shear = cosf(s * 0.3f) * 0.08f * radius;
        for (int i = 0; i < count; ++i) {
            float4 p = cur[i];
            p.z = fmaxf(0.0f, p.z - settle * (0.2f + 0.8f * p.z));
            p.x += shear * p.z;
            cur[i] = p;
        }
    }
    return {"64K Dense Granular Pile", count, radius, steps, {8, 16, 24, 31}, 0, std::move(frames)};
}

static ParticleScenario makeDensityBox(int count, float targetDegree, float radius = 0.04f, int steps = 24) {
    float volSphere = (4.0f / 3.0f) * 3.14159265358979323846f * radius * radius * radius;
    float L = powf(static_cast<float>(count) * volSphere / targetDegree, 1.0f / 3.0f);
    SplitMix64 rng{0x55AA55AA00000000ULL ^ static_cast<uint64_t>(static_cast<int>(targetDegree * 100.0f))};
    std::vector<float4> cur(count);
    std::vector<float3> vel(count);
    float speed = 0.11f * radius;
    for (int i = 0; i < count; ++i) {
        cur[i] = make_float4(rng.nextFloat() * L, rng.nextFloat() * L, rng.nextFloat() * L, 0.0f);
        float vx = rng.nextFloat() * 2.0f - 1.0f;
        float vy = rng.nextFloat() * 2.0f - 1.0f;
        float vz = rng.nextFloat() * 2.0f - 1.0f;
        float inv = speed / fmaxf(1e-6f, sqrtf(vx * vx + vy * vy + vz * vz));
        vel[i] = make_float3(vx * inv, vy * inv, vz * inv);
    }
    std::vector<std::vector<float4>> frames;
    for (int s = 0; s < steps; ++s) {
        frames.push_back(cur);
        for (int i = 0; i < count; ++i) {
            float px = cur[i].x + vel[i].x, py = cur[i].y + vel[i].y, pz = cur[i].z + vel[i].z;
            if (px < 0.0f || px > L) { vel[i].x = -vel[i].x; px = fminf(fmaxf(px, 0.0f), L); }
            if (py < 0.0f || py > L) { vel[i].y = -vel[i].y; py = fminf(fmaxf(py, 0.0f), L); }
            if (pz < 0.0f || pz > L) { vel[i].z = -vel[i].z; pz = fminf(fmaxf(pz, 0.0f), L); }
            cur[i] = make_float4(px, py, pz, 0.0f);
        }
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "32K Box (target d=%.0f)", targetDegree);
    return {buf, count, radius, steps, {10, 16, 23}, 0, std::move(frames)};
}

// ============================================================================
// Exact CPU Spatial-Hash Oracle
// ============================================================================
struct OracleMetrics {
    double meanDegree;
    int maxDegree;
    std::unordered_set<uint64_t> allPairs, critPairs, topKPairs, crossCritPairs;
};

static inline uint64_t packPair(uint32_t a, uint32_t b) {
    uint32_t lo = (a < b) ? a : b, hi = (a < b) ? b : a;
    return (static_cast<uint64_t>(lo) << 32) | hi;
}

static inline uint64_t cellKey(int32_t cx, int32_t cy, int32_t cz) {
    uint64_t ux = static_cast<uint32_t>(cx) & 0x1FFFFFu;
    uint64_t uy = static_cast<uint32_t>(cy) & 0x1FFFFFu;
    uint64_t uz = static_cast<uint32_t>(cz) & 0x1FFFFFu;
    return (ux << 42) | (uy << 21) | uz;
}

static OracleMetrics evaluateOracle(const std::vector<float4>& pos, float radius, int K, int splitIdx = 0) {
    const int n = static_cast<int>(pos.size());
    const float invCell = 1.0f / radius;
    const float r2 = radius * radius;
    const float critR2 = (0.5f * radius) * (0.5f * radius);

    std::unordered_map<uint64_t, std::vector<int>> grid;
    grid.reserve(n);
    for (int i = 0; i < n; ++i) {
        int32_t cx = static_cast<int32_t>(floorf(pos[i].x * invCell));
        int32_t cy = static_cast<int32_t>(floorf(pos[i].y * invCell));
        int32_t cz = static_cast<int32_t>(floorf(pos[i].z * invCell));
        grid[cellKey(cx, cy, cz)].push_back(i);
    }

    OracleMetrics out{};
    out.allPairs.reserve(n * 4);
    out.topKPairs.reserve(n * 4);
    int64_t degSum = 0;
    int maxDeg = 0;
    std::vector<std::pair<float, uint32_t>> nbrs;
    nbrs.reserve(64);

    for (int i = 0; i < n; ++i) {
        float4 pi = pos[i];
        int32_t cx = static_cast<int32_t>(floorf(pi.x * invCell));
        int32_t cy = static_cast<int32_t>(floorf(pi.y * invCell));
        int32_t cz = static_cast<int32_t>(floorf(pi.z * invCell));
        nbrs.clear();
        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    auto it = grid.find(cellKey(cx + dx, cy + dy, cz + dz));
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        if (j == i) continue;
                        float dxp = pos[j].x - pi.x, dyp = pos[j].y - pi.y, dzp = pos[j].z - pi.z;
                        float d2 = dxp * dxp + dyp * dyp + dzp * dzp;
                        if (d2 < r2) {
                            nbrs.push_back({d2, static_cast<uint32_t>(j)});
                            if (j > i) {
                                uint64_t pk = packPair(i, j);
                                out.allPairs.insert(pk);
                                if (d2 < critR2) {
                                    out.critPairs.insert(pk);
                                    if (splitIdx > 0 && i < splitIdx && j >= splitIdx) out.crossCritPairs.insert(pk);
                                }
                            }
                        }
                    }
                }
            }
        }
        degSum += static_cast<int64_t>(nbrs.size());
        if (static_cast<int>(nbrs.size()) > maxDeg) maxDeg = static_cast<int>(nbrs.size());
        if (static_cast<int>(nbrs.size()) > K) {
            std::sort(nbrs.begin(), nbrs.end());
        }
        int lim = std::min(K, static_cast<int>(nbrs.size()));
        for (int m = 0; m < lim; ++m) {
            uint32_t j = nbrs[m].second;
            if (j > static_cast<uint32_t>(i)) out.topKPairs.insert(packPair(i, j));
        }
    }
    out.meanDegree = static_cast<double>(degSum) / std::max(1, n);
    out.maxDegree = maxDeg;
    return out;
}

// ============================================================================
// CUDA Runner (Device-Only GPU Event Timing + Exact Oracle Check)
// ============================================================================
struct AlgoSpec {
    std::string label;
    bool isGrid;
    uint32_t stride;
    bool useReverse;
    bool octantHash;
};

struct RunEval {
    double gpuMs;
    double topKRecall;
    double critRecall;
    double allRecall;
    bool hasCross;
    double crossCritRecall;
    int invalid;
};

template <int K>
struct ParticleCudaRunner {
    static constexpr uint32_t HASH_SLOTS = (K > 16) ? 32u : 16u;
    int count;
    uint32_t buckets;
    uint32_t maxPairs;

    float4 *d_frames = nullptr, *d_lastHashPos = nullptr;
    uint32_t *d_counts = nullptr, *d_offsets = nullptr, *d_blockSums = nullptr, *d_cursors = nullptr, *d_sortedIds = nullptr;
    uint32_t *d_cacheA = nullptr, *d_cacheB = nullptr, *d_revA = nullptr, *d_revB = nullptr;
    uint32_t *d_hashCounts = nullptr, *d_hashTable = nullptr, *d_cflFlag = nullptr, *d_pairCount = nullptr;
    uint32_t *d_outA = nullptr, *d_outB = nullptr;
    cudaEvent_t evStart{}, evEnd{};

    explicit ParticleCudaRunner(int n, int maxSteps) : count(n) {
        buckets = 1024u;
        while (buckets < static_cast<uint32_t>(n) * 2u) buckets <<= 1u;
        maxPairs = static_cast<uint32_t>(n * K);
        cudaMalloc(&d_frames, static_cast<size_t>(maxSteps) * n * sizeof(float4));
        cudaMalloc(&d_lastHashPos, n * sizeof(float4));
        cudaMalloc(&d_counts, buckets * sizeof(uint32_t));
        cudaMalloc(&d_offsets, buckets * sizeof(uint32_t));
        cudaMalloc(&d_blockSums, (buckets / 256u) * sizeof(uint32_t));
        cudaMalloc(&d_cursors, buckets * sizeof(uint32_t));
        cudaMalloc(&d_sortedIds, n * sizeof(uint32_t));
        cudaMalloc(&d_cacheA, static_cast<size_t>(n) * K * sizeof(uint32_t));
        cudaMalloc(&d_cacheB, static_cast<size_t>(n) * K * sizeof(uint32_t));
        cudaMalloc(&d_revA, static_cast<size_t>(n) * 4u * sizeof(uint32_t));
        cudaMalloc(&d_revB, static_cast<size_t>(n) * 4u * sizeof(uint32_t));
        cudaMalloc(&d_hashCounts, buckets * sizeof(uint32_t));
        cudaMalloc(&d_hashTable, static_cast<size_t>(buckets) * HASH_SLOTS * sizeof(uint32_t));
        cudaMalloc(&d_cflFlag, 4u * sizeof(uint32_t));
        cudaMalloc(&d_pairCount, sizeof(uint32_t));
        cudaMalloc(&d_outA, maxPairs * sizeof(uint32_t));
        cudaMalloc(&d_outB, maxPairs * sizeof(uint32_t));
        cudaEventCreate(&evStart);
        cudaEventCreate(&evEnd);
    }

    ~ParticleCudaRunner() {
        cudaFree(d_frames); cudaFree(d_lastHashPos);
        cudaFree(d_counts); cudaFree(d_offsets); cudaFree(d_blockSums); cudaFree(d_cursors); cudaFree(d_sortedIds);
        cudaFree(d_cacheA); cudaFree(d_cacheB); cudaFree(d_revA); cudaFree(d_revB);
        cudaFree(d_hashCounts); cudaFree(d_hashTable); cudaFree(d_cflFlag); cudaFree(d_pairCount);
        cudaFree(d_outA); cudaFree(d_outB);
        cudaEventDestroy(evStart); cudaEventDestroy(evEnd);
    }

    void uploadFrames(const ParticleScenario& sc) {
        for (int s = 0; s < sc.steps; ++s) {
            cudaMemcpy(d_frames + static_cast<size_t>(s) * count, sc.frames[s].data(),
                       count * sizeof(float4), cudaMemcpyHostToDevice);
        }
    }

    void reset() {
        cudaMemset(d_cacheA, 0xFF, static_cast<size_t>(count) * K * sizeof(uint32_t));
        cudaMemset(d_cacheB, 0xFF, static_cast<size_t>(count) * K * sizeof(uint32_t));
        cudaMemset(d_revA, 0xFF, static_cast<size_t>(count) * 4u * sizeof(uint32_t));
        cudaMemset(d_revB, 0xFF, static_cast<size_t>(count) * 4u * sizeof(uint32_t));
        cudaMemset(d_cflFlag, 0, 4u * sizeof(uint32_t));
    }

    RunEval runScenario(const ParticleScenario& sc, const AlgoSpec& spec,
                        const std::unordered_map<int, OracleMetrics>& oracles, int rounds = 5) {
        ParticleParams u{};
        u.count = count;
        u.hashBuckets = buckets;
        u.hashMask = buckets - 1u;
        u.numBlocks = buckets / 256u;
        u.invCell = 1.0f / sc.radius;
        u.invHashCell = 0.5f / sc.radius;
        u.radiusSq = sc.radius * sc.radius;
        u.stride = spec.stride;
        u.useReverse = spec.useReverse ? 1u : 0u;
        u.hashMode = spec.octantHash ? 1u : 0u;
        u.maxPairs = maxPairs;

        const uint32_t pTg = (count + 255u) / 256u;
        const uint32_t bTg = (buckets + 255u) / 256u;

        std::vector<uint32_t> hA(maxPairs), hB(maxPairs);
        std::vector<double> runAvgMs;
        double topKRecSum = 0.0, critRecSum = 0.0, allRecSum = 0.0, crossRecSum = 0.0;
        int evalN = 0, crossEvalN = 0, invalidCnt = 0;

        for (int rIdx = 0; rIdx <= rounds; ++rIdx) {
            reset();
            int parity = 0;
            std::vector<std::unordered_set<uint64_t>> recentPairs;

            if (rIdx > 0) cudaEventRecord(evStart);
            for (int s = 0; s < sc.steps; ++s) {
                u.stepIdx = static_cast<uint32_t>(s);
                const float4* d_pos = d_frames + static_cast<size_t>(s) * count;
                if (spec.isGrid) {
                    p_grid_clear<<<bTg, 256>>>(u, d_counts, d_pairCount);
                    p_grid_count<<<pTg, 256>>>(u, d_pos, d_counts);
                    p_grid_scan_blocks<<<bTg, 256>>>(u, d_counts, d_offsets, d_blockSums);
                    p_grid_scan_top<<<1, 1>>>(u, d_blockSums);
                    p_grid_add_blocks<<<bTg, 256>>>(u, d_offsets, d_blockSums, d_cursors);
                    p_grid_scatter<<<pTg, 256>>>(u, d_pos, d_cursors, d_sortedIds);
                    p_grid_query_topk<K><<<pTg, 256>>>(u, d_pos, d_offsets, d_counts, d_sortedIds, d_cacheA, d_pairCount, d_outA, d_outB);
                } else {
                    uint32_t* cIn  = (parity == 0) ? d_cacheA : d_cacheB;
                    uint32_t* cOut = (parity == 0) ? d_cacheB : d_cacheA;
                    uint32_t* rIn  = (parity == 0) ? d_revA   : d_revB;
                    uint32_t* rOut = (parity == 0) ? d_revB   : d_revA;
                    parity ^= 1;
                    p_stnc_cfl_clear<<<pTg, 256>>>(u, d_pos, d_lastHashPos, d_cflFlag, d_pairCount);
                    p_stnc_hash_clear<<<bTg, 256>>>(u, d_cflFlag, d_hashCounts);
                    p_stnc_hash_insert<HASH_SLOTS><<<pTg, 256>>>(u, d_pos, d_lastHashPos, d_cflFlag, d_hashCounts, d_hashTable);
                    p_stnc_step<K, HASH_SLOTS><<<pTg, 256>>>(u, d_pos, cIn, cOut, rIn, rOut, d_cflFlag, d_hashCounts, d_hashTable, d_pairCount, d_outA, d_outB);
                }

                if (rIdx == 0) {
                    cudaDeviceSynchronize();
                    uint32_t pCnt = 0;
                    cudaMemcpy(&pCnt, d_pairCount, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    if (pCnt > maxPairs) pCnt = maxPairs;
                    cudaMemcpy(hA.data(), d_outA, pCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    cudaMemcpy(hB.data(), d_outB, pCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost);

                    std::unordered_set<uint64_t> curSet;
                    curSet.reserve(pCnt);
                    const auto& framePos = sc.frames[s];
                    float r2Eps = sc.radius * sc.radius * 1.0001f;
                    bool checkDist = (oracles.find(s) != oracles.end());
                    for (uint32_t k = 0; k < pCnt; ++k) {
                        uint32_t a = hA[k], b = hB[k];
                        if (a >= static_cast<uint32_t>(count) || b >= static_cast<uint32_t>(count) || a >= b) {
                            ++invalidCnt;
                            continue;
                        }
                        if (checkDist) {
                            float dx = framePos[b].x - framePos[a].x;
                            float dy = framePos[b].y - framePos[a].y;
                            float dz = framePos[b].z - framePos[a].z;
                            if (dx * dx + dy * dy + dz * dz > r2Eps) ++invalidCnt;
                        }
                        curSet.insert(packPair(a, b));
                    }
                    recentPairs.push_back(std::move(curSet));
                    if (recentPairs.size() > 3) recentPairs.erase(recentPairs.begin());

                    auto oit = oracles.find(s);
                    if (oit != oracles.end()) {
                        const auto& orc = oit->second;
                        const auto& cur = recentPairs.back();
                        std::unordered_set<uint64_t> union3 = cur;
                        for (size_t pi = 0; pi + 1 < recentPairs.size(); ++pi) {
                            union3.insert(recentPairs[pi].begin(), recentPairs[pi].end());
                        }
                        int hitTopK = 0, hitCrit = 0, hitAll = 0;
                        for (uint64_t pk : orc.topKPairs) if (cur.count(pk)) ++hitTopK;
                        for (uint64_t pk : orc.critPairs) if (union3.count(pk)) ++hitCrit;
                        for (uint64_t pk : orc.allPairs)  if (cur.count(pk)) ++hitAll;
                        topKRecSum += orc.topKPairs.empty() ? 100.0 : 100.0 * hitTopK / orc.topKPairs.size();
                        critRecSum += orc.critPairs.empty() ? 100.0 : 100.0 * hitCrit / orc.critPairs.size();
                        allRecSum  += orc.allPairs.empty()  ? 100.0 : 100.0 * hitAll  / orc.allPairs.size();
                        if (!orc.crossCritPairs.empty()) {
                            int hitCross = 0;
                            for (uint64_t pk : orc.crossCritPairs) if (union3.count(pk)) ++hitCross;
                            crossRecSum += 100.0 * hitCross / orc.crossCritPairs.size();
                            ++crossEvalN;
                        }
                        ++evalN;
                    }
                }
            }
            if (rIdx > 0) {
                cudaEventRecord(evEnd);
                cudaEventSynchronize(evEnd);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, evStart, evEnd);
                runAvgMs.push_back(static_cast<double>(ms) / sc.steps);
            }
        }
        std::sort(runAvgMs.begin(), runAvgMs.end());
        return {
            runAvgMs[runAvgMs.size() / 2],
            topKRecSum / std::max(1, evalN),
            critRecSum / std::max(1, evalN),
            allRecSum / std::max(1, evalN),
            crossEvalN > 0,
            crossEvalN > 0 ? (crossRecSum / crossEvalN) : 0.0,
            invalidCnt
        };
    }
};

template <int K>
static void runDensityForK(
    const ParticleScenario& sc, float targetD, int rounds,
    std::ostringstream& md, std::ostringstream& csv
) {
    std::unordered_map<int, OracleMetrics> oracles;
    double degSum = 0.0;
    for (int es : sc.evalSteps) {
        oracles.emplace(es, evaluateOracle(sc.frames[es], sc.radius, K));
        degSum += oracles[es].meanDegree;
    }
    double actualD = degSum / sc.evalSteps.size();
    ParticleCudaRunner<K> runner(sc.count, sc.steps);
    runner.uploadFrames(sc);
    AlgoSpec gSpec{"grid-hash", true, 1u, false, false};
    AlgoSpec sSpec{"stnc", false, 4u, true, true};
    RunEval evGrid = runner.runScenario(sc, gSpec, oracles, rounds);
    RunEval evStnc = runner.runScenario(sc, sSpec, oracles, rounds);
    double sp = evGrid.gpuMs / std::max(1e-6, evStnc.gpuMs);
    char line[256];
    std::snprintf(line, sizeof(line), "| %.0f | %.1f | %d | %.3f | %.3f | %.2fx | %.2f%% | %.2f%% | %.2f%% | %.2f%% | %d |",
                  targetD, actualD, K, evGrid.gpuMs, evStnc.gpuMs, sp,
                  evStnc.topKRecall, evStnc.critRecall, evGrid.allRecall, evStnc.allRecall, evGrid.invalid + evStnc.invalid);
    std::printf("%s\n", line);
    md << line << "\n";
    char cline[256];
    std::snprintf(cline, sizeof(cline), "%.0f,%.2f,%d,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
                  targetD, actualD, K, evGrid.gpuMs, evStnc.gpuMs, sp,
                  evStnc.topKRecall, evStnc.critRecall, evGrid.allRecall, evStnc.allRecall, evGrid.invalid + evStnc.invalid);
    csv << cline;
}

int main(int argc, char** argv) {
    std::string outDir;
    int rounds = 5;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) outDir = argv[++i];
        else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "ERROR: No CUDA device available.\n");
        return 2;
    }

    std::ostringstream md, exp1Csv, exp2Csv;
    exp1Csv << "scene,N,mean_deg,algo,gpu_ms,speedup_vs_grid,topk_recall,crit_recall,all_recall,invalid\n";
    exp2Csv << "target_deg,actual_deg,K,grid_ms,stnc_ms,speedup,topk_recall,crit_recall,all_recall_exact_kcap,all_recall_stnc,invalid\n";

    auto emit = [&](const std::string& s) {
        std::printf("%s\n", s.c_str());
        md << s << "\n";
    };

    char hdr[256];
    std::snprintf(hdr, sizeof(hdr), "# 3D Dynamic Particle / Point-Cloud STNC Benchmark (`%s`, CUDA sm_%d%d)",
                  prop.name, prop.major, prop.minor);
    emit(hdr);
    std::snprintf(hdr, sizeof(hdr), "Standalone non-cloth generalization & 3D $K$-saturation study (Issue #115) | Exact CPU spatial-hash oracle | Median-of-%d device-only GPU timing\n", rounds);
    emit(hdr);

    // Experiment 1: 4 Dynamic 3D Particle Scenarios (K = 8)
    emit("## 1. Non-Cloth Dynamic 3D Particle Scenarios (`K = 8`)\n");
    std::vector<ParticleScenario> scenarios;
    scenarios.push_back(makeShearingClouds());
    scenarios.push_back(makeCollidingClusters());
    scenarios.push_back(makeSwirlingVortex());
    scenarios.push_back(makeGranularPile());

    std::vector<AlgoSpec> algos = {
        {"grid-hash (exact)",            true,  1u, false, false},
        {"stnc (octant s=4)",            false, 4u, true,  true},
        {"stnc (1-cell s=2)",            false, 2u, true,  false},
        {"stnc (init-only / no-reseed)", false, 0u, true,  true},
        {"stnc (octant s=4, no-rev)",    false, 4u, false, true},
    };

    std::vector<double> totMs(algos.size(), 0.0), totTopK(algos.size(), 0.0), totCrit(algos.size(), 0.0), totAll(algos.size(), 0.0);
    std::vector<int> totInv(algos.size(), 0);

    for (const auto& sc : scenarios) {
        std::unordered_map<int, OracleMetrics> oracles;
        double degSum = 0.0;
        int maxDeg = 0;
        for (int es : sc.evalSteps) {
            oracles.emplace(es, evaluateOracle(sc.frames[es], sc.radius, 8, sc.splitIdx));
            degSum += oracles[es].meanDegree;
            if (oracles[es].maxDegree > maxDeg) maxDeg = oracles[es].maxDegree;
        }
        double avgDeg = degSum / sc.evalSteps.size();
        bool hasCross = (sc.splitIdx > 0);
        std::snprintf(hdr, sizeof(hdr), "### %s (`%d` particles, `r=%.3f`, mean deg `%.1f`, max deg `%d`)",
                      sc.name.c_str(), sc.count, sc.radius, avgDeg, maxDeg);
        emit(hdr);
        if (hasCross) {
            emit("| Method | GPU ms/step | Speedup | Top-8 Recall | Crit (`<0.5r`) | Inter-Cluster Crit | All-Pairs Recall | Invalid |");
            emit("|---|---:|---:|---:|---:|---:|---:|---:|");
        } else {
            emit("| Method | GPU ms/step | Speedup | Top-8 Recall | Crit (`<0.5r`) | All-Pairs Recall | Invalid |");
            emit("|---|---:|---:|---:|---:|---:|---:|");
        }

        ParticleCudaRunner<8> runner(sc.count, sc.steps);
        runner.uploadFrames(sc);
        double gridMs = 0.0;
        for (size_t ai = 0; ai < algos.size(); ++ai) {
            RunEval ev = runner.runScenario(sc, algos[ai], oracles, rounds);
            if (algos[ai].isGrid) gridMs = ev.gpuMs;
            double sp = gridMs / std::max(1e-6, ev.gpuMs);
            char row[256];
            if (hasCross) {
                char cc[32];
                if (ev.hasCross) std::snprintf(cc, sizeof(cc), "%.2f%%", ev.crossCritRecall);
                else std::snprintf(cc, sizeof(cc), "—");
                std::snprintf(row, sizeof(row), "| %s | %.3f | %.2fx | %.2f%% | %.2f%% | %s | %.2f%% | %d |",
                              algos[ai].label.c_str(), ev.gpuMs, sp, ev.topKRecall, ev.critRecall, cc, ev.allRecall, ev.invalid);
            } else {
                std::snprintf(row, sizeof(row), "| %s | %.3f | %.2fx | %.2f%% | %.2f%% | %.2f%% | %d |",
                              algos[ai].label.c_str(), ev.gpuMs, sp, ev.topKRecall, ev.critRecall, ev.allRecall, ev.invalid);
            }
            emit(row);
            char crow[256];
            std::snprintf(crow, sizeof(crow), "%s,%d,%.2f,%s,%.4f,%.3f,%.3f,%.3f,%.3f,%d\n",
                          sc.name.c_str(), sc.count, avgDeg, algos[ai].label.c_str(),
                          ev.gpuMs, sp, ev.topKRecall, ev.critRecall, ev.allRecall, ev.invalid);
            exp1Csv << crow;
            totMs[ai] += ev.gpuMs; totTopK[ai] += ev.topKRecall; totCrit[ai] += ev.critRecall;
            totAll[ai] += ev.allRecall; totInv[ai] += ev.invalid;
        }
        emit("");
    }

    emit("### Summary Across 4 Dynamic 3D Particle Scenarios (`K = 8`)");
    emit("| Method | Sum GPU ms | Speedup vs Grid | Avg Top-8 Recall | Avg Crit (`<0.5r`) | Avg All-Pairs | Total Invalid |");
    emit("|---|---:|---:|---:|---:|---:|---:|");
    double sumGrid = totMs[0];
    for (size_t ai = 0; ai < algos.size(); ++ai) {
        char row[256];
        std::snprintf(row, sizeof(row), "| %s | **%.3f ms** | %.2fx | %.2f%% | %.2f%% | %.2f%% | %d |",
                      algos[ai].label.c_str(), totMs[ai], sumGrid / std::max(1e-6, totMs[ai]),
                      totTopK[ai] / scenarios.size(), totCrit[ai] / scenarios.size(), totAll[ai] / scenarios.size(), totInv[ai]);
        emit(row);
    }
    emit("");

    // Experiment 2: Density x K Saturation Sweep
    emit("## 2. 3D Local Packing Density × $K$ Saturation Sweep (`32,768` particles)\n");
    emit("Fixed-$K$ STNC (`octant s=4`) vs. Exact Grid-Hash as mean active degree $\\bar{d}(r)$ crosses $K$:\n");
    emit("| Target $\\bar{d}(r)$ | Actual $\\bar{d}(r)$ | $K$ | Grid-Hash ms | STNC (`s=4`) ms | Speedup | Top-$K$ Recall | Crit (`<0.5r`) | All-Pairs (Exact $K$-cap) | All-Pairs (STNC) | Invalid |");
    emit("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    const float densities[] = {2.0f, 4.0f, 8.0f, 12.0f, 20.0f, 32.0f};
    for (float targetD : densities) {
        ParticleScenario sc = makeDensityBox(32768, targetD);
        runDensityForK<4>(sc, targetD, rounds, md, exp2Csv);
        runDensityForK<8>(sc, targetD, rounds, md, exp2Csv);
        runDensityForK<16>(sc, targetD, rounds, md, exp2Csv);
        runDensityForK<32>(sc, targetD, rounds, md, exp2Csv);
    }

    if (!outDir.empty()) {
        std::ofstream(outDir + "/tables.md") << md.str();
        std::ofstream(outDir + "/scenarios.csv") << exp1Csv.str();
        std::ofstream(outDir + "/saturation.csv") << exp2Csv.str();
    }
    return 0;
}
