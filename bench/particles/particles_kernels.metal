#include <metal_stdlib>
using namespace metal;

#ifndef P_K
#define P_K 8
#endif

constant uint P_INVALID = 0xFFFFFFFFu;
#if P_K > 16
constant uint P_HASH_SLOTS = 32u;       // scale bucket width with K=32 to avoid reservoir starvation
#else
constant uint P_HASH_SLOTS = 16u;       // lossy 1-cell rotating 2r hash bucket width (matching st-knn)
#endif
constant float P_CFL_SCALE_SQ = 0.45f * 0.45f;

struct ParticleParams {
    uint count;
    uint hashBuckets;
    uint hashMask;
    uint numBlocks;
    float invCell;        // 1 / r (exact grid-hash)
    float invHashCell;    // 0.5 / r (2r rotating STNC hash)
    float radiusSq;
    uint stepIdx;
    uint stride;          // 0 = init-only (hash at step 0, pure graph thereafter), 1/2/4 = rebuild every N steps
    uint useReverse;      // 1 = enable reverse-hint scatter, 0 = ablation without reverse hints
    uint hashMode;        // 0 = 1-cell rotating 2r probe, 1 = 2x2x2 octant 2r probe (covers full r-ball)
    uint maxPairs;
};

struct ParticleTopK {
    uint id[P_K];
    float d2[P_K];
    float worst;
};

inline uint pHashCell(int3 c) {
    return (uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u);
}

inline uint pMix32(uint x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

inline ParticleTopK pInitTopK(float r2) {
    ParticleTopK t;
    #pragma unroll
    for (uint k = 0u; k < P_K; k++) {
        t.id[k] = P_INVALID;
        t.d2[k] = r2;
    }
    t.worst = r2;
    return t;
}

inline void pInsertTopK(thread ParticleTopK& t, uint candId, float d2) {
    if (d2 >= t.worst) return;
    #pragma unroll
    for (uint k = 0u; k < P_K; k++) {
        if (t.id[k] == candId) return;
    }
    // Find current max slot (or insert into first empty slot)
    uint maxIdx = 0u;
    float maxVal = t.d2[0];
    #pragma unroll
    for (uint k = 1u; k < P_K; k++) {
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
        for (uint k = 1u; k < P_K; k++) {
            w = max(w, t.d2[k]);
        }
        t.worst = w;
    }
}

inline void pPromoteTopM(thread ParticleTopK& t, uint mCount) {
    // O(mCount * K) partial selection: puts the closest mCount entries in slots [0..mCount)
    uint lim = min(mCount, uint(P_K));
    for (uint i = 0u; i < lim; i++) {
        uint best = i;
        float bestD = t.d2[i];
        for (uint j = i + 1u; j < P_K; j++) {
            if (t.d2[j] < bestD) {
                bestD = t.d2[j];
                best = j;
            }
        }
        if (best != i) {
            uint ti = t.id[i]; t.id[i] = t.id[best]; t.id[best] = ti;
            float td = t.d2[i]; t.d2[i] = t.d2[best]; t.d2[best] = td;
        }
    }
}

// ============================================================================
// Exact Baseline: 2-Pass Counting-Sort Uniform-Grid Spatial Hash
// ============================================================================
kernel void p_grid_clear(
    constant ParticleParams& u [[buffer(0)]],
    device uint* counts [[buffer(1)]],
    device atomic_uint* pairCount [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid == 0u) atomic_store_explicit(pairCount, 0u, memory_order_relaxed);
    if (tid < u.hashBuckets) counts[tid] = 0u;
}

kernel void p_grid_count(
    constant ParticleParams& u [[buffer(0)]],
    device const float4* pos [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= u.count) return;
    float3 p = pos[i].xyz;
    int3 c = int3(floor(p * u.invCell));
    uint b = pHashCell(c) & u.hashMask;
    atomic_fetch_add_explicit(&counts[b], 1u, memory_order_relaxed);
}

kernel void p_grid_scan_blocks(
    constant ParticleParams& u [[buffer(0)]],
    device const uint* counts [[buffer(1)]],
    device uint* offsets [[buffer(2)]],
    device uint* blockSums [[buffer(3)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s[256];
    uint idx = tgId * 256u + lid;
    uint val = (idx < u.hashBuckets) ? counts[idx] : 0u;
    s[lid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 1u; off < 256u; off <<= 1u) {
        uint add = (lid >= off) ? s[lid - off] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s[lid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (idx < u.hashBuckets) offsets[idx] = s[lid] - val;
    if (lid == 255u && tgId < u.numBlocks) blockSums[tgId] = s[255];
}

kernel void p_grid_scan_top(
    constant ParticleParams& u [[buffer(0)]],
    device uint* blockSums [[buffer(1)]],
    uint lid [[thread_index_in_threadgroup]]
) {
    if (lid != 0u) return;
    uint acc = 0u;
    for (uint b = 0u; b < u.numBlocks; b++) {
        uint v = blockSums[b];
        blockSums[b] = acc;
        acc += v;
    }
}

kernel void p_grid_add_blocks(
    constant ParticleParams& u [[buffer(0)]],
    device uint* offsets [[buffer(1)]],
    device const uint* blockSums [[buffer(2)]],
    device uint* cursors [[buffer(3)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    uint idx = tgId * 256u + lid;
    if (idx < u.hashBuckets) {
        uint v = offsets[idx] + blockSums[tgId];
        offsets[idx] = v;
        cursors[idx] = v;
    }
}

kernel void p_grid_scatter(
    constant ParticleParams& u [[buffer(0)]],
    device const float4* pos [[buffer(1)]],
    device atomic_uint* cursors [[buffer(2)]],
    device uint* sortedIds [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= u.count) return;
    float3 p = pos[i].xyz;
    int3 c = int3(floor(p * u.invCell));
    uint b = pHashCell(c) & u.hashMask;
    uint dst = atomic_fetch_add_explicit(&cursors[b], 1u, memory_order_relaxed);
    sortedIds[dst] = i;
}

kernel void p_grid_query_topk(
    constant ParticleParams& u [[buffer(0)]],
    device const float4* pos [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* sortedIds [[buffer(4)]],
    device uint* topKOut [[buffer(5)]],
    device atomic_uint* pairCount [[buffer(6)]],
    device uint* outA [[buffer(7)]],
    device uint* outB [[buffer(8)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    ParticleTopK top = pInitTopK(u.radiusSq);
    if (i < u.count) {
        float3 pi = pos[i].xyz;
        int3 cell = int3(floor(pi * u.invCell));
        for (int dz = -1; dz <= 1; dz++) {
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    uint b = pHashCell(cell + int3(dx, dy, dz)) & u.hashMask;
                    uint start = offsets[b];
                    uint cnt = counts[b];
                    for (uint s = 0u; s < cnt; s++) {
                        uint j = sortedIds[start + s];
                        if (j == i) continue;
                        float3 d = pos[j].xyz - pi;
                        float d2 = dot(d, d);
                        if (d2 < top.worst) pInsertTopK(top, j, d2);
                    }
                }
            }
        }
        uint base = i * P_K;
        for (uint k = 0u; k < P_K; k++) topKOut[base + k] = top.id[k];
    }

    // Emit canonical pairs (i < j) from Top-K
    uint emitCnt = 0u;
    if (i < u.count) {
        for (uint k = 0u; k < P_K; k++) {
            uint j = top.id[k];
            if (j != P_INVALID && j > i) emitCnt++;
        }
    }
    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal == 0u) return;
    uint sgBase = 0u;
    if (lane == 0u) sgBase = atomic_fetch_add_explicit(pairCount, sgTotal, memory_order_relaxed);
    sgBase = simd_broadcast_first(sgBase);
    uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
    if (i < u.count && emitCnt > 0u) {
        for (uint k = 0u; k < P_K; k++) {
            uint j = top.id[k];
            if (j != P_INVALID && j > i) {
                if (dst < u.maxPairs) { outA[dst] = i; outB[dst] = j; }
                dst++;
            }
        }
    }
}

// ============================================================================
// Topology-Free STNC for 3D Particles / Point Clouds
// ============================================================================
// Persistent fixed-K cache C_{t-1}(i) + 2-hop dynamic cache-graph propagation
// C_{t-1}(C_{t-1}(i)) + continuous reverse-hint scatter R_{t-1}(i) +
// CFL-gated / periodic lossy rotating spatial hash reseeding (Algorithm R).

kernel void p_stnc_cfl_clear(
    constant ParticleParams& u [[buffer(0)]],
    device const float4* pos [[buffer(1)]],
    device float4* lastHashPos [[buffer(2)]],
    device atomic_uint* cflFlag [[buffer(3)]],
    device atomic_uint* pairCount [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tid == 0u) {
        atomic_store_explicit(pairCount, 0u, memory_order_relaxed);
        if (u.stepIdx == 0u) atomic_store_explicit(&cflFlag[1], 0u, memory_order_relaxed);
        // stride == 0: hash only at step 0 (init-only graph propagation ablation)
        uint periodic = (u.stepIdx == 0u || (u.stride > 0u && (u.stepIdx % u.stride) == 0u)) ? 1u : 0u;
        atomic_store_explicit(&cflFlag[0], periodic, memory_order_relaxed);
    }

    // Check per-particle displacement since last hash build (CFL trigger when stride > 1)
    bool fast = false;
    if (tid < u.count && u.stride > 1u && u.stepIdx > 0u) {
        float3 dp = pos[tid].xyz - lastHashPos[tid].xyz;
        fast = (dot(dp, dp) > u.radiusSq * P_CFL_SCALE_SQ);
    }
    if (simd_any(fast) && lane == 0u) {
        atomic_store_explicit(&cflFlag[0], 1u, memory_order_relaxed);
    }
}

kernel void p_stnc_hash_clear(
    constant ParticleParams& u [[buffer(0)]],
    device atomic_uint* cflFlag [[buffer(1)]],
    device uint* hashCounts [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (atomic_load_explicit(&cflFlag[0], memory_order_relaxed) == 0u) return;
    if (tid == 0u) atomic_fetch_add_explicit(&cflFlag[1], 1u, memory_order_relaxed);
    if (tid < u.hashBuckets) hashCounts[tid] = 0u;
}

inline float3 pRotatingShift(uint phase) {
    // Halton/quasi-random 3D shift over hash-build counter (independent of stride parity)
    return float3(
        ((phase & 1u) != 0u) ? 0.5f : 0.0f,
        ((phase & 2u) != 0u) ? 0.5f : 0.0f,
        ((phase & 4u) != 0u) ? 0.5f : 0.0f
    );
}

kernel void p_stnc_hash_insert(
    constant ParticleParams& u [[buffer(0)]],
    device const float4* pos [[buffer(1)]],
    device float4* lastHashPos [[buffer(2)]],
    device const uint* cflFlag [[buffer(3)]],
    device atomic_uint* hashCounts [[buffer(4)]],
    device uint* hashTable [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (cflFlag[0] == 0u || i >= u.count) return;
    float4 p4 = pos[i];
    lastHashPos[i] = p4;
    uint phase = cflFlag[1] - 1u;
    float3 shift = pRotatingShift(phase);
    int3 c = int3(floor(p4.xyz * u.invHashCell + shift));
    uint b = pHashCell(c) & u.hashMask;
    uint slot = atomic_fetch_add_explicit(&hashCounts[b], 1u, memory_order_relaxed);
    if (slot < P_HASH_SLOTS) {
        hashTable[b * P_HASH_SLOTS + slot] = i;
    } else {
        // Vitter Algorithm R reservoir sampling on bucket overflow
        uint r = pMix32(i ^ (phase * 0x9E3779B9u) ^ b) % (slot + 1u);
        if (r < P_HASH_SLOTS) {
            hashTable[b * P_HASH_SLOTS + r] = i;
        }
    }
}

inline void pTestCand(
    uint i, float3 pi, uint j, uint count, float r2,
    device const float4* pos, thread ParticleTopK& top
) {
    if (j >= count || j == i) return;
    float3 d = pos[j].xyz - pi;
    float d2 = dot(d, d);
    if (d2 < top.worst) pInsertTopK(top, j, d2);
}

kernel void p_stnc_step(
    constant ParticleParams& u [[buffer(0)]],
    device const float4* pos [[buffer(1)]],
    device const uint* cacheIn [[buffer(2)]],
    device uint* cacheOut [[buffer(3)]],
    device uint* revIn [[buffer(4)]],
    device atomic_uint* revOut [[buffer(5)]],
    device const uint* cflFlag [[buffer(6)]],
    device const uint* hashCounts [[buffer(7)]],
    device const uint* hashTable [[buffer(8)]],
    device atomic_uint* pairCount [[buffer(9)]],
    device uint* outA [[buffer(10)]],
    device uint* outB [[buffer(11)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    ParticleTopK top = pInitTopK(u.radiusSq);
    bool doHash = (cflFlag[0] != 0u);

    if (i < u.count) {
        float3 pi = pos[i].xyz;
        uint base = i * P_K;

        // 1) Temporal reuse: re-verify own previous Top-K cache C_{t-1}(i)
        uint ownCache[P_K];
        for (uint k = 0u; k < P_K; k++) {
            uint j = cacheIn[base + k];
            ownCache[k] = j;
            pTestCand(i, pi, j, u.count, u.radiusSq, pos, top);
        }

        // 2) Reverse-neighbor feedback R_{t-1}(i) (4 slots per particle, self-clearing)
        if (u.useReverse != 0u) {
            uint rBase = i * 4u;
            for (uint r = 0u; r < 4u; r++) {
                uint j = revIn[rBase + r];
                if (j != P_INVALID) {
                    revIn[rBase + r] = P_INVALID;
                    pTestCand(i, pi, j, u.count, u.radiusSq, pos, top);
                }
            }
        }

        // 3) Dynamic cache-graph 2-hop propagation C_{t-1}(C_{t-1}(i))
        //    Replaces static mesh-neighbor / Wing Lemma expansion when no surface mesh exists.
        //    Probe up to min(P_K, 8) cached neighbors, pulling their top min(P_K, 4) + rotating slots.
        uint nLim = min(uint(P_K), 8u);
        uint pullLim = min(uint(P_K), 4u);
        uint rotOff = (u.stepIdx * 2u) % uint(P_K);
        for (uint k = 0u; k < nLim; k++) {
            uint nb = ownCache[k];
            if (nb >= u.count) continue;
            uint nbBase = nb * P_K;
            for (uint m = 0u; m < pullLim; m++) {
                uint cand = cacheIn[nbBase + m];
                pTestCand(i, pi, cand, u.count, u.radiusSq, pos, top);
            }
            if (P_K > 4u) {
                uint candR = cacheIn[nbBase + ((rotOff + k) % uint(P_K))];
                pTestCand(i, pi, candR, u.count, u.radiusSq, pos, top);
            }
        }

        // 4) Periodic / CFL-gated spatial-hash reseeding on 2r grid (bridges disjoint clusters across voids)
        if (doHash) {
            uint phase = cflFlag[1] - 1u;
            float3 shift = pRotatingShift(phase);
            float3 gp = pi * u.invHashCell + shift;
            int3 cell = int3(floor(gp));
            if (u.hashMode == 0u && u.stepIdx > 0u) {
                // Ultra-fast 1-cell rotating 2r probe
                uint b = pHashCell(cell) & u.hashMask;
                uint cnt = min(hashCounts[b], P_HASH_SLOTS);
                uint hBase = b * P_HASH_SLOTS;
                for (uint s = 0u; s < cnt; s++) {
                    pTestCand(i, pi, hashTable[hBase + s], u.count, u.radiusSq, pos, top);
                }
            } else {
                // Exact 2x2x2 octant probe on 2r grid (8 cells vs 27 in exact grid-hash; covers full r-ball)
                float3 frac = gp - float3(cell);
                int ox = (frac.x < 0.5f) ? -1 : 1;
                int oy = (frac.y < 0.5f) ? -1 : 1;
                int oz = (frac.z < 0.5f) ? -1 : 1;
                for (int iz = 0; iz <= 1; iz++) {
                    int dz = (iz == 0) ? 0 : oz;
                    for (int iy = 0; iy <= 1; iy++) {
                        int dy = (iy == 0) ? 0 : oy;
                        for (int ix = 0; ix <= 1; ix++) {
                            int dx = (ix == 0) ? 0 : ox;
                            uint b = pHashCell(cell + int3(dx, dy, dz)) & u.hashMask;
                            uint cnt = min(hashCounts[b], P_HASH_SLOTS);
                            uint hBase = b * P_HASH_SLOTS;
                            for (uint s = 0u; s < cnt; s++) {
                                pTestCand(i, pi, hashTable[hBase + s], u.count, u.radiusSq, pos, top);
                            }
                        }
                    }
                }
            }
        }

        // 5) One extra 2-hop refinement pass around newly discovered closest 2 hits (best-first frontier analog)
        pPromoteTopM(top, 2u);
        for (uint k = 0u; k < 2u; k++) {
            uint nb = top.id[k];
            if (nb >= u.count) continue;
            uint nbBase = nb * P_K;
            for (uint m = 0u; m < pullLim; m++) {
                pTestCand(i, pi, cacheIn[nbBase + m], u.count, u.radiusSq, pos, top);
            }
        }

        pPromoteTopM(top, 4u);
        for (uint k = 0u; k < P_K; k++) cacheOut[base + k] = top.id[k];

        // 6) Continuous reverse-hint scatter R_t: notify top-4 cached partners of our presence
        if (u.useReverse != 0u) {
            uint scatLim = min(uint(P_K), 4u);
            uint slotBase = (pMix32(i ^ u.stepIdx)) & 3u;
            for (uint k = 0u; k < scatLim; k++) {
                uint j = top.id[k];
                if (j < u.count) {
                    uint slot = (slotBase + k) & 3u;
                    atomic_store_explicit(&revOut[j * 4u + slot], i, memory_order_relaxed);
                }
            }
        }
    }

    // Emit canonical pairs (i < j) from Top-K
    uint emitCnt = 0u;
    if (i < u.count) {
        for (uint k = 0u; k < P_K; k++) {
            uint j = top.id[k];
            if (j != P_INVALID && j > i) emitCnt++;
        }
    }
    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal == 0u) return;
    uint sgBase = 0u;
    if (lane == 0u) sgBase = atomic_fetch_add_explicit(pairCount, sgTotal, memory_order_relaxed);
    sgBase = simd_broadcast_first(sgBase);
    uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
    if (i < u.count && emitCnt > 0u) {
        for (uint k = 0u; k < P_K; k++) {
            uint j = top.id[k];
            if (j != P_INVALID && j > i) {
                if (dst < u.maxPairs) { outA[dst] = i; outB[dst] = j; }
                dst++;
            }
        }
    }
}
