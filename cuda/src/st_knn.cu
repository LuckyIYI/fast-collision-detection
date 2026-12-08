#include "fcd_internal.cuh"

namespace fcd {

__device__ __forceinline__ uint32_t hashCell3(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    const uint32_t h = (static_cast<uint32_t>(cx) * 73856093u)
                     + (static_cast<uint32_t>(cy) * 19349663u)
                     + (static_cast<uint32_t>(cz) * 83492791u);
    return h & mask;
}

__device__ __forceinline__ float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    const float3 ab = f3_sub(b, a);
    const float3 ac = f3_sub(c, a);
    const float3 ap = f3_sub(p, a);
    const float d1 = f3_dot(ab, ap), d2 = f3_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return f3_dot(ap, ap);

    const float3 bp = f3_sub(p, b);
    const float d3 = f3_dot(ab, bp), d4 = f3_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return f3_dot(bp, bp);

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float3 diff = f3_fma(ab, -(d1 / (d1 - d3)), ap);
        return f3_dot(diff, diff);
    }

    const float3 cp = f3_sub(p, c);
    const float d5 = f3_dot(ab, cp), d6 = f3_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return f3_dot(cp, cp);

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float3 diff = f3_fma(ac, -(d2 / (d2 - d6)), ap);
        return f3_dot(diff, diff);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const float3 diff = f3_fma(f3_sub(c, b), -w, bp);
        return f3_dot(diff, diff);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    const float3 diff = f3_fma(ac, -w, f3_fma(ab, -v, ap));
    return f3_dot(diff, diff);
}

__device__ __forceinline__ float closestEdgeEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA,
    float3 p2, float3 d2, float e, float invE
) {
    const float3 r = f3_sub(p1, p2);
    const float f = f3_dot(d2, r);
    const float c = f3_dot(d1, r);
    const float b = f3_dot(d1, d2);
    const float3 n = f3_cross(d1, d2);
    const float denom = f3_dot(n, n);
    float s = (denom > 1.0e-12f * a * e)
            ? clamp01(f3_dot(f3_cross(d2, r), n) / denom)
            : 0.0f;
    float t = fmaf(b, s, f) * invE;
    if (t <= 0.0f) {
        t = 0.0f;
        s = clamp01(-c * invA);
    } else if (t >= 1.0f) {
        t = 1.0f;
        s = clamp01((b - c) * invA);
    }
    const float3 diff = f3_sub(f3_fma(d1, s, p1), f3_fma(d2, t, p2));
    return f3_dot(diff, diff);
}

// The trailing count word is a GPU-only decision shared by the hash and both queries.
__device__ __forceinline__ bool useFaceHash(const StCudaParams& u, const uint32_t* counts) {
    return u.doHash == 1u || (u.doHash == HASH_IF_MOVED && counts[u.hashBuckets] != 0u);
}

__global__ void st_check_motion_kernel(
    StCudaParams u, const float* __restrict__ pos,
    float4* __restrict__ reference, uint32_t* __restrict__ counts
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    bool moved = false;
    if (v < u.vertexCount) {
        const float3 current = readV3(pos, v);
        if (u.doHash == 1u) {
            reference[v] = make_float4(current.x, current.y, current.z, 0.0f);
        } else {
            const float4 prev = reference[v];
            const float3 delta = f3_sub(current, make_float3(prev.x, prev.y, prev.z));
            const float limit = 0.5f * u.queryRadius;
            moved = f3_dot(delta, delta) >= limit * limit;
        }
    }
    if (__any_sync(0xffffffffu, moved) && (threadIdx.x & 31u) == 0u)
        atomicExch(counts + u.hashBuckets, 1u);
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts ----------
__global__ void st_clear_hash_kernel(
    StCudaParams u,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ pairCounts
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid == 0u) {
        if (u.doHash == HASH_IF_MOVED) faceHashCount[u.hashBuckets] = 0u;
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }
    if (u.doHash == 0u) return;
    const uint32_t idx = gid * 4u;
    if (idx + 3u < u.hashBuckets) {
        reinterpret_cast<uint4*>(faceHashCount)[gid] = make_uint4(0u, 0u, 0u, 0u);
    } else {
        for (uint32_t k = 0u; k < 4u; ++k) {
            if (idx + k < u.hashBuckets) {
                faceHashCount[idx + k] = 0u;
            }
        }
    }
}

// ---------- Kernel 2: Lossy Rotating Direct-Slot Face Sampler ----------
__global__ void st_insert_hash_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ faceHashSlots
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= u.faceCount || !useFaceHash(u, faceHashCount)) return;

    uint32_t f = gid + ((u.detectCount * 4099u) % u.faceCount);
    if (f >= u.faceCount) f -= u.faceCount;
    const uint32_t fo = f * 3u;
    const float3 a = readV3(pos, __ldg(faces + fo));
    const float3 b = readV3(pos, __ldg(faces + fo + 1u));
    const float3 c = readV3(pos, __ldg(faces + fo + 2u));
    const float inv3 = 1.0f / 3.0f;
    const float cx = (a.x + b.x + c.x) * inv3;
    const float cy = (a.y + b.y + c.y) * inv3;
    const float cz = (a.z + b.z + c.z) * inv3;
    const int32_t ix = static_cast<int32_t>(floorf(cx * u.invHashCell));
    const int32_t iy = static_cast<int32_t>(floorf(cy * u.invHashCell));
    const int32_t iz = static_cast<int32_t>(floorf(cz * u.invHashCell));
    const uint32_t h = hashCell3(ix, iy, iz, u.hashMask);
    const uint32_t slot = atomicAdd(faceHashCount + h, 1u);
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * 8u + slot] = f;
    }
}

// ---------- Top-4 Register Cache Helpers ----------
__device__ __forceinline__ void tryInsertTopK(
    uint32_t candId, float d2,
    uint32_t* bestId, float* bestD2,
    uint32_t& worstIdx, float& worstD2
) {
    if (d2 >= worstD2) return;
    bestId[worstIdx] = candId;
    bestD2[worstIdx] = d2;
    uint32_t wIdx = 0u;
    float wVal = bestD2[0];
    #pragma unroll
    for (uint32_t k = 1u; k < CAND_K; ++k) {
        if (bestD2[k] > wVal) {
            wVal = bestD2[k];
            wIdx = k;
        }
    }
    worstIdx = wIdx;
    worstD2 = wVal;
}

__device__ __forceinline__ bool alreadyInTopK(uint32_t candId, const uint32_t* bestId) {
    return (bestId[0] == candId) || (bestId[1] == candId)
        || (bestId[2] == candId) || (bestId[3] == candId);
}

__device__ __forceinline__ bool isInRing6(uint32_t x, const uint32_t* ring6) {
    return (x == ring6[0]) || (x == ring6[1]) || (x == ring6[2])
        || (x == ring6[3]) || (x == ring6[4]) || (x == ring6[5]);
}

__device__ __forceinline__ void evalFaceCand(
    uint32_t v, float3 p, const uint32_t* ring6, uint32_t f,
    const float* __restrict__ pos, const uint32_t* __restrict__ faces,
    uint32_t* bestId, float* bestD2, uint32_t& worstIdx, float& worstD2
) {
    if (f == INVALID_ID || alreadyInTopK(f, bestId)) return;
    const uint32_t fo = f * 3u;
    const uint32_t la = __ldg(faces + fo);
    const uint32_t lb = __ldg(faces + fo + 1u);
    const uint32_t lc = __ldg(faces + fo + 2u);
    if (v == la || v == lb || v == lc) return;
    const bool isLocal = isInRing6(la, ring6) || isInRing6(lb, ring6) || isInRing6(lc, ring6);
    const float3 a = readV3(pos, la);
    const float3 b = readV3(pos, lb);
    const float3 c = readV3(pos, lc);
    const float3 triLo = f3_min(a, f3_min(b, c));
    const float3 triHi = f3_max(a, f3_max(b, c));
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(p, triHi), f3_sub(triLo, p)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= worstD2) return;
    if (isLocal && gap2 > LOCAL_CREASE_R2) return;
    const float d2 = triangleDistSq(a, b, c, p);
    if (isLocal && d2 > LOCAL_CREASE_R2) return;
    if (d2 < worstD2) {
        tryInsertTopK(f, d2, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Lossy Rotating Sampler VT Propagation ----------
__global__ void st_prop_vt_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    const uint32_t* __restrict__ vertGraph8,
    const uint32_t* __restrict__ faceAdj4,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ vtCandIn,
    uint32_t* __restrict__ vtCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t emitF[CAND_K];
    uint32_t emitCnt = 0u;

    if (v < u.vertexCount) {
        const uint4 own = reinterpret_cast<const uint4*>(vtCandIn)[v];
        const uint4* vg4 = reinterpret_cast<const uint4*>(vertGraph8);
        const uint4 g0 = __ldg(vg4 + v * 2u);
        const uint4 g1 = __ldg(vg4 + v * 2u + 1u);
        const uint32_t ring6[6] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y };
        uint32_t nbr0[6];
        bool hasSeed = (own.x != INVALID_ID);
        #pragma unroll
        for (uint32_t k = 0u; k < 6u; ++k) {
            const uint32_t nv = ring6[k];
            const uint32_t c0 = (nv != INVALID_ID) ? __ldg(vtCandIn + nv * CAND_STRIDE) : INVALID_ID;
            nbr0[k] = c0;
            if (c0 != INVALID_ID) hasSeed = true;
        }
        const bool doHash = useFaceHash(u, faceHashCount);
        if (!doHash && !hasSeed) {
            reinterpret_cast<uint4*>(vtCandOut)[v] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        } else {
            const float3 p = readV3(pos, v);
            const float trackR2 = u.queryRadius * u.queryRadius;

            uint32_t bestId[CAND_K];
            float bestD2[CAND_K];
            #pragma unroll
            for (uint32_t k = 0u; k < CAND_K; ++k) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
            }
            uint32_t worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalFaceCand(v, p, ring6, own.x, pos, faces, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, p, ring6, own.y, pos, faces, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, p, ring6, own.z, pos, faces, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, p, ring6, own.w, pos, faces, bestId, bestD2, worstIdx, worstD2);

            // 2) Graph-JFA: pull top-2 temporal candidates from 1-ring vertex neighbors
            #pragma unroll
            for (uint32_t k = 0u; k < 6u; ++k) {
                if (nbr0[k] != INVALID_ID) {
                    evalFaceCand(v, p, ring6, nbr0[k], pos, faces, bestId, bestD2, worstIdx, worstD2);
                    evalFaceCand(v, p, ring6, __ldg(vtCandIn + ring6[k] * CAND_STRIDE + 1u), pos, faces, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 3) Lossy 8-slot rotating unrolled 2x2x2 spatial sampler
            if (doHash) {
                const int32_t c0x = static_cast<int32_t>(floorf(p.x * u.invHashCell - 0.5f));
                const int32_t c0y = static_cast<int32_t>(floorf(p.y * u.invHashCell - 0.5f));
                const int32_t c0z = static_cast<int32_t>(floorf(p.z * u.invHashCell - 0.5f));
                #pragma unroll
                for (int32_t dz = 0; dz <= 1; ++dz) {
                    #pragma unroll
                    for (int32_t dy = 0; dy <= 1; ++dy) {
                        #pragma unroll
                        for (int32_t dx = 0; dx <= 1; ++dx) {
                            const uint32_t h = hashCell3(c0x + dx, c0y + dy, c0z + dz, u.hashMask);
                            uint32_t cnt = __ldg(faceHashCount + h);
                            if (cnt == 0u) continue;
                            cnt = cnt < HASH_SLOTS_VT ? cnt : HASH_SLOTS_VT;
                            const uint32_t hBase = h * 8u;
                            for (uint32_t s = 0u; s < cnt; ++s) {
                                evalFaceCand(v, p, ring6, __ldg(faceHashSlots + hBase + s), pos, faces, bestId, bestD2, worstIdx, worstD2);
                            }
                        }
                    }
                }
            }

            // 4) Post-JFA 1-ring face expansion around closest face
            uint32_t min0 = 0u;
            #pragma unroll
            for (uint32_t k = 1u; k < CAND_K; ++k) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            const uint32_t bestF0 = bestId[min0];
            if (bestF0 != INVALID_ID) {
                const uint32_t aBase = bestF0 * 4u;
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
                    evalFaceCand(v, p, ring6, __ldg(faceAdj4 + aBase + k), pos, faces, bestId, bestD2, worstIdx, worstD2);
                }
                #pragma unroll
                for (uint32_t k = 0u; k < CAND_K; ++k) {
                    if (bestD2[k] < bestD2[min0]) min0 = k;
                }
            }
            if (min0 != 0u) {
                const uint32_t tid = bestId[0]; const float td = bestD2[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0];
                bestId[min0] = tid; bestD2[min0] = td;
            }
            uint32_t min1 = 1u;
            #pragma unroll
            for (uint32_t k = 2u; k < CAND_K; ++k) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                const uint32_t tid = bestId[1]; const float td = bestD2[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1];
                bestId[min1] = tid; bestD2[min1] = td;
            }

            reinterpret_cast<uint4*>(vtCandOut)[v] = make_uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            #pragma unroll
            for (uint32_t k = 0u; k < CAND_K; ++k) {
                const uint32_t fid = bestId[k];
                if (fid != INVALID_ID) {
                    emitF[emitCnt++] = fid;
                }
            }
        }
    }

    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 0, dst);
    const uint32_t maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
    for (uint32_t k = 0u; k < maxW; ++k) {
        vtPairV[dst + k] = v;
        vtPairF[dst + k] = emitF[k];
    }
}

__device__ __forceinline__ void evalEdgeCand(
    uint32_t e, uint32_t u0, uint32_t u1,
    float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    const uint32_t* adjU0, const uint32_t* adjU1, uint32_t oe,
    const float* __restrict__ pos, const uint32_t* __restrict__ edges,
    uint32_t* bestId, float* bestD2, uint32_t& worstIdx, float& worstD2
) {
    if (oe == INVALID_ID || oe <= e || alreadyInTopK(oe, bestId)) return;
    const uint32_t eo = oe * 2u;
    const uint32_t v0 = __ldg(edges + eo);
    const uint32_t v1 = __ldg(edges + eo + 1u);
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
    const float3 q0 = readV3(pos, v0);
    const float3 q1 = readV3(pos, v1);
    const float3 d2 = f3_sub(q1, q0);
    const float3 loQ = f3_min(q0, q1);
    const float3 hiQ = f3_max(q0, q1);
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(loP, hiQ), f3_sub(loQ, hiP)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= worstD2) return;
    const bool isLocal = isInRing6(v0, adjU0) || isInRing6(v1, adjU0)
                      || isInRing6(v0, adjU1) || isInRing6(v1, adjU1);
    if (isLocal && gap2 > LOCAL_CREASE_R2) return;
    const float eLenSq = f3_dot(d2, d2);
    const float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    const float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (isLocal && dist2 > LOCAL_CREASE_R2) return;
    if (dist2 < worstD2) {
        tryInsertTopK(oe, dist2, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 4: VT-Face-Derived + Spatio-Temporal Graph-JFA EE Propagation (Zero Edge Hash!) ----------
__global__ void st_prop_ee_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ edges,
    const uint32_t* __restrict__ edgeAdj8,
    const uint32_t* __restrict__ vtCandOut,
    const uint32_t* __restrict__ faceEdges,
    const uint32_t* __restrict__ eeCandIn,
    uint32_t* __restrict__ eeCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const uint32_t* __restrict__ vertGraph8,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots
) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t emitE[CAND_K];
    uint32_t emitCnt = 0u;

    if (e < u.edgeCount) {
        const uint32_t eo = e * 2u;
        const uint32_t u0 = __ldg(edges + eo);
        const uint32_t u1 = __ldg(edges + eo + 1u);
        const uint4 vt0 = reinterpret_cast<const uint4*>(vtCandOut)[u0];
        const uint4 vt1 = reinterpret_cast<const uint4*>(vtCandOut)[u1];
        const uint4 own = reinterpret_cast<const uint4*>(eeCandIn)[e];
        const uint32_t gBase = e * 8u;
        uint32_t nbrE[6] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
        uint32_t nbrC[6] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
        bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID);
        #pragma unroll
        for (uint32_t k = 0u; k < 6u; ++k) {
            const uint32_t ne = __ldg(edgeAdj8 + gBase + k);
            if (ne == INVALID_ID) break;
            nbrE[k] = ne;
            const uint32_t c0 = __ldg(eeCandIn + ne * CAND_STRIDE);
            nbrC[k] = c0;
            if (c0 != INVALID_ID) hasSeed = true;
        }

        // On hash steps an edge with no seeds still runs: step 3b below can find it a first candidate.
        const bool doHash = useFaceHash(u, faceHashCount);
        if (!hasSeed && !doHash) {
            reinterpret_cast<uint4*>(eeCandOut)[e] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        } else {
            const float3 p0 = readV3(pos, u0);
            const float3 p1 = readV3(pos, u1);
            const float3 d1 = f3_sub(p1, p0);
            const float aLenSq = f3_dot(d1, d1);
            const float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
            const float3 loP = f3_min(p0, p1);
            const float3 hiP = f3_max(p0, p1);
            const float trackR2 = u.queryRadius * u.queryRadius;

            const uint4* vg4 = reinterpret_cast<const uint4*>(vertGraph8);
            const uint4 a0 = __ldg(vg4 + u0 * 2u), a1 = __ldg(vg4 + u0 * 2u + 1u);
            const uint4 b0 = __ldg(vg4 + u1 * 2u), b1 = __ldg(vg4 + u1 * 2u + 1u);
            const uint32_t adjU0[6] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y };
            const uint32_t adjU1[6] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y };

            uint32_t bestId[CAND_K];
            float bestD2[CAND_K];
            #pragma unroll
            for (uint32_t k = 0u; k < CAND_K; ++k) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
            }
            uint32_t worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.x, pos, edges, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.y, pos, edges, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.z, pos, edges, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.w, pos, edges, bestId, bestD2, worstIdx, worstD2);

            // 2) Graph-JFA: pull top-2 temporal candidates from 6 adjacent edges
            #pragma unroll
            for (uint32_t k = 0u; k < 6u; ++k) {
                if (nbrC[k] != INVALID_ID) {
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, nbrC[k], pos, edges, bestId, bestD2, worstIdx, worstD2);
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, __ldg(eeCandIn + nbrE[k] * CAND_STRIDE + 1u), pos, edges, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 3) VT-Face-Derived EE: test the 3 edges of each unique face in vtCandOut[u0] U vtCandOut[u1]
            const uint32_t candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t f = candFaces[i];
                if (f == INVALID_ID) continue;
                bool dup = false;
                #pragma unroll
                for (uint32_t j = 0u; j < i; ++j) {
                    if (candFaces[j] == f) { dup = true; break; }
                }
                if (dup) continue;
                const uint32_t feBase = f * 3u;
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, __ldg(faceEdges + feBase + 0u), pos, edges, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, __ldg(faceEdges + feBase + 1u), pos, edges, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, __ldg(faceEdges + feBase + 2u), pos, edges, bestId, bestD2, worstIdx, worstD2);
            }

            // 3b) The endpoints' VT lists can miss faces near the middle of a long edge. While the face
            //     hash is fresh and the list still has an open slot, try the edges of the faces in the
            //     midpoint's bucket (the bucket st_insert_hash files face centroids under).
            if (doHash && worstD2 == trackR2) {
                const float halfInvC = 0.5f * u.invHashCell;
                const int32_t mx = static_cast<int32_t>(floorf((p0.x + p1.x) * halfInvC));
                const int32_t my = static_cast<int32_t>(floorf((p0.y + p1.y) * halfInvC));
                const int32_t mz = static_cast<int32_t>(floorf((p0.z + p1.z) * halfInvC));
                const uint32_t h = hashCell3(mx, my, mz, u.hashMask);
                uint32_t cnt = __ldg(faceHashCount + h);
                if (cnt > HASH_SLOTS_VT) cnt = HASH_SLOTS_VT;
                const uint32_t hBase = h * 8u;
                for (uint32_t s = 0u; s < cnt; ++s) {
                    const uint32_t feBase = __ldg(faceHashSlots + hBase + s) * 3u;
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, __ldg(faceEdges + feBase + 0u), pos, edges, bestId, bestD2, worstIdx, worstD2);
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, __ldg(faceEdges + feBase + 1u), pos, edges, bestId, bestD2, worstIdx, worstD2);
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, __ldg(faceEdges + feBase + 2u), pos, edges, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 4) Post-JFA 1-ring edge expansion around closest edge
            uint32_t min0 = 0u;
            #pragma unroll
            for (uint32_t k = 1u; k < CAND_K; ++k) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            const uint32_t bestE0 = bestId[min0];
            if (bestE0 != INVALID_ID) {
                const uint32_t sBase = bestE0 * 8u;
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t ne = __ldg(edgeAdj8 + sBase + k);
                    if (ne == INVALID_ID) break;
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, pos, edges, bestId, bestD2, worstIdx, worstD2);
                }
                #pragma unroll
                for (uint32_t k = 0u; k < CAND_K; ++k) {
                    if (bestD2[k] < bestD2[min0]) min0 = k;
                }
            }
            if (min0 != 0u) {
                const uint32_t tid = bestId[0]; const float td = bestD2[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0];
                bestId[min0] = tid; bestD2[min0] = td;
            }
            uint32_t min1 = 1u;
            #pragma unroll
            for (uint32_t k = 2u; k < CAND_K; ++k) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                const uint32_t tid = bestId[1]; const float td = bestD2[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1];
                bestId[min1] = tid; bestD2[min1] = td;
            }

            reinterpret_cast<uint4*>(eeCandOut)[e] = make_uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            #pragma unroll
            for (uint32_t k = 0u; k < CAND_K; ++k) {
                const uint32_t oid = bestId[k];
                if (oid != INVALID_ID && oid > e) {
                    emitE[emitCnt++] = oid;
                }
            }
        }
    }

    uint32_t dst = 0u;
    warpReserveSlots(emitCnt, pairCounts + 1, dst);
    const uint32_t maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
    for (uint32_t k = 0u; k < maxW; ++k) {
        eePair0[dst + k] = e;
        eePair1[dst + k] = emitE[k];
    }
}

cudaError_t launchStKnn(
    const StCudaParams& params,
    const float* d_pos,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint32_t* d_vertGraph8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    uint32_t* d_faceHashCount,
    uint32_t* d_faceHashSlots,
    float4* d_motionReference,
    const uint32_t* d_vtCandIn,
    uint32_t* d_vtCandOut,
    const uint32_t* d_eeCandIn,
    uint32_t* d_eeCandOut,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    cudaStream_t stream
) {
    if (params.doHash != 0u) {
        const uint32_t clearThreads = (params.hashBuckets + 3u) / 4u;
        const uint32_t clearBlocks = (clearThreads + 255u) / 256u;
        st_clear_hash_kernel<<<clearBlocks, 256, 0, stream>>>(params, d_faceHashCount, d_pairCounts);

        const uint32_t insertBlocks = (params.faceCount + 255u) / 256u;
        if (d_motionReference && params.vertexCount > 0u) {
            const uint32_t blocks = (params.vertexCount + 127u) / 128u;
            st_check_motion_kernel<<<blocks, 128, 0, stream>>>(params, d_pos, d_motionReference, d_faceHashCount);
        }
        if (insertBlocks > 0u) {
            st_insert_hash_kernel<<<insertBlocks, 256, 0, stream>>>(params, d_pos, d_faces, d_faceHashCount, d_faceHashSlots);
        }
    } else {
        st_clear_hash_kernel<<<1, 32, 0, stream>>>(params, d_faceHashCount, d_pairCounts);
    }

    const uint32_t vtBlocks = (params.vertexCount + 127u) / 128u;
    if (vtBlocks > 0u) {
        st_prop_vt_kernel<<<vtBlocks, 128, 0, stream>>>(
            params, d_pos, d_faces, d_vertGraph8, d_faceAdj4,
            d_faceHashCount, d_faceHashSlots,
            d_vtCandIn, d_vtCandOut,
            d_pairCounts, d_vtPairV, d_vtPairF
        );
    }

    const uint32_t eeBlocks = (params.edgeCount + 127u) / 128u;
    if (eeBlocks > 0u) {
        st_prop_ee_kernel<<<eeBlocks, 128, 0, stream>>>(
            params, d_pos, d_edges, d_edgeAdj8,
            d_vtCandOut, d_faceEdges,
            d_eeCandIn, d_eeCandOut,
            d_pairCounts, d_eePair0, d_eePair1,
            d_vertGraph8, d_faceHashCount, d_faceHashSlots
        );
    }
    return cudaGetLastError();
}

} // namespace fcd
