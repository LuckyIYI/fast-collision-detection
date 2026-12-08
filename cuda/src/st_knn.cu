#include "fcd_internal.cuh"

namespace fcd {

__device__ __forceinline__ uint32_t hashCell3(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    const uint32_t h = (static_cast<uint32_t>(cx) * 73856093u)
                     + (static_cast<uint32_t>(cy) * 19349663u)
                     + (static_cast<uint32_t>(cz) * 83492791u);
    return h & mask;
}

__device__ __forceinline__ float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    float collapsedD2;
    if (collapsedTriDistSq(a, b, c, p, collapsedD2)) return collapsedD2;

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
    const float3 diff = f3_sub(f3_fma(d1, s, r), f3_mul(d2, t));
    return f3_dot(diff, diff);
}

// ---------- Kernel 0a/0b: CFL Motion Check + Hash Trigger (when hashStride > 1 & off-hash) ----------
__global__ void st_cfl_check_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const float4* __restrict__ prevPos4,
    uint32_t* __restrict__ cflFlag,
    uint32_t* __restrict__ pairCounts
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }
    if (v >= u.vertexCount) return;
    const float3 p = readV3(pos, v);
    const float4 prev4 = __ldg(prevPos4 + v);
    const float3 dp = f3_sub(p, make_float3(prev4.x, prev4.y, prev4.z));
    if (f3_dot(dp, dp) > 0.25f * u.queryRadius * u.queryRadius) {
        atomicExch(cflFlag, 1u);
    }
}

__global__ void st_cfl_prepare_kernel(
    uint32_t* __restrict__ cflFlag,
    uint32_t* __restrict__ doHashFlag
) {
    const uint32_t fast = *cflFlag;
    *cflFlag = 0u;
    *doHashFlag = fast;
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts ----------
__global__ void st_clear_hash_kernel(
    StCudaParams u,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ pairCounts,
    const uint32_t* __restrict__ doHashFlag
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
    }
    if (u.doHash == 0u && (!doHashFlag || *doHashFlag == 0u)) return;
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
    uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ doHashFlag
) {
    if (u.doHash == 0u && (!doHashFlag || *doHashFlag == 0u)) return;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= u.faceCount) return;

    const uint32_t f = gid;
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
    } else {
        uint32_t x = f ^ (u.detectCount * 2654435761u);
        x ^= x >> 16u;
        x *= 2246822519u;
        x ^= x >> 13u;
        const uint32_t r = x % (slot + 1u);
        if (r < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + r] = f;
        }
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

__device__ __forceinline__ bool isDirectNeighbor(uint32_t vertex, const uint4* ring) {
    return vertex == ring[0].x || vertex == ring[0].y || vertex == ring[0].z || vertex == ring[0].w
        || vertex == ring[1].x || vertex == ring[1].y || vertex == ring[1].z || vertex == ring[1].w;
}

__device__ __forceinline__ void evalFaceCand(
    uint32_t v, float3 p, const uint4* directNeighbors, uint32_t f,
    const float* __restrict__ pos, const uint32_t* __restrict__ faces,
    uint32_t* bestId, float* bestD2, bool* bestLocal, uint32_t& worstIdx, float& worstD2
) {
    if (f == INVALID_ID || alreadyInTopK(f, bestId)) return;
    const uint32_t fo = f * 3u;
    const uint32_t la = __ldg(faces + fo);
    const uint32_t lb = __ldg(faces + fo + 1u);
    const uint32_t lc = __ldg(faces + fo + 2u);
    if (v == la || v == lb || v == lc) return;
    const float3 a = readV3(pos, la);
    const float3 b = readV3(pos, lb);
    const float3 c = readV3(pos, lc);
    const float3 triLo = f3_min(a, f3_min(b, c));
    const float3 triHi = f3_max(a, f3_max(b, c));
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(p, triHi), f3_sub(triLo, p)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= worstD2) return;
    const float d2 = triangleDistSq(a, b, c, p);
    if (d2 < worstD2) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        const bool isLocal = isDirectNeighbor(la, directNeighbors) || isDirectNeighbor(lb, directNeighbors) || isDirectNeighbor(lc, directNeighbors);
        if (isLocal && d2 >= LOCAL_CREASE_R2) return;
        bestLocal[worstIdx] = isLocal;
        tryInsertTopK(f, d2, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Lossy Rotating Sampler VT Propagation ----------
__global__ void st_prop_vt_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    const uint32_t* __restrict__ vertGraph8,
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ faceAdj4,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ vtCandIn,
    uint32_t* __restrict__ vtCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    float4* __restrict__ prevPos4,
    const uint32_t* __restrict__ doHashFlag,
    const uint32_t* __restrict__ vertFace2,
    uint32_t* __restrict__ vtRevIn,
    uint32_t* __restrict__ vtRevOut
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t emitF[CAND_K];
    uint32_t emitCnt = 0u;

    if (v < u.vertexCount) {
        const uint32_t effDoHash = (u.doHash != 0u) ? 1u : (doHashFlag ? *doHashFlag : 0u);
        const uint4 own = reinterpret_cast<const uint4*>(vtCandIn)[v];
        const uint4 rev = reinterpret_cast<uint4*>(vtRevIn)[v];
        const bool hasRev = (rev.x != INVALID_ID) || (rev.y != INVALID_ID) || (rev.z != INVALID_ID) || (rev.w != INVALID_ID);
        if (hasRev) {
            reinterpret_cast<uint4*>(vtRevIn)[v] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        }
        const uint4* vg4 = reinterpret_cast<const uint4*>(vertGraph8);
        const uint4 g0 = __ldg(vg4 + v * 2u);
        const uint4 g1 = __ldg(vg4 + v * 2u + 1u);
        const uint32_t graphNeighbors[6] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y };
        uint32_t nbr0[6];
        bool hasSeed = (own.x != INVALID_ID) || hasRev;
        #pragma unroll
        for (uint32_t k = 0u; k < 6u; ++k) {
            const uint32_t nv = graphNeighbors[k];
            const uint32_t c0 = (nv != INVALID_ID) ? __ldg(vtCandIn + nv * CAND_STRIDE) : INVALID_ID;
            nbr0[k] = c0;
            if (c0 != INVALID_ID) hasSeed = true;
        }
        if (effDoHash == 0u && !hasSeed) {
            reinterpret_cast<uint4*>(vtCandOut)[v] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        } else {
            const uint4 directNeighbors[2] = {
                __ldg(vertAdj8 + v * 2u), __ldg(vertAdj8 + v * 2u + 1u)
            };
            const float3 p = readV3(pos, v);
            if (u.doHash == 2u || (u.doHash == 0u && effDoHash != 0u)) {
                prevPos4[v] = make_float4(p.x, p.y, p.z, 0.0f);
            }
            const float trackR2 = u.queryRadius * u.queryRadius;

            uint32_t bestId[CAND_K];
            float bestD2[CAND_K];
            bool bestLocal[CAND_K];
            #pragma unroll
            for (uint32_t k = 0u; k < CAND_K; ++k) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
                bestLocal[k] = false;
            }
            uint32_t worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalFaceCand(v, p, directNeighbors, own.x, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            evalFaceCand(v, p, directNeighbors, own.y, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            evalFaceCand(v, p, directNeighbors, own.z, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            evalFaceCand(v, p, directNeighbors, own.w, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);

            // 1b) NN-Descent / CAGRA reverse-neighbor feedback (slots 0..2 non-local, slot 3 local crease)
            if (hasRev) {
                evalFaceCand(v, p, directNeighbors, rev.x, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                evalFaceCand(v, p, directNeighbors, rev.y, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                evalFaceCand(v, p, directNeighbors, rev.z, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                evalFaceCand(v, p, directNeighbors, rev.w, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            }

            // Supplement temporal propagation when no spatial hash is queried.
            #pragma unroll
            for (uint32_t k = 0u; k < 6u; ++k) {
                if (nbr0[k] != INVALID_ID) {
                    evalFaceCand(v, p, directNeighbors, nbr0[k], pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                    if (effDoHash == 0u) {
                        const uint32_t second = __ldg(vtCandIn + graphNeighbors[k] * CAND_STRIDE + 1u);
                        evalFaceCand(v, p, directNeighbors, second, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                    }
                }
            }

            // 3) Lossy 8-slot rotating unrolled 2x2x2 spatial sampler
            if (effDoHash != 0u) {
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
                                evalFaceCand(v, p, directNeighbors, __ldg(faceHashSlots + hBase + s), pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                            }
                        }
                    }
                }
            }

            // Snapshot the frontier: a closer face can replace any live Top-4 slot.
            const uint32_t seeds[CAND_K] = {bestId[0], bestId[1], bestId[2], bestId[3]};
            #pragma unroll
            for (uint32_t j = 0u; j < CAND_K; ++j) {
                const uint32_t seed = seeds[j];
                if (seed == INVALID_ID) continue;
                const uint4 adjacent = __ldg(reinterpret_cast<const uint4*>(faceAdj4) + seed);
                const uint32_t neighbors[4] = {adjacent.x, adjacent.y, adjacent.z, adjacent.w};
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    evalFaceCand(v, p, directNeighbors, neighbors[k], pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                }
            }
            // CAGRA diversity-preserving slot 0: prioritize the closest non-local opposing-surface hit
            // in slot 0 so 1-seed Graph-JFA (nbr0) propagates opposing-sheet contacts across tight creases,
            // while keeping the closest remaining candidate (e.g. a 1-ring crease) in slot 1 for EE scatter.
            uint32_t min0 = 0u;
            uint32_t bestNL = INVALID_ID;
            float bestNLD2 = trackR2;
            #pragma unroll
            for (uint32_t k = 0u; k < CAND_K; ++k) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
                if (bestId[k] != INVALID_ID && !bestLocal[k] && bestD2[k] < bestNLD2) {
                    bestNLD2 = bestD2[k];
                    bestNL = k;
                }
            }
            if (bestNL != INVALID_ID) min0 = bestNL;
            if (min0 != 0u) {
                const uint32_t tid = bestId[0]; const float td = bestD2[0]; const bool tl = bestLocal[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0]; bestLocal[0] = bestLocal[min0];
                bestId[min0] = tid; bestD2[min0] = td; bestLocal[min0] = tl;
            }
            uint32_t min1 = 1u;
            #pragma unroll
            for (uint32_t k = 2u; k < CAND_K; ++k) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                const uint32_t tid = bestId[1]; const float td = bestD2[1]; const bool tl = bestLocal[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1]; bestLocal[1] = bestLocal[min1];
                bestId[min1] = tid; bestD2[min1] = td; bestLocal[min1] = tl;
            }

            reinterpret_cast<uint4*>(vtCandOut)[v] = make_uint4(bestId[0], bestId[1], bestId[2], bestId[3]);

            // 5) Diversity-preserving NN-Descent / CAGRA reverse-neighbor scatter:
            //    Non-local hits scatter to opposing vertices' slots 0..2; local crease hits scatter only to
            //    their non-adjacent opposite corner's dedicated slot 3 so creases never stomp opposing-sheet hints.
            if (bestId[0] != INVALID_ID) {
                const uint2 vf = __ldg(reinterpret_cast<const uint2*>(vertFace2) + v);
                const uint32_t myF0 = vf.x;
                if (myF0 != INVALID_ID) {
                    const uint32_t myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
                    const uint32_t baseSlot = ((v * 2654435761u) + u.detectCount) % 3u;
                    uint32_t nlDone = 0u;
                    uint32_t nlSlot = baseSlot;
                    uint32_t corner = (v + u.detectCount) % 3u;
                    #pragma unroll
                    for (uint32_t k = 0u; k < CAND_K; ++k) {
                        const uint32_t fk = bestId[k];
                        if (fk == INVALID_ID) continue;
                        const uint32_t fo = fk * 3u;
                        if (!bestLocal[k]) {
                            if (nlDone == 0u) {
                                const uint32_t s0 = baseSlot;
                                const uint32_t s1 = (s0 == 2u) ? 0u : (s0 + 1u);
                                const uint32_t s2 = (s1 == 2u) ? 0u : (s1 + 1u);
                                atomicExch(&vtRevOut[__ldg(faces + fo)      * 4u + s0], myF0);
                                atomicExch(&vtRevOut[__ldg(faces + fo + 1u) * 4u + s1], myF1);
                                atomicExch(&vtRevOut[__ldg(faces + fo + 2u) * 4u + s2], myF0);
                                nlSlot = s1;
                            } else {
                                const uint32_t tv = __ldg(faces + fo + corner);
                                atomicExch(&vtRevOut[tv * 4u + nlSlot], ((nlDone & 1u) != 0u) ? myF1 : myF0);
                                nlSlot = (nlSlot == 2u) ? 0u : (nlSlot + 1u);
                                corner = (corner == 2u) ? 0u : (corner + 1u);
                            }
                            ++nlDone;
                        } else {
                            // Local crease triangle: only scatter to a corner outside v's 1-ring (dedicated slot 3)
                            const uint32_t fa = __ldg(faces + fo);
                            const uint32_t fb = __ldg(faces + fo + 1u);
                            const uint32_t fc = __ldg(faces + fo + 2u);
                            const uint32_t oppV = !isDirectNeighbor(fa, directNeighbors) ? fa : (!isDirectNeighbor(fb, directNeighbors) ? fb : (!isDirectNeighbor(fc, directNeighbors) ? fc : INVALID_ID));
                            if (oppV != INVALID_ID) {
                                atomicExch(&vtRevOut[oppV * 4u + 3u], (((k + u.detectCount) & 1u) != 0u) ? myF1 : myF0);
                            }
                        }
                    }
                }
            }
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
    const uint4* adjU0, const uint4* adjU1, uint32_t oe,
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
    const float eLenSq = f3_dot(d2, d2);
    const float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    const float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (dist2 < worstD2) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        if (dist2 >= LOCAL_CREASE_R2 &&
            (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
             isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1))) return;
        tryInsertTopK(oe, dist2, bestId, bestD2, worstIdx, worstD2);
    }
}

__device__ __forceinline__ void scatterEdgeRevHint(
    uint32_t e, uint32_t u0, uint32_t u1,
    float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    float trackR2, const uint4* adjU0, const uint4* adjU1,
    uint32_t oe, uint32_t slot,
    const float* __restrict__ pos, const uint32_t* __restrict__ edges, uint32_t* __restrict__ eeRevOut
) {
    const uint32_t eo = oe * 2u;
    const uint32_t v0 = __ldg(edges + eo);
    const uint32_t v1 = __ldg(edges + eo + 1u);
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
    const float3 q0 = readV3(pos, v0);
    const float3 q1 = readV3(pos, v1);
    const float3 loQ = f3_min(q0, q1);
    const float3 hiQ = f3_max(q0, q1);
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(loP, hiQ), f3_sub(loQ, hiP)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= trackR2) return;
    if (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
        isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1)) {
        if (gap2 >= LOCAL_CREASE_R2) return;
        const float3 d2 = f3_sub(q1, q0);
        const float eLenSq = f3_dot(d2, d2);
        const float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
        if (closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE) >= LOCAL_CREASE_R2) return;
    }
    atomicExch(&eeRevOut[oe * 4u + slot], e);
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
    const uint4* __restrict__ vertAdj8,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut
) {
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t emitE[CAND_K];
    uint32_t emitCnt = 0u;

    if (e < u.edgeCount) {
        const uint32_t effDoHash = (u.doHash != 0u) ? 1u : (doHashFlag ? *doHashFlag : 0u);
        const uint32_t eo = e * 2u;
        const uint32_t u0 = __ldg(edges + eo);
        const uint32_t u1 = __ldg(edges + eo + 1u);
        const uint4 vt0 = reinterpret_cast<const uint4*>(vtCandOut)[u0];
        const uint4 vt1 = reinterpret_cast<const uint4*>(vtCandOut)[u1];
        const uint4 own = reinterpret_cast<const uint4*>(eeCandIn)[e];
        const uint4 revE = reinterpret_cast<uint4*>(eeRevIn)[e];
        const bool hasRevE = (revE.x != INVALID_ID) || (revE.y != INVALID_ID) || (revE.z != INVALID_ID) || (revE.w != INVALID_ID);
        if (hasRevE) {
            reinterpret_cast<uint4*>(eeRevIn)[e] = make_uint4(INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID);
        }
        const uint32_t gBase = e * 8u;
        uint32_t nbrE[6] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
        uint32_t nbrC[6] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
        bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID) || hasRevE;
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
        if (!hasSeed && effDoHash == 0u) {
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

            const uint4 adjU0[2] = { __ldg(vertAdj8 + u0 * 2u), __ldg(vertAdj8 + u0 * 2u + 1u) };
            const uint4 adjU1[2] = { __ldg(vertAdj8 + u1 * 2u), __ldg(vertAdj8 + u1 * 2u + 1u) };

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

            // Keep the closest seed. Rotate the other probe through the retained
            // slots on irregular meshes; sparse lists fall back to their runner-up.
            const uint32_t secondarySlot = 1u + u.edgeProbePhase % 3u;
            #pragma unroll
            for (uint32_t k = 0u; k < 6u; ++k) {
                if (nbrC[k] != INVALID_ID) {
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, nbrC[k], pos, edges, bestId, bestD2, worstIdx, worstD2);
                    const uint32_t* seeds = eeCandIn + nbrE[k] * CAND_STRIDE;
                    uint32_t secondary = __ldg(seeds + secondarySlot);
                    if (secondary == INVALID_ID) secondary = __ldg(seeds + 1u);
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, secondary, pos, edges, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 3) VT-Face-Derived EE: test the 3 edges of each unique face in vtCandOut[u0] U vtCandOut[u1].
            //    When a face edge fe < e (canonical owner is fe, not e), scatter reverse hint e -> eeRevOut[fe]
            //    instead of discarding the discovery.
            const uint32_t candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
            const uint32_t eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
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
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t fe = __ldg(faceEdges + feBase + k);
                    if (fe < e) {
                        scatterEdgeRevHint(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, trackR2, adjU0, adjU1,
                                           fe, (eeRevSlot + k) & 3u, pos, edges, eeRevOut);
                    } else {
                        evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, pos, edges, bestId, bestD2, worstIdx, worstD2);
                    }
                }
            }

            // 3b) The endpoints' VT lists can miss faces near the middle of a long edge. While the face
            //     hash is fresh and the list still has an open slot, try the edges of the faces in the
            //     midpoint's bucket (the bucket st_insert_hash files face centroids under).
            if (effDoHash != 0u && worstD2 == trackR2) {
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
                    #pragma unroll
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        const uint32_t fe = __ldg(faceEdges + feBase + k);
                        if (fe < e) {
                            scatterEdgeRevHint(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, trackR2, adjU0, adjU1,
                                               fe, (eeRevSlot + s + k) & 3u, pos, edges, eeRevOut);
                        } else {
                            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, pos, edges, bestId, bestD2, worstIdx, worstD2);
                        }
                    }
                }
            }

            // 3c) NN-Descent / CAGRA reverse-neighbor feedback (evaluated after step 3b so midpoint
            //     bucket seeding still runs when an edge has open slots before reverse hints arrive)
            if (hasRevE) {
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.x, pos, edges, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.y, pos, edges, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.z, pos, edges, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.w, pos, edges, bestId, bestD2, worstIdx, worstD2);
            }

            // 4) Post-JFA 1-ring edge expansion around closest edge (with canonical reverse scatter for ne < e)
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
                    const uint32_t slot = (k + u.edgeProbePhase) & 7u;
                    const uint32_t ne = __ldg(edgeAdj8 + sBase + slot);
                    if (ne == INVALID_ID) continue;
                    if (ne < e) {
                        scatterEdgeRevHint(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, trackR2, adjU0, adjU1,
                                           ne, (eeRevSlot + k) & 3u, pos, edges, eeRevOut);
                    } else {
                        evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, pos, edges, bestId, bestD2, worstIdx, worstD2);
                    }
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
    bool cflCheck,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stCflFlag,
    uint32_t* d_stDoHashFlag,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint32_t* d_vertGraph8,
    const uint4* d_vertAdj8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    const uint32_t* d_vertFace2,
    uint32_t* d_faceHashCount,
    uint32_t* d_faceHashSlots,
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
) {
    const uint32_t clearThreads = (params.hashBuckets + 3u) / 4u;
    const uint32_t clearBlocks = (clearThreads + 255u) / 256u;
    const uint32_t insertBlocks = (params.faceCount + 255u) / 256u;

    if (params.doHash != 0u) {
        st_clear_hash_kernel<<<clearBlocks, 256, 0, stream>>>(params, d_faceHashCount, d_pairCounts, d_stDoHashFlag);
        st_insert_hash_kernel<<<insertBlocks, 256, 0, stream>>>(params, d_pos, d_faces, d_faceHashCount, d_faceHashSlots, d_stDoHashFlag);
    } else if (cflCheck) {
        const uint32_t cflBlocks = (params.vertexCount + 255u) / 256u;
        if (cflBlocks > 0u) {
            st_cfl_check_kernel<<<cflBlocks, 256, 0, stream>>>(params, d_pos, d_stPrevPos4, d_stCflFlag, d_pairCounts);
        }
        st_cfl_prepare_kernel<<<1, 1, 0, stream>>>(d_stCflFlag, d_stDoHashFlag);
        st_clear_hash_kernel<<<clearBlocks, 256, 0, stream>>>(params, d_faceHashCount, d_pairCounts, d_stDoHashFlag);
        st_insert_hash_kernel<<<insertBlocks, 256, 0, stream>>>(params, d_pos, d_faces, d_faceHashCount, d_faceHashSlots, d_stDoHashFlag);
    } else {
        st_clear_hash_kernel<<<1, 32, 0, stream>>>(params, d_faceHashCount, d_pairCounts, d_stDoHashFlag);
    }

    const uint32_t vtBlocks = (params.vertexCount + 127u) / 128u;
    if (vtBlocks > 0u) {
        st_prop_vt_kernel<<<vtBlocks, 128, 0, stream>>>(
            params, d_pos, d_faces, d_vertGraph8, d_vertAdj8, d_faceAdj4,
            d_faceHashCount, d_faceHashSlots,
            d_vtCandIn, d_vtCandOut,
            d_pairCounts, d_vtPairV, d_vtPairF,
            d_stPrevPos4, d_stDoHashFlag,
            d_vertFace2, d_vtRevIn, d_vtRevOut
        );
    }

    const uint32_t eeBlocks = (params.edgeCount + 127u) / 128u;
    if (eeBlocks > 0u) {
        st_prop_ee_kernel<<<eeBlocks, 128, 0, stream>>>(
            params, d_pos, d_edges, d_edgeAdj8,
            d_vtCandOut, d_faceEdges,
            d_eeCandIn, d_eeCandOut,
            d_pairCounts, d_eePair0, d_eePair1,
            d_vertAdj8, d_faceHashCount, d_faceHashSlots,
            d_stDoHashFlag,
            d_eeRevIn, d_eeRevOut
        );
    }
    return cudaGetLastError();
}

} // namespace fcd
