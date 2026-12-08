#include <metal_stdlib>
using namespace metal;

constant uint INVALID_ID = 0xffffffffu;
constant uint CAND_STRIDE = 4u;
constant uint CAND_K = 4u;
constant uint HASH_SLOTS_VT = 8u;
constant float LOCAL_CREASE_R2 = 0.0024f * 0.0024f;

struct StMetalParams {
    uint vertexCount;
    uint faceCount;
    uint edgeCount;
    uint maxVtPairs;
    uint maxEePairs;
    uint hashBuckets;
    uint hashMask;
    uint detectCount;
    float queryRadius;
    float localRestRadius;
    float invCellSize;
    float edgeParallelEps;
    uint facePatchCount;
    uint enablePatchCull;
    float invCellSizeE;
    uint doHash;            // 0 = off-hash (check doHashFlag), 1 = hash (stride=1), 2 = hash + save prevPos (stride>1)
    uint edgeProbePhase;
};

struct StCflIndirectParams {
    uint clearTg;
    uint insertTg;
    uint _pad0;
    uint _pad1;
};

struct PatchWorldData {
    float4 loMinCos;
    float4 hiUnused;
    float4 nBar;
};

inline float3 readV3(device const float* arr, uint idx) {
    uint o = idx * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline uint hashCell3(int3 c, uint mask) {
    uint h = (uint(c.x) * 73856093u) + (uint(c.y) * 19349663u) + (uint(c.z) * 83492791u);
    return h & mask;
}

// Coincident corners reduce a face to one segment (or a point).
inline bool collapsedTriDistSq(float3 a, float3 b, float3 c, float3 p, thread float& distSq) {
    bool abCollapsed = all(a == b);
    if (!abCollapsed && !all(a == c) && !all(b == c)) return false;

    float3 edge = abCollapsed ? c - a : b - a;
    float3 ap = p - a;
    float lenSq = dot(edge, edge);
    float t = lenSq > 0.0f ? saturate(dot(ap, edge) / lenSq) : 0.0f;
    float3 diff = ap - t * edge;
    distSq = dot(diff, diff);
    return true;
}

inline float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    float collapsedD2;
    if (collapsedTriDistSq(a, b, c, p, collapsedD2)) return collapsedD2;

    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);

    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }

    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    float3 diff = ap - ab * v - ac * w;
    return dot(diff, diff);
}

inline float closestEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA,
                                       float3 p2, float3 d2, float e, float invE) {
    float3 r = p1 - p2;
    float f = dot(d2, r);
    float c = dot(d1, r);
    float b = dot(d1, d2);
    // |d1 x d2|^2 equals a*e - b*b, but the subtraction cancels for nearly parallel edges, and the
    // old absolute 1e-12 cutoff treated every pair within ~0.6 deg (1 cm edges) to ~2 deg (5 mm
    // edges) as parallel, overestimating their distance. Use the cross products, with a cutoff
    // relative to the edge lengths. (d2 x r).(d1 x d2) equals b*f - c*e.
    float3 n = cross(d1, d2);
    float denom = dot(n, n);
    float s = (denom > 1.0e-12f * a * e) ? saturate(dot(cross(d2, r), n) / denom) : 0.0f;
    float t = (b * s + f) * invE;
    if (t <= 0.0f) {
        t = 0.0f;
        s = saturate(-c * invA);
    } else if (t >= 1.0f) {
        t = 1.0f;
        s = saturate((b - c) * invA);
    }
    float3 diff = fma(d1, s, r) - d2 * t;
    return dot(diff, diff);
}

// ---------- Kept for compatibility ----------
kernel void st_patch_bounds(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device PatchWorldData* patchWorld [[buffer(3)]],
    device atomic_uint* activePatchCount [[buffer(4)]],
    uint fp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    if (fp == 0u && lid == 0u) atomic_store_explicit(&activePatchCount[0], 0u, memory_order_relaxed);
    if (fp >= u.facePatchCount) return;
    if (lid == 0u) {
        patchWorld[fp].loMinCos = float4(0.0f);
        patchWorld[fp].hiUnused = float4(0.0f);
        patchWorld[fp].nBar = float4(0.0f, 1.0f, 0.0f, 0.0f);
    }
}

kernel void st_patch_cull(
    constant StMetalParams& u [[buffer(0)]],
    device const PatchWorldData* patchWorld [[buffer(1)]],
    device const float4* patchRestBounds [[buffer(2)]],
    device uint* patchActive [[buffer(3)]],
    device atomic_uint* activePatchCount [[buffer(4)]],
    uint fp [[thread_position_in_grid]]
) {
    if (fp >= u.facePatchCount) return;
    patchActive[fp] = 1u;
    atomic_fetch_add_explicit(&activePatchCount[0], 1u, memory_order_relaxed);
}

// ---------- Kernel 0a/0b: CFL Motion Check + Indirect Hash Trigger (when hashStride > 1 & off-hash) ----------
kernel void st_cfl_check(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const float4* prevPos4 [[buffer(2)]],
    device atomic_uint* cflFlag [[buffer(3)]],
    device atomic_uint* pairCounts [[buffer(4)]],
    uint v [[thread_position_in_grid]]
) {
    if (v == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }
    if (v >= u.vertexCount) return;
    float3 p = readV3(pos, v);
    float3 dp = p - prevPos4[v].xyz;
    if (dot(dp, dp) > 0.25f * u.queryRadius * u.queryRadius) {
        atomic_store_explicit(&cflFlag[0], 1u, memory_order_relaxed);
    }
}

kernel void st_cfl_prepare(
    constant StCflIndirectParams& cflU [[buffer(0)]],
    device atomic_uint* cflFlag [[buffer(1)]],
    device uint* doHashFlag [[buffer(2)]],
    device uint4* indirectArgs [[buffer(3)]]
) {
    uint fast = atomic_load_explicit(&cflFlag[0], memory_order_relaxed);
    atomic_store_explicit(&cflFlag[0], 0u, memory_order_relaxed);
    doHashFlag[0] = fast;
    indirectArgs[0] = uint4(fast ? cflU.clearTg : 0u, 1u, 1u, 0u);
    indirectArgs[1] = uint4(fast ? cflU.insertTg : 0u, 1u, 1u, 0u);
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts (when effDoHash != 0) ----------
kernel void st_clear_hash(
    constant StMetalParams& u [[buffer(0)]],
    device uint* faceHashCount [[buffer(1)]],
    device atomic_uint* pairCounts [[buffer(2)]],
    device const uint* doHashFlag [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }
    if (u.doHash == 0u && doHashFlag[0] == 0u) return;
    uint idx = gid * 4u;
    if (idx + 3u < u.hashBuckets) {
        *(device uint4*)(faceHashCount + idx) = uint4(0u);
    } else {
        for (uint k = 0u; k < 4u; k++) {
            if (idx + k < u.hashBuckets) {
                faceHashCount[idx + k] = 0u;
            }
        }
    }
}

// ---------- Kernel 2: Lossy Rotating Direct-Slot Face Sampler ----------
kernel void st_insert_hash(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device atomic_uint* faceHashCount [[buffer(3)]],
    device uint* faceHashSlots [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    float invC = u.invCellSize;
    if (gid < u.faceCount) {
        uint f = gid;
        uint fo = f * 3u;
        float3 a = readV3(pos, faces[fo]);
        float3 b = readV3(pos, faces[fo + 1u]);
        float3 c = readV3(pos, faces[fo + 2u]);
        float3 cent = (a + b + c) * (1.0f / 3.0f);
        int3 cell = int3(floor(cent * invC));
        uint h = hashCell3(cell, u.hashMask);
        uint slot = atomic_fetch_add_explicit(&faceHashCount[h], 1u, memory_order_relaxed);
        if (slot < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + slot] = f;
        } else {
            uint x = f ^ (u.detectCount * 2654435761u);
            x ^= x >> 16u;
            x *= 2246822519u;
            x ^= x >> 13u;
            uint r = x % (slot + 1u);
            if (r < HASH_SLOTS_VT) {
                faceHashSlots[h * 8u + r] = f;
            }
        }
    }
}

// ---------- Top-4 Register Cache Helper ----------
inline void tryInsertTopK(uint candId, float d2, thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2) {
    if (d2 >= worstD2) return;
    bestId[worstIdx] = candId;
    bestD2[worstIdx] = d2;
    uint wIdx = 0u;
    float wVal = bestD2[0];
    for (uint k = 1u; k < CAND_K; k++) {
        if (bestD2[k] > wVal) {
            wVal = bestD2[k];
            wIdx = k;
        }
    }
    worstIdx = wIdx;
    worstD2 = wVal;
}

inline bool alreadyInTopK(uint candId, thread const uint* bestId) {
    return (bestId[0] == candId) || (bestId[1] == candId) || (bestId[2] == candId) || (bestId[3] == candId);
}

// vertAdj8 stores direct mesh neighbors. vertGraph8 also includes propagation jumps.
struct DirectNeighbors {
    uint4 first;
    uint4 second;
};

inline bool isDirectNeighbor(uint target, thread const DirectNeighbors& ring) {
    return any(ring.first == target) || any(ring.second == target);
}

inline void evalFaceCand(
    uint v, float3 p, thread const DirectNeighbors& ring, uint f,
    device const float* pos, device const uint* faces,
    thread uint* bestId, thread float* bestD2, thread bool* bestLocal, thread uint& worstIdx, thread float& worstD2
) {
    if (f == INVALID_ID || alreadyInTopK(f, bestId)) return;
    uint fo = f * 3u;
    uint la = faces[fo], lb = faces[fo + 1u], lc = faces[fo + 2u];
    if (v == la || v == lb || v == lc) return;
    float3 a = readV3(pos, la);
    float3 b = readV3(pos, lb);
    float3 c = readV3(pos, lc);
    float3 triLo = min(a, min(b, c));
    float3 triHi = max(a, max(b, c));
    float3 gap = max(max(p - triHi, triLo - p), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worstD2) return;
    float d2 = triangleDistSq(a, b, c, p);
    if (d2 < worstD2) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        bool isLocal = isDirectNeighbor(la, ring) || isDirectNeighbor(lb, ring) || isDirectNeighbor(lc, ring);
        if (isLocal && d2 >= LOCAL_CREASE_R2) return;
        bestLocal[worstIdx] = isLocal;
        tryInsertTopK(f, d2, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Lossy Rotating Sampler VT Propagation ----------
kernel void st_prop_vt(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* vertGraph8 [[buffer(3)]],
    device const uint* faceAdj4 [[buffer(4)]],
    device const uint* faceHashCount [[buffer(5)]],
    device const uint* faceHashSlots [[buffer(6)]],
    device const uint* vtCandIn [[buffer(7)]],
    device uint* vtCandOut [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device float4* prevPos4 [[buffer(12)]],
    device const uint* doHashFlag [[buffer(13)]],
    device const uint* vertFace2 [[buffer(14)]],
    device uint* vtRevIn [[buffer(15)]],
    device atomic_uint* vtRevOut [[buffer(16)]],
    device const DirectNeighbors* vertAdj8 [[buffer(17)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitF[CAND_K];
    uint emitCnt = 0u;

    if (v < u.vertexCount) {
        uint effDoHash = (u.doHash != 0u) ? 1u : doHashFlag[0];
        uint4 own = ((device const uint4*)vtCandIn)[v];
        uint4 rev = ((device uint4*)vtRevIn)[v];
        bool hasRev = any(rev != uint4(INVALID_ID));
        if (hasRev) {
            ((device uint4*)vtRevIn)[v] = uint4(INVALID_ID);
        }
        uint gBase = v * 8u;
        uint nbr0[6];
        bool hasSeed = (own.x != INVALID_ID) || hasRev;
        for (uint k = 0u; k < 6u; k++) {
            uint nv = vertGraph8[gBase + k];
            uint c0 = (nv != INVALID_ID) ? vtCandIn[nv * CAND_STRIDE] : INVALID_ID;
            nbr0[k] = c0;
            if (c0 != INVALID_ID) hasSeed = true;
        }
        if (effDoHash == 0u && !hasSeed) {
            ((device uint4*)vtCandOut)[v] = uint4(INVALID_ID);
        } else {
            const DirectNeighbors ring = vertAdj8[v];
            float3 p = readV3(pos, v);
            if (u.doHash == 2u || (u.doHash == 0u && effDoHash != 0u)) {
                prevPos4[v] = float4(p, 0.0f);
            }
            float trackR2 = u.queryRadius * u.queryRadius;

            uint bestId[CAND_K];
            float bestD2[CAND_K];
            bool bestLocal[CAND_K];
            for (uint k = 0u; k < CAND_K; k++) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
                bestLocal[k] = false;
            }
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalFaceCand(v, p, ring, own.x, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            evalFaceCand(v, p, ring, own.y, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            evalFaceCand(v, p, ring, own.z, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            evalFaceCand(v, p, ring, own.w, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);

            // 1b) NN-Descent / CAGRA reverse-neighbor feedback (slots 0..2 non-local, slot 3 local crease)
            if (hasRev) {
                evalFaceCand(v, p, ring, rev.x, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                evalFaceCand(v, p, ring, rev.y, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                evalFaceCand(v, p, ring, rev.z, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                evalFaceCand(v, p, ring, rev.w, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
            }

            // Supplement temporal propagation when no spatial hash is queried.
            for (uint k = 0u; k < 6u; k++) {
                if (nbr0[k] != INVALID_ID) {
                    evalFaceCand(v, p, ring, nbr0[k], pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                    if (effDoHash == 0u) {
                        const uint second = vtCandIn[vertGraph8[gBase + k] * CAND_STRIDE + 1u];
                        evalFaceCand(v, p, ring, second, pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                    }
                }
            }

            // 3) Lossy 8-slot rotating unrolled 2x2x2 spatial sampler on 0,2,4; 100% hash-free on 1,3 unless CFL triggers!
            if (effDoHash != 0u) {
                float invC = u.invCellSize;
                int3 c0 = int3(floor(p * invC - 0.5f));
                for (int dz = 0; dz <= 1; dz++) {
                    for (int dy = 0; dy <= 1; dy++) {
                        for (int dx = 0; dx <= 1; dx++) {
                            uint h = hashCell3(c0 + int3(dx, dy, dz), u.hashMask);
                            uint cnt = faceHashCount[h];
                            if (cnt == 0u) continue;
                            cnt = min(cnt, HASH_SLOTS_VT);
                            uint hBase = h * 8u;
                            for (uint s = 0u; s < cnt; s++) {
                                evalFaceCand(v, p, ring, faceHashSlots[hBase + s], pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                            }
                        }
                    }
                }
            }

            // Snapshot the frontier: a closer face can replace any live Top-4 slot.
            const uint4 seeds = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            for (uint j = 0u; j < CAND_K; j++) {
                const uint seed = seeds[j];
                if (seed == INVALID_ID) continue;
                const uint4 adjacent = ((device const uint4*)faceAdj4)[seed];
                for (uint k = 0u; k < 4u; k++) {
                    evalFaceCand(v, p, ring, adjacent[k], pos, faces, bestId, bestD2, bestLocal, worstIdx, worstD2);
                }
            }
            // CAGRA diversity-preserving slot 0: prioritize the closest non-local opposing-surface hit
            // in slot 0 so 1-seed Graph-JFA (nbr0) propagates opposing-sheet contacts across tight creases,
            // while keeping the closest remaining candidate (e.g. a 1-ring crease) in slot 1 for EE scatter.
            uint min0 = 0u;
            uint bestNL = INVALID_ID;
            float bestNLD2 = trackR2;
            for (uint k = 0u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
                if (bestId[k] != INVALID_ID && !bestLocal[k] && bestD2[k] < bestNLD2) {
                    bestNLD2 = bestD2[k];
                    bestNL = k;
                }
            }
            if (bestNL != INVALID_ID) min0 = bestNL;
            if (min0 != 0u) {
                uint tid = bestId[0]; float td = bestD2[0]; bool tl = bestLocal[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0]; bestLocal[0] = bestLocal[min0];
                bestId[min0] = tid; bestD2[min0] = td; bestLocal[min0] = tl;
            }
            uint min1 = 1u;
            for (uint k = 2u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                uint tid = bestId[1]; float td = bestD2[1]; bool tl = bestLocal[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1]; bestLocal[1] = bestLocal[min1];
                bestId[min1] = tid; bestD2[min1] = td; bestLocal[min1] = tl;
            }

            ((device uint4*)vtCandOut)[v] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);

            // 5) Diversity-preserving NN-Descent / CAGRA reverse-neighbor scatter:
            //    Non-local hits scatter to opposing vertices' slots 0..2; local crease hits scatter only to
            //    their non-adjacent opposite corner's dedicated slot 3 so creases never stomp opposing-sheet hints.
            if (bestId[0] != INVALID_ID) {
                uint2 vf = ((device const uint2*)vertFace2)[v];
                uint myF0 = vf.x;
                if (myF0 != INVALID_ID) {
                    uint myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
                    uint baseSlot = ((v * 2654435761u) + u.detectCount) % 3u;
                    uint nlDone = 0u;
                    uint nlSlot = baseSlot;
                    uint corner = (v + u.detectCount) % 3u;
                    for (uint k = 0u; k < CAND_K; k++) {
                        uint fk = bestId[k];
                        if (fk == INVALID_ID) continue;
                        uint fo = fk * 3u;
                        if (!bestLocal[k]) {
                            if (nlDone == 0u) {
                                uint s0 = baseSlot;
                                uint s1 = (s0 == 2u) ? 0u : (s0 + 1u);
                                uint s2 = (s1 == 2u) ? 0u : (s1 + 1u);
                                atomic_store_explicit(&vtRevOut[faces[fo]      * 4u + s0], myF0, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[faces[fo + 1u] * 4u + s1], myF1, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[faces[fo + 2u] * 4u + s2], myF0, memory_order_relaxed);
                                nlSlot = s1;
                            } else {
                                uint tv = faces[fo + corner];
                                atomic_store_explicit(&vtRevOut[tv * 4u + nlSlot], (nlDone & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                                nlSlot = (nlSlot == 2u) ? 0u : (nlSlot + 1u);
                                corner = (corner == 2u) ? 0u : (corner + 1u);
                            }
                            nlDone++;
                        } else {
                            // Local crease triangle: only scatter to a corner outside v's 1-ring (dedicated slot 3)
                            uint fa = faces[fo], fb = faces[fo + 1u], fc = faces[fo + 2u];
                            uint oppV = !isDirectNeighbor(fa, ring) ? fa : (!isDirectNeighbor(fb, ring) ? fb : (!isDirectNeighbor(fc, ring) ? fc : INVALID_ID));
                            if (oppV != INVALID_ID) {
                                atomic_store_explicit(&vtRevOut[oppV * 4u + 3u], ((k + u.detectCount) & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                            }
                        }
                    }
                }
            }
            for (uint k = 0u; k < CAND_K; k++) {
                uint fid = bestId[k];
                if (fid != INVALID_ID) {
                    emitF[emitCnt++] = fid;
                }
            }
        }
    }

    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[0], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
        for (uint k = 0u; k < maxW; k++) {
            vtPairV[dst + k] = v;
            vtPairF[dst + k] = emitF[k];
        }
    }
}

inline void evalEdgeCand(
    uint e, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread const DirectNeighbors& adjU0, thread const DirectNeighbors& adjU1, uint oe,
    device const float* pos, device const uint* edges,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (oe == INVALID_ID || oe <= e || alreadyInTopK(oe, bestId)) return;
    uint eo = oe * 2u;
    uint v0 = edges[eo], v1 = edges[eo + 1u];
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
    float3 q0 = readV3(pos, v0);
    float3 d2 = readV3(pos, v1) - q0;
    float3 q1 = q0 + d2;
    float3 loQ = min(q0, q1);
    float3 hiQ = max(q0, q1);
    float3 gap = max(max(loP - hiQ, loQ - hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worstD2) return;
    float eLenSq = dot(d2, d2);
    float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (dist2 < worstD2) {
        // Only a candidate entering Top-4 can be rejected by the crease guard.
        if (dist2 >= LOCAL_CREASE_R2 &&
            (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
             isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1))) return;
        tryInsertTopK(oe, dist2, bestId, bestD2, worstIdx, worstD2);
    }
}

inline void scatterEdgeRevHint(
    uint e, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    float trackR2, thread const DirectNeighbors& adjU0, thread const DirectNeighbors& adjU1,
    uint oe, uint slot, device const float* pos, device const uint* edges, device atomic_uint* eeRevOut
) {
    uint eo = oe * 2u;
    uint v0 = edges[eo], v1 = edges[eo + 1u];
    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
    float3 q0 = readV3(pos, v0);
    float3 q1 = readV3(pos, v1);
    float3 loQ = min(q0, q1);
    float3 hiQ = max(q0, q1);
    float3 gap = max(max(loP - hiQ, loQ - hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= trackR2) return;
    if (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
        isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1)) {
        if (gap2 >= LOCAL_CREASE_R2) return;
        float3 d2 = q1 - q0;
        float eLenSq = dot(d2, d2);
        float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
        if (closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE) >= LOCAL_CREASE_R2) return;
    }
    atomic_store_explicit(&eeRevOut[oe * 4u + slot], e, memory_order_relaxed);
}

// ---------- Kernel 4: VT-Face-Derived + Spatio-Temporal Graph-JFA EE Propagation (Zero Edge Hash!) ----------
kernel void st_prop_ee(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* edges [[buffer(2)]],
    device const uint* edgeAdj8 [[buffer(3)]],
    device const uint* vtCandOut [[buffer(4)]],
    device const uint* faceEdges [[buffer(5)]],
    device const uint* eeCandIn [[buffer(6)]],
    device uint* eeCandOut [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    device const DirectNeighbors* vertAdj8 [[buffer(11)]],
    device const uint* faceHashCount [[buffer(12)]],
    device const uint* faceHashSlots [[buffer(13)]],
    device const uint* doHashFlag [[buffer(14)]],
    device uint* eeRevIn [[buffer(15)]],
    device atomic_uint* eeRevOut [[buffer(16)]],
    uint e [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitE[CAND_K];
    uint emitCnt = 0u;

    if (e < u.edgeCount) {
        uint effDoHash = (u.doHash != 0u) ? 1u : doHashFlag[0];
        uint eo = e * 2u;
        uint u0 = edges[eo];
        uint u1 = edges[eo + 1u];
        uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
        uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
        uint4 own = ((device const uint4*)eeCandIn)[e];
        uint4 revE = ((device uint4*)eeRevIn)[e];
        bool hasRevE = any(revE != uint4(INVALID_ID));
        if (hasRevE) {
            ((device uint4*)eeRevIn)[e] = uint4(INVALID_ID);
        }
        uint gBase = e * 8u;
        bool hasSeed = own.x != INVALID_ID || vt0.x != INVALID_ID || vt1.x != INVALID_ID || hasRevE;
        if (!hasSeed && effDoHash == 0u) {
            for (uint k = 0u; k < 6u; k++) {
                uint ne = edgeAdj8[gBase + k];
                if (ne == INVALID_ID) break;
                if (eeCandIn[ne * CAND_STRIDE] != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }
        // On hash steps an edge with no seeds still runs: step 3b below can find it a first candidate.
        if (!hasSeed && effDoHash == 0u) {
            ((device uint4*)eeCandOut)[e] = uint4(INVALID_ID);
        } else {
            float3 p0 = readV3(pos, u0);
            float3 d1 = readV3(pos, u1) - p0;
            float3 p1 = p0 + d1;
            float aLenSq = dot(d1, d1);
            float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
            float3 loP = min(p0, p1);
            float3 hiP = max(p0, p1);
            float trackR2 = u.queryRadius * u.queryRadius;

            const DirectNeighbors adjU0 = vertAdj8[u0];
            const DirectNeighbors adjU1 = vertAdj8[u1];

            uint bestId[CAND_K];
            float bestD2[CAND_K];
            for (uint k = 0u; k < CAND_K; k++) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
            }
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.x, pos, edges, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.y, pos, edges, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.z, pos, edges, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.w, pos, edges, bestId, bestD2, worstIdx, worstD2);

            // Keep the closest seed. Rotate the other probe through the retained
            // slots on irregular meshes. Sparse lists fall back to their runner-up.
            uint secondarySlot = 1u + u.edgeProbePhase % 3u;
            for (uint k = 0u; k < 6u; k++) {
                uint ne = edgeAdj8[gBase + k];
                if (ne == INVALID_ID) break;
                uint4 seeds = ((device const uint4*)eeCandIn)[ne];
                if (seeds.x == INVALID_ID) continue;
                uint secondary = seeds[secondarySlot];
                if (secondary == INVALID_ID) secondary = seeds.y;
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, seeds.x, pos, edges, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, secondary, pos, edges, bestId, bestD2, worstIdx, worstD2);
            }

            // 3) VT-Face-Derived EE: test the 3 edges of each unique face in vtCandOut[u0] U vtCandOut[u1].
            //    When a face edge fe < e (canonical owner is fe, not e), scatter reverse hint e -> eeRevOut[fe]
            //    instead of discarding the discovery.
            uint candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
            uint eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
            for (uint i = 0u; i < 8u; i++) {
                uint f = candFaces[i];
                if (f == INVALID_ID) continue;
                bool dup = false;
                for (uint j = 0u; j < i; j++) {
                    if (candFaces[j] == f) { dup = true; break; }
                }
                if (dup) continue;
                uint feBase = f * 3u;
                for (uint k = 0u; k < 3u; k++) {
                    uint fe = faceEdges[feBase + k];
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
                float invC = u.invCellSize;
                uint h = hashCell3(int3(floor((p0 + p1) * (0.5f * invC))), u.hashMask);
                uint cnt = min(faceHashCount[h], HASH_SLOTS_VT);
                for (uint s = 0u; s < cnt; s++) {
                    uint feBase = faceHashSlots[h * 8u + s] * 3u;
                    for (uint k = 0u; k < 3u; k++) {
                        uint fe = faceEdges[feBase + k];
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
            uint min0 = 0u;
            for (uint k = 1u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            uint bestE0 = bestId[min0];
            if (bestE0 != INVALID_ID) {
                uint sBase = bestE0 * 8u;
                for (uint k = 0u; k < 4u; k++) {
                    uint slot = (k + u.edgeProbePhase) & 7u;
                    uint ne = edgeAdj8[sBase + slot];
                    if (ne == INVALID_ID) continue;
                    if (ne < e) {
                        scatterEdgeRevHint(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, trackR2, adjU0, adjU1,
                                           ne, (eeRevSlot + k) & 3u, pos, edges, eeRevOut);
                    } else {
                        evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, pos, edges, bestId, bestD2, worstIdx, worstD2);
                    }
                }
                for (uint k = 0u; k < CAND_K; k++) {
                    if (bestD2[k] < bestD2[min0]) min0 = k;
                }
            }
            if (min0 != 0u) {
                uint tid = bestId[0]; float td = bestD2[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0];
                bestId[min0] = tid; bestD2[min0] = td;
            }
            uint min1 = 1u;
            for (uint k = 2u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                uint tid = bestId[1]; float td = bestD2[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1];
                bestId[min1] = tid; bestD2[min1] = td;
            }

            ((device uint4*)eeCandOut)[e] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            for (uint k = 0u; k < CAND_K; k++) {
                uint oid = bestId[k];
                if (oid != INVALID_ID && oid > e) {
                    emitE[emitCnt++] = oid;
                }
            }
        }
    }

    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[1], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
        for (uint k = 0u; k < maxW; k++) {
            eePair0[dst + k] = e;
            eePair1[dst + k] = emitE[k];
        }
    }
}
