/* Shared GPU constants, uniform structs, and pure geometry/top-K helpers
 * used identically by Apple Metal (StKnn.metal / Bvh8.metal), NVIDIA CUDA
 * (cuda/src/st_knn.cu / cuda/src/bvh8.cu), and host C++ parity unit tests.
 *
 * Keep this header valid under:
 *   - Metal Shading Language 3.0+ (__METAL_VERSION__)
 *   - CUDA C++17 (__CUDACC__)
 *   - Standard C++17 (host unit tests)
 */

#ifndef FCD_GPU_COMMON_H
#define FCD_GPU_COMMON_H

#if !defined(__METAL_VERSION__) && !defined(FCD_GPU_COMMON_NO_STD_INCLUDES)
#include <cmath>
#include <cstdint>
#endif

/* When included from CUDA or host C++ after `core/include/fcd_params.h`,
 * reuse the exact C99 definitions directly. Under standalone Metal runtime
 * string compilation (or host parity tests that `#undef FCD_PARAMS_H` inside
 * a mirror namespace), provide the identical definitions here. */
#ifndef FCD_PARAMS_H
#define FCD_INVALID_ID               0xffffffffu
#define FCD_CAND_STRIDE              4u
#define FCD_CAND_K                   4u
#define FCD_HASH_SLOTS_VT            8u
#define FCD_LOCAL_CREASE_R2          (0.0024f * 0.0024f)
#define FCD_DEFAULT_QUERY_RADIUS     0.0075f
#define FCD_ST_HASH_CELL_R_SCALE     0.75f
#define FCD_ST_HASH_CELL_EDGE_SCALE  0.65f
#define FCD_BVH8_R2H_SCALE           1.005f
#define FCD_BVH8_R2H_EPS             1.0e-6f
#define FCD_BVH8_PRED_CFL_R2_SCALE   0.0625f
#define FCD_BVH8_SECOND_PASS_CURRENT_POSE (-1.0e-30f)
#define FCD_BVH8_REFIT_SKIP_POS4     1u
#define FCD_BVH8_REFIT_PRESERVE_COUNTERS 2u
#define FCD_BVH8_REFIT_FULL_LOOKAHEAD 4u
#define FCD_ST_DO_HASH_MASK          3u
#define FCD_ST_FLAG_FAST_BUDGET      4u
#define FCD_ST_FLAG_PRESERVE_COUNTERS 8u
#define FCD_ST_FLAG_FAN_RECOVERY    16u
#define FCD_ST_FLAG_NO_EMIT         32u
#define FCD_ST_FLAG_SIGNED_REV8     64u

struct FcdStParams {
    uint32_t vertexCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    uint32_t hashBuckets;
    uint32_t hashMask;
    uint32_t detectCount;
    uint32_t edgeProbePhase;
    float queryRadius;
    float invHashCell;      /* 1.0f / max(queryRadius * 0.75f + avgEdgeLen * 0.65f, avgEdgeLen) */
    uint32_t doHash;        /* 0 = off-hash (check doHashFlag), 1 = hash (stride=1), 2 = hash + save prevPos (stride>1) */
};

struct FcdBvh8Params {
    uint32_t vertexCount;
    uint32_t primCount;
    uint32_t numLevels;
    uint32_t maxPairs;
    float queryRadius;
    float queryRadiusSq;
    float predictScale;
    uint32_t levelOffset[8];
    uint32_t levelCount[8];
};

struct FcdBvh8UpperParams {
    uint32_t startLevel;
    uint32_t faceInCount;
    uint32_t edgeInCount;
    uint32_t faceTgCount;
};

struct FcdBvhBounds {
    float loX, loY, loZ, _pad0;
    float hiX, hiY, hiZ, _pad1;
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(FcdStParams) == 48, "FcdStParams must be 48 bytes");
static_assert(sizeof(FcdBvh8Params) == 92, "FcdBvh8Params must be 92 bytes");
static_assert(sizeof(FcdBvh8UpperParams) == 16, "FcdBvh8UpperParams must be 16 bytes");
static_assert(sizeof(FcdBvhBounds) == 32, "FcdBvhBounds must be 32 bytes");
#endif
#endif /* FCD_PARAMS_H */

/* Per-step packed ST-kNN geometry records (48 bytes per face, 32 bytes per edge).
 * Each row's w lane carries a vertex ID (bit-cast, never used as a float). */
#if defined(__METAL_VERSION__)
struct FcdStFaceGeo { float4 a; float4 b; float4 c; };
struct FcdStEdgeGeo { float4 p0; float4 p1; };
static_assert(sizeof(FcdStFaceGeo) == 48 && sizeof(FcdStEdgeGeo) == 32, "ST-kNN geometry record layout");
#elif defined(__CUDACC__)
struct alignas(16) FcdStFaceGeo { float4 a, b, c; };
struct alignas(16) FcdStEdgeGeo { float4 p0, p1; };
static_assert(sizeof(FcdStFaceGeo) == 48 && sizeof(FcdStEdgeGeo) == 32, "ST-kNN geometry record layout");
#endif

/* ---------- Cross-language GPU function & vector primitives ---------- */

#if defined(__METAL_VERSION__)
#define FCD_GPU_FN inline
#define FCD_THREAD thread
typedef float3 FcdF3;
FCD_GPU_FN FcdF3 fcd_f3(float x, float y, float z) { return float3(x, y, z); }
FCD_GPU_FN FcdF3 fcd_fma3(FcdF3 a, float s, FcdF3 b) { return fma(a, s, b); }
FCD_GPU_FN FcdF3 fcd_min3(FcdF3 a, FcdF3 b) { return min(a, b); }
FCD_GPU_FN FcdF3 fcd_max3(FcdF3 a, FcdF3 b) { return max(a, b); }
FCD_GPU_FN float fcd_dot(FcdF3 a, FcdF3 b) { return dot(a, b); }
FCD_GPU_FN FcdF3 fcd_cross(FcdF3 a, FcdF3 b) { return cross(a, b); }
FCD_GPU_FN bool  fcd_eq3(FcdF3 a, FcdF3 b) { return all(a == b); }
FCD_GPU_FN float fcd_fma(float a, float b, float c) { return fma(a, b, c); }
FCD_GPU_FN float fcd_clamp01(float x) { return saturate(x); }
FCD_GPU_FN float fcd_select_f32(bool cond, float a, float b) { return select(b, a, cond); }
FCD_GPU_FN int32_t fcd_floor_i32(float x) { return int32_t(floor(x)); }
#else
#if defined(__CUDACC__)
#define FCD_GPU_FN __device__ __forceinline__
#define FCD_FMA(a, b, c) fmaf((a), (b), (c))
#define FCD_FMIN(a, b)   fminf((a), (b))
#define FCD_FMAX(a, b)   fmaxf((a), (b))
#define FCD_FLOOR(x)     floorf((x))
#else
#define FCD_GPU_FN inline
#define FCD_FMA(a, b, c) std::fma((a), (b), (c))
#define FCD_FMIN(a, b)   std::fmin((a), (b))
#define FCD_FMAX(a, b)   std::fmax((a), (b))
#define FCD_FLOOR(x)     std::floor((x))
#endif
#define FCD_THREAD

struct FcdF3 {
    float x, y, z;
#if defined(__CUDACC__)
    FcdF3() = default;
    FCD_GPU_FN FcdF3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    FCD_GPU_FN FcdF3(float3 v) : x(v.x), y(v.y), z(v.z) {}
    FCD_GPU_FN operator float3() const { return make_float3(x, y, z); }
#endif
};

FCD_GPU_FN FcdF3 fcd_f3(float x, float y, float z) { return FcdF3{x, y, z}; }
FCD_GPU_FN FcdF3 operator+(FcdF3 a, FcdF3 b) { return FcdF3{a.x + b.x, a.y + b.y, a.z + b.z}; }
FCD_GPU_FN FcdF3 operator-(FcdF3 a, FcdF3 b) { return FcdF3{a.x - b.x, a.y - b.y, a.z - b.z}; }
FCD_GPU_FN FcdF3 operator*(FcdF3 a, float s) { return FcdF3{a.x * s, a.y * s, a.z * s}; }
FCD_GPU_FN FcdF3 fcd_fma3(FcdF3 a, float s, FcdF3 b) {
    return FcdF3{FCD_FMA(a.x, s, b.x), FCD_FMA(a.y, s, b.y), FCD_FMA(a.z, s, b.z)};
}
FCD_GPU_FN FcdF3 fcd_min3(FcdF3 a, FcdF3 b) { return FcdF3{FCD_FMIN(a.x, b.x), FCD_FMIN(a.y, b.y), FCD_FMIN(a.z, b.z)}; }
FCD_GPU_FN FcdF3 fcd_max3(FcdF3 a, FcdF3 b) { return FcdF3{FCD_FMAX(a.x, b.x), FCD_FMAX(a.y, b.y), FCD_FMAX(a.z, b.z)}; }
FCD_GPU_FN float fcd_dot(FcdF3 a, FcdF3 b) { return FCD_FMA(a.x, b.x, FCD_FMA(a.y, b.y, a.z * b.z)); }
FCD_GPU_FN FcdF3 fcd_cross(FcdF3 a, FcdF3 b) {
    return FcdF3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
FCD_GPU_FN bool  fcd_eq3(FcdF3 a, FcdF3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
FCD_GPU_FN float fcd_fma(float a, float b, float c) { return FCD_FMA(a, b, c); }
FCD_GPU_FN float fcd_clamp01(float x) { return FCD_FMIN(1.0f, FCD_FMAX(0.0f, x)); }
FCD_GPU_FN float fcd_select_f32(bool cond, float a, float b) { return cond ? a : b; }
FCD_GPU_FN int32_t fcd_floor_i32(float x) { return static_cast<int32_t>(FCD_FLOOR(x)); }
#undef FCD_FMA
#undef FCD_FMIN
#undef FCD_FMAX
#undef FCD_FLOOR
#endif

/* Fast EE visits one of three neighbor pairs per step. Advance the secondary
 * slot only after a complete sweep. Using phase % 3 for both choices would
 * permanently couple each pair to just one secondary slot at K=4. */
FCD_GPU_FN uint32_t fcd_st_ee_secondary_slot(uint32_t phase, uint32_t slots, bool fast) {
    return 1u + (fast ? phase / 3u : phase) % (slots - 1u);
}

/* One wing expansion per fast step. Give a new nearest target priority. If
 * the same target still leads, spend this step on the runner-up when present. */
FCD_GPU_FN uint32_t fcd_st_fast_wing_seed(uint32_t previous, uint32_t first, uint32_t second) {
    return first == previous && second != FCD_INVALID_ID ? second : first;
}

/* ---------- Shared Spatial Hashing & Reservoir Sampling ---------- */

FCD_GPU_FN uint32_t fcd_hash_cell3(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    const uint32_t h = (static_cast<uint32_t>(cx) * 73856093u)
                     + (static_cast<uint32_t>(cy) * 19349663u)
                     + (static_cast<uint32_t>(cz) * 83492791u);
    return h & mask;
}

/* Deterministic per-step reservoir slot hash for ST-kNN hash bucket overflow (PR #17). */
FCD_GPU_FN uint32_t fcd_st_reservoir_slot(uint32_t faceId, uint32_t detectCount, uint32_t slot) {
    uint32_t x = faceId ^ (detectCount * 2654435761u);
    x ^= x >> 16u;
    x *= 2246822519u;
    x ^= x >> 13u;
    return x % (slot + 1u);
}

/* ---------- Shared Exact Distance Primitives ---------- */

FCD_GPU_FN float fcd_point_box_dist_sq(FcdF3 p, FcdF3 lo, FcdF3 hi) {
    const FcdF3 zero = fcd_f3(0.0f, 0.0f, 0.0f);
    const FcdF3 gap = fcd_max3(fcd_max3(p - hi, lo - p), zero);
    return fcd_dot(gap, gap);
}

FCD_GPU_FN float fcd_box_dist_sq(FcdF3 loA, FcdF3 hiA, FcdF3 loB, FcdF3 hiB) {
    const FcdF3 zero = fcd_f3(0.0f, 0.0f, 0.0f);
    const FcdF3 gap = fcd_max3(fcd_max3(loA - hiB, loB - hiA), zero);
    return fcd_dot(gap, gap);
}

/* Coincident corners reduce a face to one segment or a point (PR #23). */
FCD_GPU_FN bool fcd_collapsed_tri_dist_sq(FcdF3 a, FcdF3 b, FcdF3 c, FcdF3 p, FCD_THREAD float& distSq) {
    const bool abCollapsed = fcd_eq3(a, b);
    if (!abCollapsed && !fcd_eq3(a, c) && !fcd_eq3(b, c)) return false;

    const FcdF3 edge = (abCollapsed ? c : b) - a;
    const FcdF3 ap = p - a;
    const float lenSq = fcd_dot(edge, edge);
    const float t = (lenSq > 0.0f) ? fcd_clamp01(fcd_dot(ap, edge) / lenSq) : 0.0f;
    const FcdF3 diff = fcd_fma3(edge, -t, ap);
    distSq = fcd_dot(diff, diff);
    return true;
}

/* Branchless Ericson Voronoi triangle distance squared for ST-kNN warps/SIMD groups (PR #54).
 * Computes every region expression and selects in priority order matching the early-return chain. */
FCD_GPU_FN float fcd_tri_dist_sq_branchless(FcdF3 a, FcdF3 b, FcdF3 c, FcdF3 p) {
    const FcdF3 ab = b - a;
    const FcdF3 ac = c - a;
    const FcdF3 ap = p - a;
    const FcdF3 bp = p - b;
    const FcdF3 cp = p - c;
    const float d1 = fcd_dot(ab, ap), d2 = fcd_dot(ac, ap);
    const float d3 = fcd_dot(ab, bp), d4 = fcd_dot(ac, bp);
    const float d5 = fcd_dot(ab, cp), d6 = fcd_dot(ac, cp);
    const float vc = d1 * d4 - d3 * d2;
    const float vb = d5 * d2 - d1 * d6;
    const float va = d3 * d6 - d5 * d4;
    const float e43 = d4 - d3, e56 = d5 - d6;

    const bool rA  = (d1 <= 0.0f) & (d2 <= 0.0f);
    const bool rB  = (d3 >= 0.0f) & (d4 <= d3);
    const bool rAB = (vc <= 0.0f) & (d1 >= 0.0f) & (d3 <= 0.0f);
    const bool rC  = (d6 >= 0.0f) & (d5 <= d6);
    const bool rAC = (vb <= 0.0f) & (d2 >= 0.0f) & (d6 <= 0.0f);
    const bool rBC = (va <= 0.0f) & (e43 >= 0.0f) & (e56 >= 0.0f);

    const float dAB = d1 - d3, dAC = d2 - d6, dBC = e43 + e56, dIn = va + vb + vc;
    const float tAB = d1 / fcd_select_f32(dAB != 0.0f, dAB, 1.0f);
    const float tAC = d2 / fcd_select_f32(dAC != 0.0f, dAC, 1.0f);
    const float tBC = e43 / fcd_select_f32(dBC != 0.0f, dBC, 1.0f);
    const float inv = 1.0f / fcd_select_f32(dIn != 0.0f, dIn, 1.0f);

    const FcdF3 toFace = fcd_fma3(ac, -(vc * inv), fcd_fma3(ab, -(vb * inv), ap));
    const FcdF3 toBC = fcd_fma3(c - b, -tBC, bp);
    const FcdF3 toAC = fcd_fma3(ac, -tAC, ap);
    const FcdF3 toAB = fcd_fma3(ab, -tAB, ap);

    float distSq = fcd_dot(toFace, toFace);
    distSq = fcd_select_f32(rBC, fcd_dot(toBC, toBC), distSq);
    distSq = fcd_select_f32(rAC, fcd_dot(toAC, toAC), distSq);
    distSq = fcd_select_f32(rC,  fcd_dot(cp, cp),     distSq);
    distSq = fcd_select_f32(rAB, fcd_dot(toAB, toAB), distSq);
    distSq = fcd_select_f32(rB,  fcd_dot(bp, bp),     distSq);
    distSq = fcd_select_f32(rA,  fcd_dot(ap, ap),     distSq);

    float collapsedD2;
    if (fcd_collapsed_tri_dist_sq(a, b, c, p, collapsedD2)) distSq = collapsedD2;
    return distSq;
}

FCD_GPU_FN float fcd_tri_dist_sq(FcdF3 a, FcdF3 b, FcdF3 c, FcdF3 p) {
    float collapsedD2;
    if (fcd_collapsed_tri_dist_sq(a, b, c, p, collapsedD2)) return collapsedD2;

    const FcdF3 ab = b - a;
    const FcdF3 ac = c - a;
    const FcdF3 ap = p - a;
    const float d1 = fcd_dot(ab, ap), d2 = fcd_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return fcd_dot(ap, ap);

    const FcdF3 bp = p - b;
    const float d3 = fcd_dot(ab, bp), d4 = fcd_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return fcd_dot(bp, bp);

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const FcdF3 diff = fcd_fma3(ab, -(d1 / (d1 - d3)), ap);
        return fcd_dot(diff, diff);
    }

    const FcdF3 cp = p - c;
    const float d5 = fcd_dot(ab, cp), d6 = fcd_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return fcd_dot(cp, cp);

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const FcdF3 diff = fcd_fma3(ac, -(d2 / (d2 - d6)), ap);
        return fcd_dot(diff, diff);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const FcdF3 diff = fcd_fma3(c - b, -w, bp);
        return fcd_dot(diff, diff);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    const FcdF3 diff = fcd_fma3(ac, -w, fcd_fma3(ab, -v, ap));
    return fcd_dot(diff, diff);
}

FCD_GPU_FN float fcd_tri_dist_sq_bounded(FcdF3 a, FcdF3 b, FcdF3 c, FcdF3 p, float r2) {
    float collapsedD2;
    if (fcd_collapsed_tri_dist_sq(a, b, c, p, collapsedD2)) return collapsedD2;

    const FcdF3 ap = p - a;
    const FcdF3 ab = b - a;
    const FcdF3 ac = c - a;
    const FcdF3 n = fcd_cross(ab, ac);
    const float dPlane = fcd_dot(ap, n);
    const float nn = fcd_dot(n, n);
    if (dPlane * dPlane > r2 * nn)
        return r2 < 1.0e20f ? 1.0e20f : 0x1.fffffep127f;

    const float d1 = fcd_dot(ab, ap), d2 = fcd_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return fcd_dot(ap, ap);

    const FcdF3 bp = p - b;
    const float d3 = fcd_dot(ab, bp), d4 = fcd_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return fcd_dot(bp, bp);

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const FcdF3 diff = fcd_fma3(ab, -(d1 / (d1 - d3)), ap);
        return fcd_dot(diff, diff);
    }

    const FcdF3 cp = p - c;
    const float d5 = fcd_dot(ab, cp), d6 = fcd_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return fcd_dot(cp, cp);

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const FcdF3 diff = fcd_fma3(ac, -(d2 / (d2 - d6)), ap);
        return fcd_dot(diff, diff);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const FcdF3 diff = fcd_fma3(c - b, -w, bp);
        return fcd_dot(diff, diff);
    }

    return (nn > 0.0f) ? (dPlane * dPlane / nn) : fcd_tri_dist_sq(a, b, c, p);
}

// Match ST-kNN: only zero or subnormal squared lengths lack a safe
// reciprocal. A world-space epsilon can turn a short segment into a point.
FCD_GPU_FN float fcd_edge_inv_len_sq(float lenSq) {
    return lenSq >= 0x1p-126f ? 1.0f / lenSq : 0.0f;
}

/* Cross-product, scale-relative edge-edge distance squared (PR #10/#15 + PR #40 world precision):
 * avoids catastrophic cancellation in `a*e - b*b` for nearly parallel edges and evaluates the
 * closest-point difference relative to `r = p1 - p2` so large world offsets stay accurate. */
FCD_GPU_FN float fcd_edge_dist_sq_st(
    FcdF3 p1, FcdF3 d1, float a, float invA,
    FcdF3 p2, FcdF3 d2, float e, float invE
) {
    const FcdF3 r = p1 - p2;
    const float f = fcd_dot(d2, r);
    const float c = fcd_dot(d1, r);
    const float b = fcd_dot(d1, d2);
    const FcdF3 n = fcd_cross(d1, d2);
    const float denom = fcd_dot(n, n);
    float s = (denom > 1.0e-12f * a * e)
            ? fcd_clamp01(fcd_dot(fcd_cross(d2, r), n) / denom)
            : 0.0f;
    float t = fcd_fma(b, s, f) * invE;
    if (t <= 0.0f) {
        t = 0.0f;
        s = fcd_clamp01(-c * invA);
    } else if (t >= 1.0f) {
        t = 1.0f;
        s = fcd_clamp01((b - c) * invA);
    }
    const FcdF3 diff = fcd_fma3(d1, s, r) - d2 * t;
    return fcd_dot(diff, diff);
}

FCD_GPU_FN float fcd_edge_dist_sq_bvh(
    FcdF3 p1, FcdF3 d1, float a, float invA,
    FcdF3 p2, FcdF3 q2
) {
    const FcdF3 r = p1 - p2;
    const FcdF3 d2 = q2 - p2;
    const float e = fcd_dot(d2, d2);
    const float b = fcd_dot(d1, d2);
    const float c = fcd_dot(d1, r);
    const float f = fcd_dot(d2, r);
    // Use the same cross products as ST-kNN to retain precision for nearly parallel edges.
    const FcdF3 n = fcd_cross(d1, d2);
    const float denom = fcd_dot(n, n);
    float s = (denom > 1.0e-12f * a * e)
            ? fcd_clamp01(fcd_dot(fcd_cross(d2, r), n) / denom)
            : 0.0f;
    const float tNum = fcd_fma(b, s, f);
    float t;
    if (tNum <= 0.0f) {
        t = 0.0f;
        s = fcd_clamp01(-c * invA);
    } else if (tNum >= e) {
        t = 1.0f;
        s = fcd_clamp01((b - c) * invA);
    } else {
        t = tNum / e;
    }
    const FcdF3 diff = fcd_fma3(d1, s, r) - d2 * t;
    return fcd_dot(diff, diff);
}

#if defined(__METAL_VERSION__)
FCD_GPU_FN FcdF3 fcd_select_f3(bool cond, FcdF3 a, FcdF3 b) { return select(b, a, cond); }
#else
FCD_GPU_FN FcdF3 fcd_select_f3(bool cond, FcdF3 a, FcdF3 b) { return cond ? a : b; }
#endif

/* Branchless bounded Ericson Voronoi triangle distance squared (used by meshlet-knn).
 * Plane-culls faces farther than `r2`, handles collapsed triangles via `fcd_collapsed_tri_dist_sq`,
 * and selects across Voronoi regions without divergent control flow. */
FCD_GPU_FN float fcd_tri_dist_sq_bounded_branchless(FcdF3 a, FcdF3 b, FcdF3 c, FcdF3 p, float r2) {
    const FcdF3 ap = p - a;
    const FcdF3 ab = b - a;
    const FcdF3 ac = c - a;
    const FcdF3 n = fcd_cross(ab, ac);
    const float nn = fcd_dot(n, n);
    // If b == c, a fused cross product can leave a rounding residual
    // even though ab == ac. If a matches either corner, one operand is zero.
    if (fcd_eq3(b, c) || nn <= 0.0f) {
        float collapsedD2;
        if (fcd_collapsed_tri_dist_sq(a, b, c, p, collapsedD2)) return collapsedD2;
    }
    const float dPlane = fcd_dot(ap, n);
    if (dPlane * dPlane > r2 * nn)
        return r2 < 1.0e20f ? 1.0e20f : 0x1.fffffep127f;

    const FcdF3 bp = p - b;
    const FcdF3 cp = p - c;
    const float d1 = fcd_dot(ab, ap), d2 = fcd_dot(ac, ap);
    const float d3 = fcd_dot(ab, bp), d4 = fcd_dot(ac, bp);
    const float d5 = fcd_dot(ab, cp), d6 = fcd_dot(ac, cp);
    const float vc = d1 * d4 - d3 * d2;
    const float vb = d5 * d2 - d1 * d6;
    const float va = d3 * d6 - d5 * d4;
    const float e43 = d4 - d3, e56 = d5 - d6;

    const bool rA  = (d1 <= 0.0f) & (d2 <= 0.0f);
    const bool rB  = (d3 >= 0.0f) & (d4 <= d3);
    const bool rAB = (vc <= 0.0f) & (d1 >= 0.0f) & (d3 <= 0.0f);
    const bool rC  = (d6 >= 0.0f) & (d5 <= d6);
    const bool rAC = (vb <= 0.0f) & (d2 >= 0.0f) & (d6 <= 0.0f);
    const bool rBC = (va <= 0.0f) & (e43 >= 0.0f) & (e56 >= 0.0f);

    FcdF3 orig = bp;
    FcdF3 dir  = c - b;
    float num  = e43;
    float den  = e43 + e56;
    orig = fcd_select_f3(rAC, ap, orig); dir = fcd_select_f3(rAC, ac, dir); num = fcd_select_f32(rAC, d2,   num); den = fcd_select_f32(rAC, d2 - d6, den);
    orig = fcd_select_f3(rC,  cp, orig);                                    num = fcd_select_f32(rC,  0.0f, num); den = fcd_select_f32(rC,  1.0f,    den);
    orig = fcd_select_f3(rAB, ap, orig); dir = fcd_select_f3(rAB, ab, dir); num = fcd_select_f32(rAB, d1,   num); den = fcd_select_f32(rAB, d1 - d3, den);
    orig = fcd_select_f3(rB,  bp, orig);                                    num = fcd_select_f32(rB,  0.0f, num); den = fcd_select_f32(rB,  1.0f,    den);
    orig = fcd_select_f3(rA,  ap, orig);                                    num = fcd_select_f32(rA,  0.0f, num); den = fcd_select_f32(rA,  1.0f,    den);

    const float t = (den != 0.0f) ? (num / den) : 0.0f;
    const FcdF3 diff = fcd_fma3(dir, -t, orig);
    const float bndD2 = fcd_dot(diff, diff);
    const float intD2 = (nn > 0.0f) ? ((dPlane * dPlane) / nn) : bndD2;
    const bool onBnd = (rA | rB | rC | rAB | rAC | rBC) != 0;
    return fcd_select_f32(onBnd, bndD2, intD2);
}

/* Branchless cross-product edge-edge distance squared (computes e/invE inline; used by meshlet-knn). */
FCD_GPU_FN float fcd_edge_dist_sq_branchless(
    FcdF3 p1, FcdF3 d1, float a, float invA,
    FcdF3 p2, FcdF3 d2
) {
    const FcdF3 r = p1 - p2;
    const float e = fcd_dot(d2, d2);
    const float invE = fcd_edge_inv_len_sq(e);
    const float f = fcd_dot(d2, r);
    const float c = fcd_dot(d1, r);
    const float b = fcd_dot(d1, d2);
    const FcdF3 n = fcd_cross(d1, d2);
    const float nd = fcd_dot(n, n);
    float s = (nd > 1.0e-12f * a * e)
            ? fcd_clamp01(fcd_dot(fcd_cross(d2, r), n) / nd)
            : 0.0f;
    const float tRaw = fcd_fma(b, s, f) * invE;
    const float t = fcd_clamp01(tRaw);
    s = fcd_select_f32(tRaw >= 1.0f, fcd_clamp01((b - c) * invA), s);
    s = fcd_select_f32(tRaw <= 0.0f, fcd_clamp01(-c * invA), s);
    const FcdF3 diff = fcd_fma3(d2, -t, fcd_fma3(d1, s, r));
    return fcd_dot(diff, diff);
}

/* ---------- Shared Scalar-Register Sorted Top-4 Caches (PR #20) ---------- */

struct FcdStTop4 {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;

    FCD_GPU_FN void init(float r2) {
        id0 = FCD_INVALID_ID; id1 = FCD_INVALID_ID; id2 = FCD_INVALID_ID; id3 = FCD_INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    FCD_GPU_FN bool contains(uint32_t id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    FCD_GPU_FN void insert(uint32_t id, float dist2) {
        if (dist2 >= d3) return;
        if (dist2 < d2) {
            d3 = d2; id3 = id2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0;
                    d0 = dist2; id0 = id;
                } else {
                    d1 = dist2; id1 = id;
                }
            } else {
                d2 = dist2; id2 = id;
            }
        } else {
            d3 = dist2; id3 = id;
        }
    }
};

struct FcdStVtTop4 {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;
    bool l0, l1, l2, l3;

    FCD_GPU_FN void init(float r2) {
        id0 = FCD_INVALID_ID; id1 = FCD_INVALID_ID; id2 = FCD_INVALID_ID; id3 = FCD_INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
        l0 = false; l1 = false; l2 = false; l3 = false;
    }

    FCD_GPU_FN bool contains(uint32_t id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    FCD_GPU_FN void insert(uint32_t id, float dist2, bool isLocal) {
        if (dist2 >= d3) return;
        if (dist2 < d2) {
            d3 = d2; id3 = id2; l3 = l2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1; l2 = l1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0; l1 = l0;
                    d0 = dist2; id0 = id; l0 = isLocal;
                } else {
                    d1 = dist2; id1 = id; l1 = isLocal;
                }
            } else {
                d2 = dist2; id2 = id; l2 = isLocal;
            }
        } else {
            d3 = dist2; id3 = id; l3 = isLocal;
        }
    }

    /* CAGRA diversity-preserving slot 0: prioritize the closest non-local opposing-surface hit
     * in slot 0 so 1-seed Graph-JFA propagates opposing-sheet contacts across tight creases,
     * while keeping the closest remaining candidate (e.g. a 1-ring crease) in slot 1 for EE scatter. */
    FCD_GPU_FN void promoteNonLocal() {
        if (id0 == FCD_INVALID_ID || !l0) return;
        if (id1 != FCD_INVALID_ID && !l1) {
            uint32_t ti = id1; float td = d1; bool tl = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        } else if (id2 != FCD_INVALID_ID && !l2) {
            uint32_t ti = id2; float td = d2; bool tl = l2;
            id2 = id1; d2 = d1; l2 = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        } else if (id3 != FCD_INVALID_ID && !l3) {
            uint32_t ti = id3; float td = d3; bool tl = l3;
            id3 = id2; d3 = d2; l3 = l2;
            id2 = id1; d2 = d1; l2 = l1;
            id1 = id0; d1 = d0; l1 = l0;
            id0 = ti;  d0 = td; l0 = tl;
        }
    }
};

/* ---------- Shared BVH8 Top-K Helper ---------- */

// Return the selected distance with its slot, preserving the existing tie order.
// This avoids a dynamic array read after the reduction in both GPU backends.
FCD_GPU_FN uint32_t fcd_bvh8_worst_idx_4(FCD_THREAD const float* d, FCD_THREAD float& worst) {
    const bool right0 = d[1] > d[0];
    const bool right1 = d[3] > d[2];
    const uint32_t w0 = right0 ? 1u : 0u;
    const uint32_t w1 = right1 ? 3u : 2u;
    const float v0 = right0 ? d[1] : d[0];
    const float v1 = right1 ? d[3] : d[2];
    const bool right = v1 > v0;
    worst = right ? v1 : v0;
    return right ? w1 : w0;
}

FCD_GPU_FN uint32_t fcd_bvh8_worst_idx_k(FCD_THREAD const float* d, uint32_t k, FCD_THREAD float& worst) {
    uint32_t w = 0u;
    worst = d[0];
#if defined(__CUDACC__)
    #pragma unroll
#endif
    for (uint32_t i = 1u; i < k; ++i) {
        if (d[i] > worst) { w = i; worst = d[i]; }
    }
    return w;
}

FCD_GPU_FN uint32_t fcd_bvh8_worst_idx_4(FCD_THREAD const float* d) {
    float worst;
    return fcd_bvh8_worst_idx_4(d, worst);
}

FCD_GPU_FN uint32_t fcd_bvh8_worst_idx_k(FCD_THREAD const float* d, uint32_t k) {
    float worst;
    return fcd_bvh8_worst_idx_k(d, k, worst);
}

#if defined(__METAL_VERSION__)
// Neighbors past slot 7 of a vertAdjFull row, whose last entry is `slot7`: 0x80000000 | offset of
// (count, rest of the ring). Same layout as fcdRingHas in cuda/src/fcd_internal.cuh.
inline bool fcd_ring_overflow_has(uint target, uint slot7, device const uint* table) {
    if (slot7 == FCD_INVALID_ID || (slot7 & 0x80000000u) == 0u) return false;
    device const uint* t = table + (slot7 & 0x7fffffffu);
    const uint n = t[0];
    for (uint k = 1u; k <= n; ++k) {
        if (t[k] == target) return true;
    }
    return false;
}
#endif

#endif /* FCD_GPU_COMMON_H */
