/* Shared conservative GPU CCD constants, uniform structs, and cancellation-free
 * IEEE-754 narrow-phase geometry/GJK helpers used identically by:
 *   - Apple Metal Shading Language 3.0+ (`MeshletCcd.metal`, `__METAL_VERSION__`)
 *   - NVIDIA CUDA C++17 (`cuda/src/meshlet_ccd.cu`, `__CUDACC__`)
 *   - Standard C++17 host unit tests
 *
 * All CUDA narrow-phase arithmetic uses explicit `_rn` IEEE-754 round-to-nearest
 * intrinsics so `--use_fast_math` on the translation unit never degrades CCD
 * conservative bounds. Metal compiles `MeshletCcd.metal` with `mathMode = .safe`.
 */

#ifndef FCD_CCD_COMMON_H
#define FCD_CCD_COMMON_H

#if !defined(__METAL_VERSION__) && !defined(FCD_CCD_COMMON_NO_STD_INCLUDES)
#include <cmath>
#include <cstdint>
#endif

#if defined(__METAL_VERSION__)
#define FCD_CCD_FN     inline
#define FCD_CCD_THREAD thread
typedef float3 FcdCcdV3;
typedef float2 FcdCcdV2;
typedef uint   FcdCcdU32;
#else
#if defined(__CUDACC__)
#define FCD_CCD_FN     __device__ __forceinline__
typedef float3 FcdCcdV3;
typedef float2 FcdCcdV2;
#else
#define FCD_CCD_FN     inline
struct FcdCcdV3 { float x, y, z; };
struct FcdCcdV2 { float x, y; };
#endif
#define FCD_CCD_THREAD
typedef uint32_t FcdCcdU32;
#endif

/* ---------- Shared CCD constants & uniform structs ---------- */

#define FCD_CCD_INVALID_ID    0xFFFFFFFFu
#define FCD_CCD_ADJ_PAIR_BIT  0x80000000u
#define FCD_CCD_PAIR_ID_MASK  0x7FFFFFFFu
#define FCD_CCD_CREASE_R      0.0024f
#define FCD_CCD_WITNESS_WAYS  8u

/* Production CCD modes (mirrors FcdCcdMode in include/fast_collision.h) */
#define FCD_CCD_KERNEL_MODE_ST_HULL   0u /* Full 2-level co-moving space-time hull mid-phase */
#define FCD_CCD_KERNEL_MODE_ROOT_GJK  1u /* Fast full-step [0, 1] co-moving GJK mid-phase */

struct MeshletCcdParams {
    FcdCcdU32 vertexCount;
    FcdCcdU32 faceCount;
    FcdCcdU32 edgeCount;
    FcdCcdU32 meshletCount;
    FcdCcdU32 maxActivePairs;
    FcdCcdU32 maxVtPairs;
    FcdCcdU32 maxEePairs;
    FcdCcdU32 mode;
    float     queryRadius;
    float     dtTol;
    FcdCcdU32 pad0;
    FcdCcdU32 pad1;
};

struct CcdActivePair {
    FcdCcdU32 mA;
    FcdCcdU32 mB_flags; /* bit 31 = topological seam/adjacent pair */
    float     wx, wy, wz;
    float     pad;
};

#if defined(__METAL_VERSION__) || defined(__cplusplus)
static_assert(sizeof(MeshletCcdParams) == 48, "MeshletCcdParams must be 48 bytes");
static_assert(sizeof(CcdActivePair) == 24, "CcdActivePair must be 24 bytes");
#endif

/* ---------- IEEE-754 safe vector & scalar primitives ---------- */

#if defined(__METAL_VERSION__)
FCD_CCD_FN FcdCcdV3 ccd_v3(float x, float y, float z) { return float3(x, y, z); }
FCD_CCD_FN FcdCcdV2 ccd_v2(float x, float y) { return float2(x, y); }
FCD_CCD_FN float    ccd_abs(float x) { return abs(x); }
FCD_CCD_FN float    ccd_min(float a, float b) { return min(a, b); }
FCD_CCD_FN float    ccd_max(float a, float b) { return max(a, b); }
FCD_CCD_FN float    ccd_clamp01(float x) { return saturate(x); }
FCD_CCD_FN float    ccd_add(float a, float b) { return a + b; }
FCD_CCD_FN float    ccd_sub(float a, float b) { return a - b; }
FCD_CCD_FN float    ccd_mul(float a, float b) { return a * b; }
FCD_CCD_FN float    ccd_div(float a, float b) { return a / b; }
FCD_CCD_FN float    ccd_sqrt(float x) { return sqrt(max(x, 0.0f)); }
FCD_CCD_FN float    ccd_inv_sqrt(float x) { return 1.0f / sqrt(x); }
FCD_CCD_FN FcdCcdV3 ccd_vadd(FcdCcdV3 a, FcdCcdV3 b) { return a + b; }
FCD_CCD_FN FcdCcdV3 ccd_vsub(FcdCcdV3 a, FcdCcdV3 b) { return a - b; }
FCD_CCD_FN FcdCcdV3 ccd_vneg(FcdCcdV3 a) { return -a; }
FCD_CCD_FN FcdCcdV3 ccd_vmul(FcdCcdV3 a, float s) { return a * s; }
FCD_CCD_FN FcdCcdV3 ccd_vabs(FcdCcdV3 a) { return abs(a); }
FCD_CCD_FN float    ccd_dot(FcdCcdV3 a, FcdCcdV3 b) { return dot(a, b); }
FCD_CCD_FN FcdCcdV3 ccd_cross(FcdCcdV3 a, FcdCcdV3 b) { return cross(a, b); }
FCD_CCD_FN FcdCcdV3 ccd_mix(FcdCcdV3 a, FcdCcdV3 b, float t) { return mix(a, b, t); }
#elif defined(__CUDACC__)
FCD_CCD_FN FcdCcdV3 ccd_v3(float x, float y, float z) { return make_float3(x, y, z); }
FCD_CCD_FN FcdCcdV2 ccd_v2(float x, float y) { return make_float2(x, y); }
FCD_CCD_FN float    ccd_abs(float x) { return fabsf(x); }
FCD_CCD_FN float    ccd_min(float a, float b) { return fminf(a, b); }
FCD_CCD_FN float    ccd_max(float a, float b) { return fmaxf(a, b); }
FCD_CCD_FN float    ccd_clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }
FCD_CCD_FN float    ccd_add(float a, float b) { return __fadd_rn(a, b); }
FCD_CCD_FN float    ccd_sub(float a, float b) { return __fsub_rn(a, b); }
FCD_CCD_FN float    ccd_mul(float a, float b) { return __fmul_rn(a, b); }
FCD_CCD_FN float    ccd_div(float a, float b) { return __fdiv_rn(a, b); }
FCD_CCD_FN float    ccd_sqrt(float x) { return __fsqrt_rn(fmaxf(x, 0.0f)); }
FCD_CCD_FN float    ccd_inv_sqrt(float x) { return __fdiv_rn(1.0f, __fsqrt_rn(x)); }
FCD_CCD_FN FcdCcdV3 ccd_vadd(FcdCcdV3 a, FcdCcdV3 b) {
    return make_float3(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z));
}
FCD_CCD_FN FcdCcdV3 ccd_vsub(FcdCcdV3 a, FcdCcdV3 b) {
    return make_float3(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y), __fsub_rn(a.z, b.z));
}
FCD_CCD_FN FcdCcdV3 ccd_vneg(FcdCcdV3 a) { return make_float3(-a.x, -a.y, -a.z); }
FCD_CCD_FN FcdCcdV3 ccd_vmul(FcdCcdV3 a, float s) {
    return make_float3(__fmul_rn(a.x, s), __fmul_rn(a.y, s), __fmul_rn(a.z, s));
}
FCD_CCD_FN FcdCcdV3 ccd_vabs(FcdCcdV3 a) { return make_float3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
FCD_CCD_FN float    ccd_dot(FcdCcdV3 a, FcdCcdV3 b) {
    return __fadd_rn(__fadd_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)), __fmul_rn(a.z, b.z));
}
FCD_CCD_FN FcdCcdV3 ccd_cross(FcdCcdV3 a, FcdCcdV3 b) {
    return make_float3(
        __fsub_rn(__fmul_rn(a.y, b.z), __fmul_rn(a.z, b.y)),
        __fsub_rn(__fmul_rn(a.z, b.x), __fmul_rn(a.x, b.z)),
        __fsub_rn(__fmul_rn(a.x, b.y), __fmul_rn(a.y, b.x))
    );
}
FCD_CCD_FN FcdCcdV3 ccd_mix(FcdCcdV3 a, FcdCcdV3 b, float t) {
    float omt = __fsub_rn(1.0f, t);
    return make_float3(
        __fadd_rn(__fmul_rn(a.x, omt), __fmul_rn(b.x, t)),
        __fadd_rn(__fmul_rn(a.y, omt), __fmul_rn(b.y, t)),
        __fadd_rn(__fmul_rn(a.z, omt), __fmul_rn(b.z, t))
    );
}
#else
FCD_CCD_FN FcdCcdV3 ccd_v3(float x, float y, float z) { return FcdCcdV3{x, y, z}; }
FCD_CCD_FN FcdCcdV2 ccd_v2(float x, float y) { return FcdCcdV2{x, y}; }
FCD_CCD_FN float    ccd_abs(float x) { return std::fabs(x); }
FCD_CCD_FN float    ccd_min(float a, float b) { return a < b ? a : b; }
FCD_CCD_FN float    ccd_max(float a, float b) { return a > b ? a : b; }
FCD_CCD_FN float    ccd_clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
FCD_CCD_FN float    ccd_add(float a, float b) { return a + b; }
FCD_CCD_FN float    ccd_sub(float a, float b) { return a - b; }
FCD_CCD_FN float    ccd_mul(float a, float b) { return a * b; }
FCD_CCD_FN float    ccd_div(float a, float b) { return a / b; }
FCD_CCD_FN float    ccd_sqrt(float x) { return std::sqrt(x > 0.0f ? x : 0.0f); }
FCD_CCD_FN float    ccd_inv_sqrt(float x) { return 1.0f / std::sqrt(x); }
FCD_CCD_FN FcdCcdV3 ccd_vadd(FcdCcdV3 a, FcdCcdV3 b) { return FcdCcdV3{a.x + b.x, a.y + b.y, a.z + b.z}; }
FCD_CCD_FN FcdCcdV3 ccd_vsub(FcdCcdV3 a, FcdCcdV3 b) { return FcdCcdV3{a.x - b.x, a.y - b.y, a.z - b.z}; }
FCD_CCD_FN FcdCcdV3 ccd_vneg(FcdCcdV3 a) { return FcdCcdV3{-a.x, -a.y, -a.z}; }
FCD_CCD_FN FcdCcdV3 ccd_vmul(FcdCcdV3 a, float s) { return FcdCcdV3{a.x * s, a.y * s, a.z * s}; }
FCD_CCD_FN FcdCcdV3 ccd_vabs(FcdCcdV3 a) { return FcdCcdV3{std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)}; }
FCD_CCD_FN float    ccd_dot(FcdCcdV3 a, FcdCcdV3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FCD_CCD_FN FcdCcdV3 ccd_cross(FcdCcdV3 a, FcdCcdV3 b) {
    return FcdCcdV3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
FCD_CCD_FN FcdCcdV3 ccd_mix(FcdCcdV3 a, FcdCcdV3 b, float t) {
    float omt = 1.0f - t;
    return FcdCcdV3{a.x * omt + b.x * t, a.y * omt + b.y * t, a.z * omt + b.z * t};
}
#endif

FCD_CCD_FN float ccdMaxAbs3(FcdCcdV3 v) {
    FcdCcdV3 a = ccd_vabs(v);
    return ccd_max(a.x, ccd_max(a.y, a.z));
}

FCD_CCD_FN FcdCcdV3 ccdInterpRel(FcdCcdV3 d0, FcdCcdV3 d1, float t) {
    return (t <= 0.0f) ? d0 : ((t >= 1.0f) ? d1 : ccd_mix(d0, d1, t));
}

/* ---------- Cancellation-free, scale-invariant distance primitives ---------- */

FCD_CCD_FN float ccdPointSegDistSq(FcdCcdV3 p, FcdCcdV3 a, FcdCcdV3 b) {
    FcdCcdV3 e = ccd_vsub(b, a);
    FcdCcdV3 ap = ccd_vsub(p, a);
    float m = ccdMaxAbs3(e);
    if (m <= 0.0f) return ccd_dot(ap, ap);
    float invM = ccd_div(1.0f, m);
    FcdCcdV3 es = ccd_vmul(e, invM);
    float el2 = ccd_dot(es, es);
    float t = (el2 > 0.0f) ? ccd_clamp01(ccd_div(ccd_dot(ccd_vmul(ap, invM), es), el2)) : 0.0f;
    FcdCcdV3 d = ccd_vsub(ap, ccd_vmul(e, t));
    return ccd_dot(d, d);
}

FCD_CCD_FN float ccdPointTriDistSq(FcdCcdV3 p, FcdCcdV3 a, FcdCcdV3 b, FcdCcdV3 c) {
    float best = ccd_min(ccdPointSegDistSq(p, a, b),
                         ccd_min(ccdPointSegDistSq(p, b, c), ccdPointSegDistSq(p, c, a)));

    FcdCcdV3 e0 = ccd_vsub(b, a), e1 = ccd_vsub(c, b), e2 = ccd_vsub(a, c);
    float mMax = ccd_max(ccdMaxAbs3(e0), ccd_max(ccdMaxAbs3(e1), ccdMaxAbs3(e2)));
    if (mMax <= 0.0f) return best;

    float invS = ccd_div(1.0f, mMax);
    FcdCcdV3 s0 = ccd_vmul(e0, invS), s1 = ccd_vmul(e1, invS), s2 = ccd_vmul(e2, invS);
    float l0 = ccd_dot(s0, s0), l1 = ccd_dot(s1, s1), l2 = ccd_dot(s2, s2);

    /* Cyclic-symmetric normal from the two shortest edges eliminates sliver cancellation. */
    FcdCcdV3 n = (l0 >= l1 && l0 >= l2) ? ccd_cross(s1, s2)
               : ((l1 >= l2) ? ccd_cross(s2, s0) : ccd_cross(s0, s1));
    float nl2 = ccd_dot(n, n);
    if (nl2 > 0.0f) {
        FcdCcdV3 ap = ccd_vsub(p, a), bp = ccd_vsub(p, b), cp = ccd_vsub(p, c);
        FcdCcdV3 aps = ccd_vmul(ap, invS), bps = ccd_vmul(bp, invS), cps = ccd_vmul(cp, invS);
        float da2 = ccd_dot(aps, aps), db2 = ccd_dot(bps, bps), dc2 = ccd_dot(cps, cps);
        FcdCcdV3 q0 = (da2 <= db2) ? aps : bps;
        FcdCcdV3 q1 = (db2 <= dc2) ? bps : cps;
        FcdCcdV3 q2 = (dc2 <= da2) ? cps : aps;
        float w2 = ccd_dot(n, ccd_cross(s0, q0));
        float w0 = ccd_dot(n, ccd_cross(s1, q1));
        float w1 = ccd_dot(n, ccd_cross(s2, q2));
        if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f && ccd_add(ccd_add(w0, w1), w2) > 0.5f * nl2) {
            FcdCcdV3 qp = (da2 <= db2 && da2 <= dc2) ? ap : ((db2 <= dc2) ? bp : cp);
            float dn = ccd_mul(ccd_dot(qp, n), ccd_inv_sqrt(nl2));
            best = ccd_min(best, ccd_mul(dn, dn));
        }
    }
    return best;
}

FCD_CCD_FN float ccdSegSegDistSq(FcdCcdV3 p1, FcdCcdV3 q1, FcdCcdV3 p2, FcdCcdV3 q2) {
    float best = ccd_min(
        ccd_min(ccdPointSegDistSq(p1, p2, q2), ccdPointSegDistSq(q1, p2, q2)),
        ccd_min(ccdPointSegDistSq(p2, p1, q1), ccdPointSegDistSq(q2, p1, q1))
    );

    FcdCcdV3 d1 = ccd_vsub(q1, p1), d2 = ccd_vsub(q2, p2);
    float m1 = ccdMaxAbs3(d1), m2 = ccdMaxAbs3(d2);
    if (m1 <= 0.0f || m2 <= 0.0f) return best;

    float invM1 = ccd_div(1.0f, m1), invM2 = ccd_div(1.0f, m2);
    FcdCcdV3 s1 = ccd_vmul(d1, invM1), s2 = ccd_vmul(d2, invM2);
    FcdCcdV3 n = ccd_cross(s1, s2);
    float nl2 = ccd_dot(n, n);
    if (nl2 > 0.0f) {
        FcdCcdV3 w12 = ccd_vsub(p2, p1);
        float s = ccd_clamp01(ccd_div(ccd_dot(ccd_cross(ccd_vmul(w12, invM1), s2), n), nl2));
        float t = ccd_clamp01(ccd_div(ccd_dot(ccd_cross(ccd_vmul(w12, invM2), s1), n), nl2));
        FcdCcdV3 diff = ccd_vadd(ccd_vsub(p1, p2), ccd_vsub(ccd_vmul(d1, s), ccd_vmul(d2, t)));
        best = ccd_min(best, ccd_dot(diff, diff));
    }
    return best;
}

/* ---------- 3D Simplex closest-point solver (GJK core) ---------- */

FCD_CCD_FN FcdCcdV3 ccdSimplexClosestTri(FCD_CCD_THREAD FcdCcdV3* s, FCD_CCD_THREAD FcdCcdU32& sz) {
    FcdCcdV3 a = s[2], b = s[1], c = s[0];
    FcdCcdV3 pts3[3] = {a, b, c};

    FcdCcdV3 bestPt = a;
    float bestD2 = ccd_dot(a, a);
    FcdCcdU32 bestMode = 0u;
    for (FcdCcdU32 v = 1u; v < 3u; ++v) {
        float d2 = ccd_dot(pts3[v], pts3[v]);
        if (d2 < bestD2) { bestD2 = d2; bestPt = pts3[v]; bestMode = v; }
    }
    for (FcdCcdU32 e = 0u; e < 3u; ++e) {
        FcdCcdV3 pA = pts3[e], pB = pts3[(e + 1u) % 3u];
        FcdCcdV3 seg = ccd_vsub(pB, pA);
        float m = ccdMaxAbs3(seg);
        if (m > 0.0f) {
            float invM = ccd_div(1.0f, m);
            FcdCcdV3 ss = ccd_vmul(seg, invM);
            float sl2 = ccd_dot(ss, ss);
            float t = (sl2 > 0.0f) ? ccd_div(ccd_dot(ccd_vmul(ccd_vneg(pA), invM), ss), sl2) : 0.0f;
            if (t > 0.0f && t < 1.0f) {
                FcdCcdV3 q = ccd_vadd(pA, ccd_vmul(seg, t));
                float d2 = ccd_dot(q, q);
                if (d2 < bestD2) { bestD2 = d2; bestPt = q; bestMode = 3u + e; }
            }
        }
    }

    FcdCcdV3 e0 = ccd_vsub(b, a), e1 = ccd_vsub(c, b), e2 = ccd_vsub(a, c);
    float mMax = ccd_max(ccdMaxAbs3(e0), ccd_max(ccdMaxAbs3(e1), ccdMaxAbs3(e2)));
    if (mMax > 0.0f) {
        float invS = ccd_div(1.0f, mMax);
        FcdCcdV3 s0 = ccd_vmul(e0, invS), s1 = ccd_vmul(e1, invS), s2 = ccd_vmul(e2, invS);
        float l0 = ccd_dot(s0, s0), l1 = ccd_dot(s1, s1), l2 = ccd_dot(s2, s2);
        FcdCcdV3 n = (l0 >= l1 && l0 >= l2) ? ccd_cross(s1, s2)
                   : ((l1 >= l2) ? ccd_cross(s2, s0) : ccd_cross(s0, s1));
        float nl2 = ccd_dot(n, n);
        if (nl2 > 0.0f) {
            FcdCcdV3 aps = ccd_vmul(ccd_vneg(a), invS);
            FcdCcdV3 bps = ccd_vmul(ccd_vneg(b), invS);
            FcdCcdV3 cps = ccd_vmul(ccd_vneg(c), invS);
            float da2 = ccd_dot(aps, aps), db2 = ccd_dot(bps, bps), dc2 = ccd_dot(cps, cps);
            float w2 = ccd_dot(n, ccd_cross(s0, (da2 <= db2) ? aps : bps));
            float w0 = ccd_dot(n, ccd_cross(s1, (db2 <= dc2) ? bps : cps));
            float w1 = ccd_dot(n, ccd_cross(s2, (dc2 <= da2) ? cps : aps));
            if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f && ccd_add(ccd_add(w0, w1), w2) > 0.5f * nl2) {
                FcdCcdV3 qv = (da2 <= db2 && da2 <= dc2) ? a : ((db2 <= dc2) ? b : c);
                FcdCcdV3 proj = ccd_vmul(n, ccd_div(ccd_dot(qv, n), nl2));
                if (ccd_dot(proj, proj) < bestD2) {
                    sz = 3u;
                    return proj;
                }
            }
        }
    }

    if (bestMode < 3u) {
        sz = 1u;
        s[0] = pts3[bestMode];
    } else {
        FcdCcdU32 e = bestMode - 3u;
        sz = 2u;
        s[0] = pts3[(e + 1u) % 3u];
        s[1] = pts3[e];
    }
    return bestPt;
}

FCD_CCD_FN FcdCcdV3 ccdSimplexClosestToOrigin(FCD_CCD_THREAD FcdCcdV3* s, FCD_CCD_THREAD FcdCcdU32& sz) {
    if (sz == 1u) return s[0];
    if (sz == 2u) {
        FcdCcdV3 a = s[1], b = s[0], ab = ccd_vsub(b, a);
        float m = ccdMaxAbs3(ab);
        if (m <= 0.0f) { sz = 1u; s[0] = a; return a; }
        float invM = ccd_div(1.0f, m);
        FcdCcdV3 abs_s = ccd_vmul(ab, invM);
        float denom = ccd_dot(abs_s, abs_s);
        if (denom <= 0.0f) { sz = 1u; s[0] = a; return a; }
        float t = ccd_div(ccd_dot(ccd_vmul(ccd_vneg(a), invM), abs_s), denom);
        if (t <= 0.0f) { sz = 1u; s[0] = a; return a; }
        if (t >= 1.0f) { sz = 1u; s[0] = b; return b; }
        return ccd_vadd(a, ccd_vmul(ab, t));
    }
    if (sz == 3u) return ccdSimplexClosestTri(s, sz);

    FcdCcdV3 p0 = s[0], p1 = s[1], p2 = s[2], p3 = s[3];
    FcdCcdV3 fa[4] = {p3, p3, p3, p2};
    FcdCcdV3 fb[4] = {p2, p1, p0, p1};
    FcdCcdV3 fc[4] = {p1, p0, p2, p0};
    FcdCcdV3 fo[4] = {p0, p2, p1, p3};

    float bestD2 = 1.0e30f;
    FcdCcdV3 bestPt = ccd_v3(0.0f, 0.0f, 0.0f);
    FcdCcdV3 bestS[3];
    FcdCcdU32 bestSz = 4u;
    bool outsideAny = false;

    for (FcdCcdU32 f = 0u; f < 4u; ++f) {
        FcdCcdV3 e0 = ccd_vsub(fb[f], fa[f]), e1 = ccd_vsub(fc[f], fb[f]), e2 = ccd_vsub(fa[f], fc[f]);
        float mMax = ccd_max(ccdMaxAbs3(e0), ccd_max(ccdMaxAbs3(e1), ccdMaxAbs3(e2)));
        FcdCcdV3 n = ccd_v3(0.0f, 0.0f, 0.0f);
        if (mMax > 0.0f) {
            float invS = ccd_div(1.0f, mMax);
            FcdCcdV3 s0 = ccd_vmul(e0, invS), s1 = ccd_vmul(e1, invS), s2 = ccd_vmul(e2, invS);
            float l0 = ccd_dot(s0, s0), l1 = ccd_dot(s1, s1), l2 = ccd_dot(s2, s2);
            n = (l0 >= l1 && l0 >= l2) ? ccd_cross(s1, s2)
              : ((l1 >= l2) ? ccd_cross(s2, s0) : ccd_cross(s0, s1));
        }
        float oppSide = ccd_dot(ccd_vsub(fo[f], fa[f]), n);
        float origSide = ccd_dot(ccd_vneg(fa[f]), n);
        if (ccd_dot(n, n) <= 0.0f || ccd_abs(oppSide) <= 0.0f || (ccd_mul(origSide, oppSide) < 0.0f)) {
            outsideAny = true;
            FcdCcdV3 sub[3] = {fc[f], fb[f], fa[f]};
            FcdCcdU32 subSz = 3u;
            FcdCcdV3 cp = ccdSimplexClosestTri(sub, subSz);
            float d2_val = ccd_dot(cp, cp);
            if (d2_val < bestD2) {
                bestD2 = d2_val; bestPt = cp; bestSz = subSz;
                for (FcdCcdU32 k = 0u; k < subSz; ++k) bestS[k] = sub[k];
            }
        }
    }
    if (!outsideAny) return ccd_v3(0.0f, 0.0f, 0.0f);
    sz = bestSz;
    for (FcdCcdU32 k = 0u; k < bestSz; ++k) s[k] = bestS[k];
    return bestPt;
}

/* ---------- Conservative Higham-bounded GJK separation (6-pt VT / 8-pt EE) ---------- */

FCD_CCD_FN bool ccdGjkSep6(
    FCD_CCD_THREAD const FcdCcdV3* pts,
    FCD_CCD_THREAD const FcdCcdV3* errMag,
    float effR, float primSpan,
    FcdCcdV3 wIn, FCD_CCD_THREAD FcdCcdV3& wOut
) {
    float rBase = effR * 1.0000004f;
    {
        FcdCcdV3 aw = ccd_vabs(wIn);
        bool sepP = true, sepN = true;
        for (FcdCcdU32 k = 0u; k < 6u; ++k) {
            float dw = ccd_dot(wIn, pts[k]);
            float tol = ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(aw, errMag[k])));
            if (dw >= -tol) sepP = false;
            if (-dw >= -tol) sepN = false;
        }
        if (sepP) { wOut = wIn; return true; }
        if (sepN) { wOut = ccd_vneg(wIn); return true; }
    }
    FcdCcdV3 simplex[4] = {pts[0], pts[0], pts[0], pts[0]};
    FcdCcdU32 sz = 1u;
    float dupTol2 = 1.0e-14f * ccd_max(primSpan * primSpan, 1.0e-24f);
    for (FcdCcdU32 it = 0u; it < 12u; ++it) {
        FcdCcdV3 v = ccdSimplexClosestToOrigin(simplex, sz);
        float vl2 = ccd_dot(v, v);
        if (vl2 <= effR * effR) return false;
        FcdCcdV3 dir = ccd_vmul(ccd_vneg(v), ccd_inv_sqrt(vl2));
        FcdCcdV3 ad = ccd_vabs(dir);
        FcdCcdU32 bi = 0u;
        float mp = ccd_dot(dir, pts[0]);
        bool allSep = (mp < -ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(ad, errMag[0]))));
        for (FcdCcdU32 k = 1u; k < 6u; ++k) {
            float pr = ccd_dot(dir, pts[k]);
            if (pr >= -ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(ad, errMag[k])))) allSep = false;
            if (pr > mp) { mp = pr; bi = k; }
        }
        if (allSep) { wOut = dir; return true; }
        if (ccd_sub(mp, ccd_dot(dir, v)) <= 1.0e-6f * ccd_max(primSpan, ccd_sqrt(vl2))) return false;
        bool dup = false;
        for (FcdCcdU32 i = 0u; i < sz; ++i) {
            FcdCcdV3 diff = ccd_vsub(simplex[i], pts[bi]);
            if (ccd_dot(diff, diff) <= dupTol2) { dup = true; break; }
        }
        if (dup || sz >= 4u) return false;
        simplex[sz++] = pts[bi];
    }
    return false;
}

FCD_CCD_FN bool ccdGjkSep8(
    FCD_CCD_THREAD const FcdCcdV3* pts,
    FCD_CCD_THREAD const FcdCcdV3* errMag,
    float effR, float primSpan,
    FcdCcdV3 wIn, FCD_CCD_THREAD FcdCcdV3& wOut
) {
    float rBase = effR * 1.0000004f;
    {
        FcdCcdV3 aw = ccd_vabs(wIn);
        bool sepP = true, sepN = true;
        for (FcdCcdU32 k = 0u; k < 8u; ++k) {
            float dw = ccd_dot(wIn, pts[k]);
            float tol = ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(aw, errMag[k])));
            if (dw >= -tol) sepP = false;
            if (-dw >= -tol) sepN = false;
        }
        if (sepP) { wOut = wIn; return true; }
        if (sepN) { wOut = ccd_vneg(wIn); return true; }
    }
    FcdCcdV3 simplex[4] = {pts[0], pts[0], pts[0], pts[0]};
    FcdCcdU32 sz = 1u;
    float dupTol2 = 1.0e-14f * ccd_max(primSpan * primSpan, 1.0e-24f);
    for (FcdCcdU32 it = 0u; it < 14u; ++it) {
        FcdCcdV3 v = ccdSimplexClosestToOrigin(simplex, sz);
        float vl2 = ccd_dot(v, v);
        if (vl2 <= effR * effR) return false;
        FcdCcdV3 dir = ccd_vmul(ccd_vneg(v), ccd_inv_sqrt(vl2));
        FcdCcdV3 ad = ccd_vabs(dir);
        FcdCcdU32 bi = 0u;
        float mp = ccd_dot(dir, pts[0]);
        bool allSep = (mp < -ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(ad, errMag[0]))));
        for (FcdCcdU32 k = 1u; k < 8u; ++k) {
            float pr = ccd_dot(dir, pts[k]);
            if (pr >= -ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(ad, errMag[k])))) allSep = false;
            if (pr > mp) { mp = pr; bi = k; }
        }
        if (allSep) { wOut = dir; return true; }
        if (ccd_sub(mp, ccd_dot(dir, v)) <= 1.0e-6f * ccd_max(primSpan, ccd_sqrt(vl2))) return false;
        bool dup = false;
        for (FcdCcdU32 i = 0u; i < sz; ++i) {
            FcdCcdV3 diff = ccd_vsub(simplex[i], pts[bi]);
            if (ccd_dot(diff, diff) <= dupTol2) { dup = true; break; }
        }
        if (dup || sz >= 4u) return false;
        simplex[sz++] = pts[bi];
    }
    return false;
}

/* ---------- Conservative hybrid VT / EE narrow-phase ---------- */

FCD_CCD_FN bool ccdPrimVtHit(
    FcdCcdV3 v0, FcdCcdV3 v1,
    FcdCcdV3 f0_0, FcdCcdV3 f1_0, FcdCcdV3 f2_0,
    FcdCcdV3 f0_1, FcdCcdV3 f1_1, FcdCcdV3 f2_1,
    float effR, float dtTol, FcdCcdV3 hintW
) {
    float span0 = ccd_max(ccdMaxAbs3(ccd_vsub(f1_0, f0_0)),
                          ccd_max(ccdMaxAbs3(ccd_vsub(f2_0, f0_0)), ccdMaxAbs3(ccd_vsub(f2_0, f1_0))));
    float span1 = ccd_max(ccdMaxAbs3(ccd_vsub(f1_1, f0_1)),
                          ccd_max(ccdMaxAbs3(ccd_vsub(f2_1, f0_1)), ccdMaxAbs3(ccd_vsub(f2_1, f1_1))));
    float primSpan = ccd_max(ccd_max(span0, span1), effR);
    float coordScale = ccd_max(
        ccd_max(ccd_max(ccdMaxAbs3(v0), ccdMaxAbs3(v1)), ccd_max(ccdMaxAbs3(f0_0), ccdMaxAbs3(f0_1))),
        ccd_max(ccd_max(ccdMaxAbs3(f1_0), ccdMaxAbs3(f1_1)), ccd_max(ccdMaxAbs3(f2_0), ccdMaxAbs3(f2_1)))
    );
    float rHit = (effR > 0.0f) ? ccd_add(effR, ccd_mul(3.5e-7f, primSpan)) : 0.0f;
    float rHit2 = ccd_mul(rHit, rHit);
    float distErr = ccd_mul(8.0e-7f, ccd_max(coordScale, primSpan));
    float rCull = ccd_add(rHit, distErr);

    float d0Sq = ccdPointTriDistSq(v0, f0_0, f1_0, f2_0);
    if (d0Sq <= rHit2) return true;

    FcdCcdV3 d0_0 = ccd_vsub(v0, f0_0), d1_0 = ccd_vsub(v0, f1_0), d2_0 = ccd_vsub(v0, f2_0);
    FcdCcdV3 d0_1 = ccd_vsub(v1, f0_1), d1_1 = ccd_vsub(v1, f1_1), d2_1 = ccd_vsub(v1, f2_1);
    FcdCcdV3 dd0 = ccd_vsub(d0_1, d0_0), dd1 = ccd_vsub(d1_1, d1_0), dd2 = ccd_vsub(d2_1, d2_0);
    float L = ccd_max(ccd_sqrt(ccd_dot(dd0, dd0)),
                      ccd_max(ccd_sqrt(ccd_dot(dd1, dd1)), ccd_sqrt(ccd_dot(dd2, dd2))));

    FcdCcdV3 f0m = ccd_vmul(ccd_vadd(f0_0, f0_1), 0.5f);
    FcdCcdV3 f1m = ccd_vmul(ccd_vadd(f1_0, f1_1), 0.5f);
    FcdCcdV3 f2m = ccd_vmul(ccd_vadd(f2_0, f2_1), 0.5f);
    FcdCcdV3 em0 = ccd_vsub(f1m, f0m), em1 = ccd_vsub(f2m, f1m), em2 = ccd_vsub(f0m, f2m);
    float emMax = ccd_max(ccdMaxAbs3(em0), ccd_max(ccdMaxAbs3(em1), ccdMaxAbs3(em2)));
    FcdCcdV3 natW = hintW;
    if (emMax > 0.0f) {
        float invEm = ccd_div(1.0f, emMax);
        FcdCcdV3 s0 = ccd_vmul(em0, invEm), s1 = ccd_vmul(em1, invEm), s2 = ccd_vmul(em2, invEm);
        float l0 = ccd_dot(s0, s0), l1 = ccd_dot(s1, s1), l2 = ccd_dot(s2, s2);
        FcdCcdV3 tn = (l0 >= l1 && l0 >= l2) ? ccd_cross(s1, s2)
                    : ((l1 >= l2) ? ccd_cross(s2, s0) : ccd_cross(s0, s1));
        float tnl2 = ccd_dot(tn, tn);
        if (tnl2 > 0.0f) natW = ccd_vmul(tn, ccd_inv_sqrt(tnl2));
    }
    if (ccd_dot(natW, natW) < 0.5f) natW = ccd_v3(0.0f, 1.0f, 0.0f);

    if (L <= 0.0f) {
        if (effR > 0.0f) return false;
        FcdCcdV3 pts[6] = {d0_0, d1_0, d2_0, d0_0, d1_0, d2_0};
        FcdCcdV3 err[6] = {ccd_vabs(d0_0), ccd_vabs(d1_0), ccd_vabs(d2_0),
                           ccd_vabs(d0_0), ccd_vabs(d1_0), ccd_vabs(d2_0)};
        FcdCcdV3 wTmp = natW;
        return !ccdGjkSep6(pts, err, 0.0f, primSpan, natW, wTmp);
    }

    float d0 = ccd_sqrt(d0Sq);
    float lSafe = L * 1.00001f;
    if (ccd_sub(d0, rCull) > lSafe) return false;
    if (ccdPointTriDistSq(v1, f0_1, f1_1, f2_1) <= rHit2) return true;
    float dm0 = ccd_sqrt(ccdPointTriDistSq(ccd_vmul(ccd_vadd(v0, v1), 0.5f), f0m, f1m, f2m));
    if (dm0 <= rHit) return true;
    if (ccd_sub(dm0, 0.5f * lSafe) > rCull) return false;

    float rBase = effR * 1.0000004f;
    float hLen2 = ccd_dot(hintW, hintW);
    FcdCcdV3 unitH = (hLen2 > 0.25f) ? ccd_vmul(hintW, ccd_inv_sqrt(hLen2)) : natW;
    {
        FcdCcdV3 rootPts[6] = {d0_0, d1_0, d2_0, d0_1, d1_1, d2_1};
        FcdCcdV3 aw = ccd_vabs(natW), ah = ccd_vabs(unitH);
        bool sepP = true, sepN = true, sepHP = true, sepHN = true;
        for (FcdCcdU32 k = 0u; k < 6u; ++k) {
            FcdCcdV3 ap = ccd_vabs(rootPts[k]);
            float tolW = ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(aw, ap)));
            float tolH = ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(ah, ap)));
            float dw = ccd_dot(natW, rootPts[k]), dh = ccd_dot(unitH, rootPts[k]);
            if (dw >= -tolW) sepP = false;
            if (-dw >= -tolW) sepN = false;
            if (dh >= -tolH) sepHP = false;
            if (-dh >= -tolH) sepHN = false;
        }
        if (sepP || sepN || sepHP || sepHN) return false;
    }

    float tCur = ccd_max(0.0f, ccd_sub(0.999f * ccd_div(ccd_max(0.0f, ccd_sub(d0, rCull)), lSafe), 1.0e-5f));
    for (FcdCcdU32 caStep = 0u; caStep < 3u && tCur < 1.0f; ++caStep) {
        float d = ccd_sqrt(ccdPointTriDistSq(
            ccd_mix(v0, v1, tCur), ccd_mix(f0_0, f0_1, tCur),
            ccd_mix(f1_0, f1_1, tCur), ccd_mix(f2_0, f2_1, tCur)));
        if (d <= rHit) return true;
        float rawSdt = 0.999f * ccd_div(ccd_max(0.0f, ccd_sub(d, rCull)), lSafe);
        if (rawSdt >= ccd_sub(1.0f, tCur)) return false;
        float sdt = ccd_sub(rawSdt, 1.0e-5f);
        if (sdt <= 0.0f) break;
        tCur = ccd_add(tCur, sdt);
    }

    FcdCcdV3 ad0 = ccd_vabs(dd0), ad1 = ccd_vabs(dd1), ad2 = ccd_vabs(dd2);
    float leafDistTol = ccd_max(2.5e-7f * primSpan, 1.0e-5f * effR);
    float leafDt = ccd_min(dtTol, 1.0e-6f);

    FcdCcdV2 stk[32];
    FcdCcdV3 wStk[32];
    FcdCcdU32 sp = 0u;
    stk[sp] = ccd_v2(tCur, 1.0f); wStk[sp++] = natW;
    while (sp > 0u) {
        --sp;
        float ta = stk[sp].x, tb = stk[sp].y;
        float tm = 0.5f * ccd_add(ta, tb);
        float dm = ccd_sqrt(ccdPointTriDistSq(
            ccd_mix(v0, v1, tm), ccd_mix(f0_0, f0_1, tm),
            ccd_mix(f1_0, f1_1, tm), ccd_mix(f2_0, f2_1, tm)));
        if (dm <= rHit) return true;
        if (ccd_sub(dm, 0.5f * lSafe * ccd_sub(tb, ta)) > rCull) continue;

        bool intA = (ta > 0.0f && ta < 1.0f);
        bool intB = (tb > 0.0f && tb < 1.0f);
        FcdCcdV3 pts[6] = {
            ccdInterpRel(d0_0, d0_1, ta), ccdInterpRel(d1_0, d1_1, ta), ccdInterpRel(d2_0, d2_1, ta),
            ccdInterpRel(d0_0, d0_1, tb), ccdInterpRel(d1_0, d1_1, tb), ccdInterpRel(d2_0, d2_1, tb)
        };
        FcdCcdV3 errMag[6] = {
            intA ? ccd_vadd(ccd_vabs(pts[0]), ad0) : ccd_vabs(pts[0]),
            intA ? ccd_vadd(ccd_vabs(pts[1]), ad1) : ccd_vabs(pts[1]),
            intA ? ccd_vadd(ccd_vabs(pts[2]), ad2) : ccd_vabs(pts[2]),
            intB ? ccd_vadd(ccd_vabs(pts[3]), ad0) : ccd_vabs(pts[3]),
            intB ? ccd_vadd(ccd_vabs(pts[4]), ad1) : ccd_vabs(pts[4]),
            intB ? ccd_vadd(ccd_vabs(pts[5]), ad2) : ccd_vabs(pts[5])
        };
        FcdCcdV3 wOut = wStk[sp];
        if (ccdGjkSep6(pts, errMag, effR, primSpan, wStk[sp], wOut)) continue;
        if (0.5f * L * ccd_sub(tb, ta) <= leafDistTol || ccd_sub(tb, ta) <= leafDt || tm <= ta || tm >= tb || sp >= 30u) return true;
        stk[sp] = ccd_v2(tm, tb); wStk[sp++] = wOut;
        stk[sp] = ccd_v2(ta, tm); wStk[sp++] = wOut;
    }
    return false;
}

FCD_CCD_FN bool ccdPrimEeHit(
    FcdCcdV3 a0_0, FcdCcdV3 a1_0, FcdCcdV3 a0_1, FcdCcdV3 a1_1,
    FcdCcdV3 b0_0, FcdCcdV3 b1_0, FcdCcdV3 b0_1, FcdCcdV3 b1_1,
    float effR, float dtTol, FcdCcdV3 hintW
) {
    float span0 = ccd_max(ccdMaxAbs3(ccd_vsub(a1_0, a0_0)), ccdMaxAbs3(ccd_vsub(b1_0, b0_0)));
    float span1 = ccd_max(ccdMaxAbs3(ccd_vsub(a1_1, a0_1)), ccdMaxAbs3(ccd_vsub(b1_1, b0_1)));
    float primSpan = ccd_max(ccd_max(span0, span1), effR);
    float coordScale = ccd_max(
        ccd_max(ccd_max(ccdMaxAbs3(a0_0), ccdMaxAbs3(a1_0)), ccd_max(ccdMaxAbs3(a0_1), ccdMaxAbs3(a1_1))),
        ccd_max(ccd_max(ccdMaxAbs3(b0_0), ccdMaxAbs3(b1_0)), ccd_max(ccdMaxAbs3(b0_1), ccdMaxAbs3(b1_1)))
    );
    float rHit = (effR > 0.0f) ? ccd_add(effR, ccd_mul(3.5e-7f, primSpan)) : 0.0f;
    float rHit2 = ccd_mul(rHit, rHit);
    float distErr = ccd_mul(8.0e-7f, ccd_max(coordScale, primSpan));
    float rCull = ccd_add(rHit, distErr);

    float d0Sq = ccdSegSegDistSq(a0_0, a1_0, b0_0, b1_0);
    if (d0Sq <= rHit2) return true;

    FcdCcdV3 d00_0 = ccd_vsub(a0_0, b0_0), d01_0 = ccd_vsub(a0_0, b1_0), d10_0 = ccd_vsub(a1_0, b0_0), d11_0 = ccd_vsub(a1_0, b1_0);
    FcdCcdV3 d00_1 = ccd_vsub(a0_1, b0_1), d01_1 = ccd_vsub(a0_1, b1_1), d10_1 = ccd_vsub(a1_1, b0_1), d11_1 = ccd_vsub(a1_1, b1_1);
    FcdCcdV3 dd00 = ccd_vsub(d00_1, d00_0), dd01 = ccd_vsub(d01_1, d01_0), dd10 = ccd_vsub(d10_1, d10_0), dd11 = ccd_vsub(d11_1, d11_0);
    float L = ccd_max(ccd_max(ccd_sqrt(ccd_dot(dd00, dd00)), ccd_sqrt(ccd_dot(dd01, dd01))),
                      ccd_max(ccd_sqrt(ccd_dot(dd10, dd10)), ccd_sqrt(ccd_dot(dd11, dd11))));

    FcdCcdV3 emA = ccd_vmul(ccd_vadd(ccd_vsub(a1_0, a0_0), ccd_vsub(a1_1, a0_1)), 0.5f);
    FcdCcdV3 emB = ccd_vmul(ccd_vadd(ccd_vsub(b1_0, b0_0), ccd_vsub(b1_1, b0_1)), 0.5f);
    float mA = ccdMaxAbs3(emA), mB = ccdMaxAbs3(emB);
    FcdCcdV3 natW = hintW;
    if (mA > 0.0f && mB > 0.0f) {
        FcdCcdV3 cn = ccd_cross(ccd_vmul(emA, ccd_div(1.0f, mA)), ccd_vmul(emB, ccd_div(1.0f, mB)));
        float cnl2 = ccd_dot(cn, cn);
        if (cnl2 > 0.0f) natW = ccd_vmul(cn, ccd_inv_sqrt(cnl2));
    }
    if (ccd_dot(natW, natW) < 0.5f) natW = ccd_v3(0.0f, 1.0f, 0.0f);

    if (L <= 0.0f) {
        if (effR > 0.0f) return false;
        FcdCcdV3 pts[8] = {d00_0, d01_0, d10_0, d11_0, d00_0, d01_0, d10_0, d11_0};
        FcdCcdV3 err[8] = {
            ccd_vabs(d00_0), ccd_vabs(d01_0), ccd_vabs(d10_0), ccd_vabs(d11_0),
            ccd_vabs(d00_0), ccd_vabs(d01_0), ccd_vabs(d10_0), ccd_vabs(d11_0)
        };
        FcdCcdV3 wTmp = natW;
        return !ccdGjkSep8(pts, err, 0.0f, primSpan, natW, wTmp);
    }

    float d0 = ccd_sqrt(d0Sq);
    float lSafe = L * 1.00001f;
    if (ccd_sub(d0, rCull) > lSafe) return false;
    if (ccdSegSegDistSq(a0_1, a1_1, b0_1, b1_1) <= rHit2) return true;
    float dm0 = ccd_sqrt(ccdSegSegDistSq(
        ccd_vmul(ccd_vadd(a0_0, a0_1), 0.5f), ccd_vmul(ccd_vadd(a1_0, a1_1), 0.5f),
        ccd_vmul(ccd_vadd(b0_0, b0_1), 0.5f), ccd_vmul(ccd_vadd(b1_0, b1_1), 0.5f)));
    if (dm0 <= rHit) return true;
    if (ccd_sub(dm0, 0.5f * lSafe) > rCull) return false;

    float rBase = effR * 1.0000004f;
    float hLen2 = ccd_dot(hintW, hintW);
    FcdCcdV3 unitH = (hLen2 > 0.25f) ? ccd_vmul(hintW, ccd_inv_sqrt(hLen2)) : natW;
    {
        FcdCcdV3 rootPts[8] = {d00_0, d01_0, d10_0, d11_0, d00_1, d01_1, d10_1, d11_1};
        FcdCcdV3 aw = ccd_vabs(natW), ah = ccd_vabs(unitH);
        bool sepP = true, sepN = true, sepHP = true, sepHN = true;
        for (FcdCcdU32 k = 0u; k < 8u; ++k) {
            FcdCcdV3 ap = ccd_vabs(rootPts[k]);
            float tolW = ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(aw, ap)));
            float tolH = ccd_add(rBase, ccd_mul(2.4e-7f, ccd_dot(ah, ap)));
            float dw = ccd_dot(natW, rootPts[k]), dh = ccd_dot(unitH, rootPts[k]);
            if (dw >= -tolW) sepP = false;
            if (-dw >= -tolW) sepN = false;
            if (dh >= -tolH) sepHP = false;
            if (-dh >= -tolH) sepHN = false;
        }
        if (sepP || sepN || sepHP || sepHN) return false;
    }

    float tCur = ccd_max(0.0f, ccd_sub(0.999f * ccd_div(ccd_max(0.0f, ccd_sub(d0, rCull)), lSafe), 1.0e-5f));
    for (FcdCcdU32 caStep = 0u; caStep < 3u && tCur < 1.0f; ++caStep) {
        float d = ccd_sqrt(ccdSegSegDistSq(
            ccd_mix(a0_0, a0_1, tCur), ccd_mix(a1_0, a1_1, tCur),
            ccd_mix(b0_0, b0_1, tCur), ccd_mix(b1_0, b1_1, tCur)));
        if (d <= rHit) return true;
        float rawSdt = 0.999f * ccd_div(ccd_max(0.0f, ccd_sub(d, rCull)), lSafe);
        if (rawSdt >= ccd_sub(1.0f, tCur)) return false;
        float sdt = ccd_sub(rawSdt, 1.0e-5f);
        if (sdt <= 0.0f) break;
        tCur = ccd_add(tCur, sdt);
    }

    FcdCcdV3 ad00 = ccd_vabs(dd00), ad01 = ccd_vabs(dd01), ad10 = ccd_vabs(dd10), ad11 = ccd_vabs(dd11);
    float leafDistTol = ccd_max(2.5e-7f * primSpan, 1.0e-5f * effR);
    float leafDt = ccd_min(dtTol, 1.0e-6f);

    FcdCcdV2 stk[32];
    FcdCcdV3 wStk[32];
    FcdCcdU32 sp = 0u;
    stk[sp] = ccd_v2(tCur, 1.0f); wStk[sp++] = natW;
    while (sp > 0u) {
        --sp;
        float ta = stk[sp].x, tb = stk[sp].y;
        float tm = 0.5f * ccd_add(ta, tb);
        float dm = ccd_sqrt(ccdSegSegDistSq(
            ccd_mix(a0_0, a0_1, tm), ccd_mix(a1_0, a1_1, tm),
            ccd_mix(b0_0, b0_1, tm), ccd_mix(b1_0, b1_1, tm)));
        if (dm <= rHit) return true;
        if (ccd_sub(dm, 0.5f * lSafe * ccd_sub(tb, ta)) > rCull) continue;

        bool intA = (ta > 0.0f && ta < 1.0f);
        bool intB = (tb > 0.0f && tb < 1.0f);
        FcdCcdV3 pts[8] = {
            ccdInterpRel(d00_0, d00_1, ta), ccdInterpRel(d01_0, d01_1, ta),
            ccdInterpRel(d10_0, d10_1, ta), ccdInterpRel(d11_0, d11_1, ta),
            ccdInterpRel(d00_0, d00_1, tb), ccdInterpRel(d01_0, d01_1, tb),
            ccdInterpRel(d10_0, d10_1, tb), ccdInterpRel(d11_0, d11_1, tb)
        };
        FcdCcdV3 errMag[8] = {
            intA ? ccd_vadd(ccd_vabs(pts[0]), ad00) : ccd_vabs(pts[0]),
            intA ? ccd_vadd(ccd_vabs(pts[1]), ad01) : ccd_vabs(pts[1]),
            intA ? ccd_vadd(ccd_vabs(pts[2]), ad10) : ccd_vabs(pts[2]),
            intA ? ccd_vadd(ccd_vabs(pts[3]), ad11) : ccd_vabs(pts[3]),
            intB ? ccd_vadd(ccd_vabs(pts[4]), ad00) : ccd_vabs(pts[4]),
            intB ? ccd_vadd(ccd_vabs(pts[5]), ad01) : ccd_vabs(pts[5]),
            intB ? ccd_vadd(ccd_vabs(pts[6]), ad10) : ccd_vabs(pts[6]),
            intB ? ccd_vadd(ccd_vabs(pts[7]), ad11) : ccd_vabs(pts[7])
        };
        FcdCcdV3 wOut = wStk[sp];
        if (ccdGjkSep8(pts, errMag, effR, primSpan, wStk[sp], wOut)) continue;
        if (0.5f * L * ccd_sub(tb, ta) <= leafDistTol || ccd_sub(tb, ta) <= leafDt || tm <= ta || tm >= tb || sp >= 30u) return true;
        stk[sp] = ccd_v2(tm, tb); wStk[sp++] = wOut;
        stk[sp] = ccd_v2(ta, tm); wStk[sp++] = wOut;
    }
    return false;
}

#endif /* FCD_CCD_COMMON_H */
