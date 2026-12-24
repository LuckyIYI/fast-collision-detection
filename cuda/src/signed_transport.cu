#include "signed_transport.cuh"
#include "collision_mesh.hpp"
#include "fcd_params.h"
#include "fcd_signed_transport.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace fcd {
namespace {

struct SignedCudaParams {
    uint32_t nv, nt, ne, leafT, leafE, bandsT, bandsE, outerT;
    uint32_t outerE, preserve, capacityT, capacityE;
    float radius;
    uint32_t reuse;   // 0 disabled, 1 enabled (retained holds FCD_INVALID_ID after reset)
    uint32_t stRemap; // 0 identity, 1 use stFacePerm / stEdgePerm
    int32_t motionSlot; // < 0 unconditional, >= 0 gate on motionFlags[motionSlot]
};

struct alignas(16) SignedField {
    float4 origin, upper, scale;
    uint32_t x[64], y[64], z[64], canonical[32];
};
static_assert(sizeof(SignedField) == 944, "SignedField must be 944 bytes");

struct SignedGeo {
    float4 a, b, c;
};
struct SignedBox {
    float3 lo, hi;
};

// IEEE-754 round-to-nearest helpers immune to --use_fast_math contraction.
__device__ __forceinline__ float3 s_sub(float3 a, float3 b) {
    return make_float3(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y), __fsub_rn(a.z, b.z));
}
__device__ __forceinline__ float3 s_mul(float3 a, float s) {
    return make_float3(__fmul_rn(a.x, s), __fmul_rn(a.y, s), __fmul_rn(a.z, s));
}
__device__ __forceinline__ float s_dot(float3 a, float3 b) {
    return __fadd_rn(__fadd_rn(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y)), __fmul_rn(a.z, b.z));
}
__device__ __forceinline__ float3 s_cross_fast(float3 u, float3 v) {
    return make_float3(u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x);
}
// Compensated cross product: restores the rounded product in each 2x2 determinant.
__device__ __forceinline__ float3 s_normal(float3 u, float3 v) {
    const float px = __fmul_rn(u.z, v.y);
    const float py = __fmul_rn(u.x, v.z);
    const float pz = __fmul_rn(u.y, v.x);
    return make_float3(
        __fsub_rn(__fmaf_rn(u.y, v.z, -px), __fmaf_rn(u.z, v.y, -px)),
        __fsub_rn(__fmaf_rn(u.z, v.x, -py), __fmaf_rn(u.x, v.z, -py)),
        __fsub_rn(__fmaf_rn(u.x, v.y, -pz), __fmaf_rn(u.y, v.x, -pz)));
}
__device__ __forceinline__ float directionScale(float3 v) {
    const float m = fmaxf(fabsf(v.x), fmaxf(fabsf(v.y), fabsf(v.z)));
    int exponent = 0;
    frexpf(m, &exponent);
    const int e = max(-126, min(126, 1 - exponent));
    return ldexpf(1.f, e);
}
__device__ __forceinline__ float3 diffError(float3 x, float3 y, float3 gap) {
    const float3 t = s_sub(x, gap);
    return make_float3(
        __fadd_rn(__fsub_rn(x.x, __fadd_rn(gap.x, t.x)), __fsub_rn(t.x, y.x)),
        __fadd_rn(__fsub_rn(x.y, __fadd_rn(gap.y, t.y)), __fsub_rn(t.y, y.y)),
        __fadd_rn(__fsub_rn(x.z, __fadd_rn(gap.z, t.z)), __fsub_rn(t.z, y.z)));
}
__device__ __forceinline__ float smallHeight(float3 a, float3 b, float3 c, float3 e, float3 d,
                                             float s, float t, float3 n) {
    const float3 u = s_sub(b, a);
    const float3 v = s_sub(d, e);
    const float3 z = s_sub(a, c);
    const float3 p = make_float3(__fmaf_rn(s, u.x, z.x), __fmaf_rn(s, u.y, z.y), __fmaf_rn(s, u.z, z.z));
    const float3 q = make_float3(__fmaf_rn(-t, v.x, p.x), __fmaf_rn(-t, v.y, p.y), __fmaf_rn(-t, v.z, p.z));
    const float3 h = s_sub(z, p);
    const float3 deZ = diffError(a, c, z);
    const float3 deU = diffError(b, a, u);
    const float3 deV = diffError(d, e, v);
    const float3 low = make_float3(
        __fsub_rn(__fadd_rn(deZ.x, __fmul_rn(s, deU.x)), __fmul_rn(t, deV.x)),
        __fsub_rn(__fadd_rn(deZ.y, __fmul_rn(s, deU.y)), __fmul_rn(t, deV.y)),
        __fsub_rn(__fadd_rn(deZ.z, __fmul_rn(s, deU.z)), __fmul_rn(t, deV.z)));
    const float3 deH = diffError(z, p, h);
    const float3 delta = make_float3(
        __fadd_rn(q.x, __fadd_rn(__fadd_rn(__fmaf_rn(s, u.x, h.x), deH.x), low.x)),
        __fadd_rn(q.y, __fadd_rn(__fadd_rn(__fmaf_rn(s, u.y, h.y), deH.y), low.y)),
        __fadd_rn(q.z, __fadd_rn(__fadd_rn(__fmaf_rn(s, u.z, h.z), deH.z), low.z)));
    return s_dot(n, delta);
}
__device__ __forceinline__ float endpointDistance(float3 a, float3 b, float3 v) {
    const float3 low = diffError(a, b, v);
    const float3 sq = make_float3(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y), __fmul_rn(v.z, v.z));
    const float3 err = make_float3(
        __fadd_rn(__fmaf_rn(v.x, v.x, -sq.x), __fmul_rn(2.f, __fmul_rn(v.x, low.x))),
        __fadd_rn(__fmaf_rn(v.y, v.y, -sq.y), __fmul_rn(2.f, __fmul_rn(v.y, low.y))),
        __fadd_rn(__fmaf_rn(v.z, v.z, -sq.z), __fmul_rn(2.f, __fmul_rn(v.z, low.z))));
    const float xy = __fadd_rn(sq.x, sq.y);
    const float total = __fadd_rn(xy, sq.z);
    const float p = __fsub_rn(xy, sq.x);
    const float q = __fsub_rn(total, xy);
    const float e = __fadd_rn(
        __fadd_rn(__fsub_rn(sq.x, __fsub_rn(xy, p)), __fsub_rn(sq.y, p)),
        __fadd_rn(__fsub_rn(xy, __fsub_rn(total, q)), __fsub_rn(sq.z, q)));
    return __fadd_rn(total, __fadd_rn(__fadd_rn(__fadd_rn(e, err.x), err.y), err.z));
}

struct SignedProjection {
    float3 point, begin, end, normal;
    bool plane;
    float s, t;
};

__device__ __forceinline__ SignedProjection vertexTriangle(float3 p, float3 a, float3 b, float3 c) {
    const float3 u = s_sub(b, a), v = s_sub(c, a), w = s_sub(p, a);
    const float3 raw = s_normal(u, v);
    const float scale = directionScale(raw);
    const float3 n = s_mul(raw, scale);
    const float area = s_dot(n, n);
    const float s = s_dot(s_cross_fast(s_sub(a, c), s_sub(p, c)), n) * scale;
    const float t = s_dot(s_cross_fast(u, w), n) * scale;
    const float r = s_dot(s_cross_fast(s_sub(c, b), s_sub(p, b)), n);
    const float x = s_dot(w, u), y = s_dot(w, v);
    const bool ab = t < 0.f || area == 0.f;
    const bool ca = ab ? (x <= 0.f) : (s < 0.f);
    const bool bc = ca ? (y > s_dot(v, v)) : (ab ? (x > s_dot(u, u)) : (r < 0.f));
    const bool face = !(ab || ca || bc);
    return SignedProjection{p, bc ? b : (ca ? c : a), bc ? c : (ca ? a : b), n, face, s, t};
}

__device__ __forceinline__ SignedProjection edgeEdge(float3 a, float3 b, float3 c, float3 d) {
    const float3 u = s_sub(b, a), v = s_sub(d, c), w = s_sub(c, a);
    const float3 raw = s_normal(u, v);
    const float scale = directionScale(raw);
    const float3 n = s_mul(raw, scale);
    const float area = s_dot(n, n);
    // Compensated determinants for parameter numerators (#278).
    const float s = s_dot(s_normal(w, v), n) * scale;
    const float t = s_dot(s_normal(w, u), n) * scale;
    const bool high = t > area;
    const bool clipped = t < 0.f || high || area == 0.f;
    const float3 fromA = high ? s_sub(d, a) : w;
    const float value = clipped ? s_dot(fromA, u) : s;
    const float limit = clipped ? s_dot(u, u) : area;
    const bool right = value > limit;
    const bool endpoint = value < 0.f || right || limit == 0.f;
    const float3 point = endpoint ? (right ? b : a) : (high ? d : c);
    return SignedProjection{point, endpoint ? c : a, endpoint ? d : b, n, !(clipped || endpoint), s, t};
}

template <bool Faces>
__device__ __forceinline__ float metric(float3 a, float3 b, float3 c, float3 d) {
    const SignedProjection h = Faces ? vertexTriangle(a, b, c, d) : edgeEdge(a, b, c, d);
    const float3 fromStart = s_sub(h.point, h.begin);
    const float3 fromEnd = s_sub(h.point, h.end);
    const bool far = !h.plane && s_dot(fromStart, fromStart) > s_dot(fromEnd, fromEnd);
    const float3 edge = s_sub(h.end, h.begin);
    const float3 dir = h.plane ? h.normal : s_mul(edge, directionScale(edge));
    const float3 axis = far ? make_float3(-dir.x, -dir.y, -dir.z) : dir;
    const float3 pos = far ? fromEnd : fromStart;
    const float projection = s_dot(axis, pos);
    const float scalar = h.plane ? projection : fmaxf(projection, 0.f);
    if (!h.plane && scalar == 0.f) return endpointDistance(h.point, far ? h.end : h.begin, pos);
    const float norm = s_dot(dir, dir);
    if (h.plane) {
        const float value = __fdiv_rn(__fmul_rn(scalar, scalar), norm);
        if (value < 1.e-6f * s_dot(pos, pos)) {
            const float inv = __fdiv_rn(1.f, norm);
            const float height = Faces
                ? smallHeight(b, c, a, b, d, h.s * inv, -h.t * inv, h.normal)
                : smallHeight(a, b, c, c, d, h.s * inv, h.t * inv, h.normal);
            const float distance = __fdiv_rn(height, __fsqrt_rn(norm));
            return __fmul_rn(distance, distance);
        }
        return value;
    }
    const float inv = __fdiv_rn(1.f, norm);
    const float k = __fmul_rn(-scalar, inv);
    const float3 delta = make_float3(__fmaf_rn(k, axis.x, pos.x),
                                     __fmaf_rn(k, axis.y, pos.y),
                                     __fmaf_rn(k, axis.z, pos.z));
    return s_dot(delta, delta);
}

__device__ __forceinline__ bool valid3(float3 p) {
    const uint32_t e = 0x7f800000u;
    return ((__float_as_uint(p.x) & e) != e) &&
           ((__float_as_uint(p.y) & e) != e) &&
           ((__float_as_uint(p.z) & e) != e);
}

__device__ __forceinline__ uint4 bins4(float4 v, float4 origin, float4 scale) {
    auto b = [](float x, float o, float s) -> uint32_t {
        const float t = fminf(31.f, fmaxf(0.f, (x - o) * s));
        return static_cast<uint32_t>(t);
    };
    return make_uint4(b(v.x, origin.x, scale.x), b(v.y, origin.y, scale.y),
                      b(v.z, origin.z, scale.z), b(v.w, origin.w, scale.w));
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, uint32_t r) {
    return (v << r) | (v >> (32u - r));
}

__device__ __forceinline__ uint4 transposeStep(uint4 u, uint4 v, uint32_t lane, uint32_t bit, uint32_t mask) {
    const bool high = (lane & bit) != 0u;
    const uint32_t keep = high ? ~mask : mask;
    const uint32_t rot = high ? (32u - bit) : bit;
    return make_uint4(
        (u.x & keep) | (rotl32(v.x, rot) & ~keep),
        (u.y & keep) | (rotl32(v.y, rot) & ~keep),
        (u.z & keep) | (rotl32(v.z, rot) & ~keep),
        (u.w & keep) | (rotl32(v.w, rot) & ~keep));
}

// 32-lane warp reduction + register-only 5-step 32x32 bit-matrix transpose.
__device__ __forceinline__ void exposeWarp(SignedField& field, float4 low, float4 high, bool live, uint32_t lane) {
    float4 lo = low, hi = high;
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        lo.x = fminf(lo.x, __shfl_down_sync(0xffffffffu, lo.x, step));
        lo.y = fminf(lo.y, __shfl_down_sync(0xffffffffu, lo.y, step));
        lo.z = fminf(lo.z, __shfl_down_sync(0xffffffffu, lo.z, step));
        lo.w = fminf(lo.w, __shfl_down_sync(0xffffffffu, lo.w, step));
        hi.x = fmaxf(hi.x, __shfl_down_sync(0xffffffffu, hi.x, step));
        hi.y = fmaxf(hi.y, __shfl_down_sync(0xffffffffu, hi.y, step));
        hi.z = fmaxf(hi.z, __shfl_down_sync(0xffffffffu, hi.z, step));
        hi.w = fmaxf(hi.w, __shfl_down_sync(0xffffffffu, hi.w, step));
    }
    const float4 origin = make_float4(
        __shfl_sync(0xffffffffu, lo.x, 0), __shfl_sync(0xffffffffu, lo.y, 0),
        __shfl_sync(0xffffffffu, lo.z, 0), __shfl_sync(0xffffffffu, lo.w, 0));
    const float4 upper = make_float4(
        __shfl_sync(0xffffffffu, hi.x, 0), __shfl_sync(0xffffffffu, hi.y, 0),
        __shfl_sync(0xffffffffu, hi.z, 0), __shfl_sync(0xffffffffu, hi.w, 0));
    const float4 scale = make_float4(
        31.9999f / fmaxf(upper.x - origin.x, 1.e-19f),
        31.9999f / fmaxf(upper.y - origin.y, 1.e-19f),
        31.9999f / fmaxf(upper.z - origin.z, 1.e-19f),
        31.9999f / fmaxf(upper.w - origin.w, 1.e-19f));
    if (lane == 0u) {
        field.origin = origin;
        field.upper = upper;
        field.scale = scale;
    }
    const uint4 enter = bins4(low, origin, scale);
    const uint4 leave = bins4(high, origin, scale);
    const uint32_t liveBits = 0u - static_cast<uint32_t>(live);
    uint4 left = make_uint4(liveBits << enter.x, liveBits << enter.y, liveBits << enter.z, liveBits << enter.w);
    uint4 right = make_uint4(liveBits >> (31u - leave.x), liveBits >> (31u - leave.y),
                             liveBits >> (31u - leave.z), liveBits >> (31u - leave.w));
    const uint32_t keep[5] = {0x55555555u, 0x33333333u, 0x0f0f0f0fu, 0x00ff00ffu, 0x0000ffffu};
    #pragma unroll
    for (uint32_t j = 0; j < 5; ++j) {
        const uint32_t bit = 1u << j;
        const uint4 oL = make_uint4(
            __shfl_xor_sync(0xffffffffu, left.x, bit), __shfl_xor_sync(0xffffffffu, left.y, bit),
            __shfl_xor_sync(0xffffffffu, left.z, bit), __shfl_xor_sync(0xffffffffu, left.w, bit));
        const uint4 oR = make_uint4(
            __shfl_xor_sync(0xffffffffu, right.x, bit), __shfl_xor_sync(0xffffffffu, right.y, bit),
            __shfl_xor_sync(0xffffffffu, right.z, bit), __shfl_xor_sync(0xffffffffu, right.w, bit));
        left = transposeStep(left, oL, lane, bit, keep[j]);
        right = transposeStep(right, oR, lane, bit, keep[j]);
    }
    field.x[lane] = left.x;
    field.y[lane] = left.y;
    field.z[lane] = left.z;
    field.x[lane + 32u] = right.x;
    field.y[lane + 32u] = right.y;
    field.z[lane + 32u] = right.z;
    field.canonical[lane] = right.w;
}

__global__ void k_signedDeposit(SignedCudaParams p, const float* __restrict__ xyz,
                                const uint4* __restrict__ items, float4* __restrict__ geoRaw,
                                SignedField* __restrict__ fine, uint32_t* __restrict__ counts,
                                const uint32_t* __restrict__ motionFlags) {
    if (p.motionSlot >= 0 && motionFlags[p.motionSlot] == 0u) return;
    const uint32_t g = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (g == 0u && lane < 2u && p.preserve == 0u && counts != nullptr) counts[lane] = 0u;
    if (g >= p.leafT + p.leafE) return;
    const bool face = g < p.leafT;
    const uint32_t i = (face ? g : g - p.leafT) * 32u + lane;
    const uint32_t n = face ? p.nt : p.ne;
    const uint4 id = items[(face ? 0u : p.nt) + min(i, n - 1u)];
    auto readP = [xyz](uint32_t idx) -> float3 {
        const uint32_t o = idx * 3u;
        return make_float3(xyz[o], xyz[o + 1u], xyz[o + 2u]);
    };
    float3 a = readP(id.x), b = readP(id.y), c = readP(id.z);
    const bool good = valid3(a) && valid3(b) && valid3(c);
    if (!good) a = b = c = make_float3(0.f, 0.f, 0.f);
    if (i < n) {
        const float4 u = make_float4(a.x, a.y, a.z, __uint_as_float(id.w));
        const float4 v = make_float4(b.x, b.y, b.z, good ? 1.f : 0.f);
        if (face) {
            geoRaw[3u * i + 0u] = u;
            geoRaw[3u * i + 1u] = v;
            geoRaw[3u * i + 2u] = make_float4(c.x, c.y, c.z, 0.f);
        } else {
            float4* lines = geoRaw + 3u * p.nt;
            lines[2u * i + 0u] = u;
            lines[2u * i + 1u] = v;
        }
    }
    const float4 lo = make_float4(fminf(a.x, fminf(b.x, c.x)), fminf(a.y, fminf(b.y, c.y)),
                                  fminf(a.z, fminf(b.z, c.z)), static_cast<float>(id.w));
    const float4 hi = make_float4(fmaxf(a.x, fmaxf(b.x, c.x)), fmaxf(a.y, fmaxf(b.y, c.y)),
                                  fmaxf(a.z, fmaxf(b.z, c.z)), static_cast<float>(id.w));
    exposeWarp(fine[g], lo, hi, good && i < n, lane);
}

__global__ void k_signedCombine(SignedCudaParams p, const SignedField* __restrict__ input,
                                SignedField* __restrict__ output, uint32_t level,
                                const uint32_t* __restrict__ motionFlags) {
    if (p.motionSlot >= 0 && motionFlags[p.motionSlot] == 0u) return;
    const uint32_t g = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t split = level ? p.outerT : p.bandsT;
    const uint32_t nt = level ? p.bandsT : p.leafT;
    const uint32_t ne = level ? p.bandsE : p.leafE;
    const bool face = g < split;
    const uint32_t i = (face ? g : g - split) * 32u + lane;
    const uint32_t n = face ? nt : ne;
    const SignedField& child = input[(face ? 0u : nt) + min(i, n - 1u)];
    exposeWarp(output[g], child.origin, child.upper, i < n, lane);
}

__device__ __forceinline__ uint32_t takeBit(uint32_t& mask) {
    const uint32_t i = static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
    mask &= mask - 1u;
    return i;
}

template <bool Faces>
__device__ __forceinline__ uint32_t support(const SignedField& f, SignedBox q, uint32_t who, float limit) {
    const float gx = fmaxf(fmaxf(f.origin.x - q.hi.x, q.lo.x - f.upper.x), 0.f);
    const float gy = fmaxf(fmaxf(f.origin.y - q.hi.y, q.lo.y - f.upper.y), 0.f);
    const float gz = fmaxf(fmaxf(f.origin.z - q.hi.z, q.lo.z - f.upper.z), 0.f);
    const float dx = gx * gx, dy = gy * gy, dz = gz * gz;
    const float bound = limit * 1.00004f + 1.e-15f;
#ifdef FCD_EE_BOTH_SIDES
    if (dx + dy + dz > bound) return 0u;
#else
    if (dx + dy + dz > bound || (!Faces && f.upper.w <= static_cast<float>(who))) return 0u;
#endif
    const float rx = sqrtf(fmaxf(0.f, bound - (dy + dz))) + 1.e-8f;
    const float ry = sqrtf(fmaxf(0.f, bound - (dz + dx))) + 1.e-8f;
    const float rz = sqrtf(fmaxf(0.f, bound - (dx + dy))) + 1.e-8f;
    const uint4 a = bins4(make_float4(q.hi.x + rx, q.hi.y + ry, q.hi.z + rz, 0.f), f.origin, f.scale);
    const uint4 b = bins4(make_float4(q.lo.x - rx, q.lo.y - ry, q.lo.z - rz, static_cast<float>(who + 1u)),
                          f.origin, f.scale);
    uint32_t mask = f.x[a.x] & f.y[a.y] & f.z[a.z] & f.x[32u + b.x] & f.y[32u + b.y] & f.z[32u + b.z];
#ifndef FCD_EE_BOTH_SIDES
    if (!Faces) mask &= f.canonical[b.w];
#endif
    return mask;
}

__device__ __forceinline__ bool nearRing(uint32_t v, uint4 target, const uint2* rows, const uint32_t* neighbors) {
    const uint2 r = rows[v];
    for (uint32_t j = r.x; j < r.y; ++j) {
        const uint32_t nb = neighbors[j];
        if (target.x == nb || target.y == nb || target.z == nb) return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t classifyRowBlock(uint32_t matIdx, uint32_t rowBegin, uint32_t rowCount,
                                                     const uint32_t* blocks) {
    const uint32_t pkt = matIdx >> 5u;
    const uint32_t bit = 1u << (matIdx & 31u);
    uint32_t lo = 0u, hi = rowCount;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1u;
        const uint32_t mp = blocks[3u * (rowBegin + mid)];
        if (mp < pkt) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < rowCount && blocks[3u * (rowBegin + lo)] == pkt) {
        const uint32_t excl = blocks[3u * (rowBegin + lo) + 1u];
        const uint32_t crs = blocks[3u * (rowBegin + lo) + 2u];
        if (excl & bit) return 2u;
        if (crs & bit) return 1u;
    }
    return 0u;
}

template <uint32_t K>
struct SignedBest {
    uint32_t indices[K];
    uint32_t origIds[K];
    float distances[K];
    float radius2;
    float limit;
    uint32_t worstOrig;
    uint32_t worstSlot;

    __device__ __forceinline__ void init(float r2) {
        radius2 = r2;
        limit = r2;
        worstOrig = FCD_INVALID_ID;
        worstSlot = 0u;
        #pragma unroll
        for (uint32_t i = 0; i < K; ++i) {
            indices[i] = FCD_INVALID_ID;
            origIds[i] = FCD_INVALID_ID;
            distances[i] = r2;
        }
    }

    __device__ __forceinline__ bool qualifies(float d2, uint32_t origId) const {
        if (!(d2 < radius2)) return false;
        return d2 < limit || (d2 == limit && origId < worstOrig);
    }

    __device__ __forceinline__ void record(uint32_t target, uint32_t origId, float d2) {
        if (!qualifies(d2, origId)) return;
        indices[worstSlot] = target;
        origIds[worstSlot] = origId;
        distances[worstSlot] = d2;
        uint32_t ws = 0u;
        float wd = distances[0];
        uint32_t wo = origIds[0];
        #pragma unroll
        for (uint32_t i = 1; i < K; ++i) {
            if (distances[i] > wd || (distances[i] == wd && origIds[i] > wo)) {
                ws = i;
                wd = distances[i];
                wo = origIds[i];
            }
        }
        worstSlot = ws;
        limit = wd;
        worstOrig = wo;
    }
};

template <bool Faces>
__device__ __forceinline__ SignedGeo loadTarget(const float4* geoRaw, uint32_t nt, uint32_t j) {
    if (Faces) {
        return SignedGeo{geoRaw[3u * j], geoRaw[3u * j + 1u], geoRaw[3u * j + 2u]};
    }
    const float4* lines = geoRaw + 3u * nt;
    const float4 a = lines[2u * j], b = lines[2u * j + 1u];
    return SignedGeo{a, b, b};
}

template <bool Faces, uint32_t K, bool DirectRing, int BodyFilter, bool EmitPairs>
__device__ __forceinline__ void resolveOwner(
    const SignedCudaParams& p, const float* __restrict__ xyz, const uint4* __restrict__ items,
    const float4* __restrict__ geoRaw, const SignedField* __restrict__ fine,
    uint32_t* __restrict__ counts, const SignedField* __restrict__ bands,
    const uint32_t* __restrict__ order, const uint2* __restrict__ rows,
    const uint32_t* __restrict__ blocks, uint32_t* __restrict__ firstID, uint32_t* __restrict__ secondID,
    const SignedField* __restrict__ outer, const uint32_t* __restrict__ bodies, uint32_t i,
    const uint32_t* prior, uint32_t priorCount, bool priorIsRawOrig,
    const uint32_t* origToMat, uint32_t* nextOut) {
    constexpr uint32_t tag = 1u << 31;
    uint4 who;
    float3 a, b;
    if (Faces) {
        const uint32_t v = order[i];
        who = make_uint4(v, v, v, v);
        a = b = make_float3(xyz[3u * v], xyz[3u * v + 1u], xyz[3u * v + 2u]);
        if (!valid3(a)) return;
    } else {
        items += p.nt;
        fine += p.leafT;
        bands += p.bandsT;
        outer += p.outerT;
        who = items[i];
        const SignedGeo edge = loadTarget<false>(geoRaw, p.nt, i);
        if (edge.b.w == 0.f) return;
        a = make_float3(edge.a.x, edge.a.y, edge.a.z);
        b = make_float3(edge.b.x, edge.b.y, edge.b.z);
    }
    const uint32_t nItems = Faces ? p.nt : p.ne;
    const SignedBox q = {
        make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)),
        make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z))};
    const float radius2 = __fmul_rn(p.radius, p.radius);
    SignedBest<K> best;
    best.init(radius2);
    uint2 row{0u, 0u};
    uint32_t cursor = 0u, end = 0u;
    if (!DirectRing) {
        row = rows[Faces ? i : p.nv + i];
        cursor = row.x;
        end = row.x + row.y;
    }

    uint32_t seedMat[K];
    uint32_t seedCount = 0u;
    for (uint32_t s = 0u; s < priorCount; ++s) {
        const uint32_t raw = prior[s];
        if (raw == FCD_INVALID_ID) continue;
        uint32_t j = 0u;
        bool close = false;
        if (priorIsRawOrig) {
            if (raw >= nItems) continue;
#ifdef FCD_EE_BOTH_SIDES
            if (!Faces && raw == who.w) continue;
#else
            if (!Faces && raw <= who.w) continue;
#endif
            j = origToMat[raw];
            if (j >= nItems) continue;
            bool dup = false;
            for (uint32_t u = 0u; u < seedCount; ++u) {
                if (seedMat[u] == j) { dup = true; break; }
            }
            if (dup) continue;
            const uint4 target = items[j];
            if (BodyFilter == 1 && bodies[who.x] != bodies[target.x]) continue;
            if (BodyFilter == 2 && bodies[who.x] == bodies[target.x]) continue;
            if (DirectRing) {
                if (target.x == who.x || target.y == who.x || target.z == who.x ||
                    target.x == who.y || target.y == who.y || target.z == who.y) continue;
                close = nearRing(who.x, target, rows, blocks) || (!Faces && nearRing(who.y, target, rows, blocks));
            } else {
                const uint32_t cls = classifyRowBlock(j, row.x, row.y, blocks);
                if (cls == 2u) continue;
                close = (cls == 1u);
            }
        } else {
            j = raw & ~tag;
            close = (raw & tag) != 0u;
            bool dup = false;
            for (uint32_t u = 0u; u < seedCount; ++u) {
                if (seedMat[u] == j) { dup = true; break; }
            }
            if (dup) continue;
        }
        seedMat[seedCount++] = j;
        const SignedGeo other = loadTarget<Faces>(geoRaw, p.nt, j);
        if (other.b.w == 0.f) continue;
        const float3 oa = make_float3(other.a.x, other.a.y, other.a.z);
        const float3 ob = make_float3(other.b.x, other.b.y, other.b.z);
        const float3 oc = make_float3(other.c.x, other.c.y, other.c.z);
        const float d2 = Faces ? metric<true>(a, oa, ob, oc) : metric<false>(a, b, oa, ob);
        if (!close || d2 < FCD_LOCAL_CREASE_R2)
            best.record(j | (close ? tag : 0u), items[j].w, d2);
    }

    const uint32_t layers = Faces ? p.outerT : p.outerE;
    for (uint32_t h = 0u; h < layers; ++h) {
        uint32_t parents = support<Faces>(outer[h], q, who.w, best.limit);
        uint32_t cells = 0u, members = 0u, k = 0u, g = 0u, creases = 0u;
        while (parents | cells | members) {
            if (!(cells | members)) {
                g = h * 32u + takeBit(parents);
                cells = support<Faces>(bands[g], q, who.w, best.limit);
            }
            if (!members && cells) {
                k = g * 32u + takeBit(cells);
                members = support<Faces>(fine[k], q, who.w, best.limit);
                if (seedCount > 0u) {
                    uint32_t taken = 0u;
                    for (uint32_t u = 0u; u < seedCount; ++u) {
                        if ((seedMat[u] >> 5u) == k) taken |= (1u << (seedMat[u] & 31u));
                    }
                    members &= ~taken;
                }
                if (!DirectRing) {
                    while (cursor < end && blocks[3u * cursor] < k) ++cursor;
                    creases = 0u;
                    if (cursor < end && blocks[3u * cursor] == k) {
                        const uint32_t excl = blocks[3u * cursor + 1u];
                        creases = blocks[3u * cursor + 2u];
                        ++cursor;
                        members &= ~excl;
                        if ((members & creases) && best.limit > FCD_LOCAL_CREASE_R2)
                            members &= ~creases | support<Faces>(fine[k], q, who.w, FCD_LOCAL_CREASE_R2);
                    }
                }
            }
            #pragma unroll
            for (uint32_t n = 0u; n < 2u && members; ++n) {
                const uint32_t lane = takeBit(members);
                const uint32_t j = k * 32u + lane;
                const SignedGeo other = loadTarget<Faces>(geoRaw, p.nt, j);
                const uint32_t targetOrig = __float_as_uint(other.a.w);
#ifdef FCD_EE_BOTH_SIDES
                if (!Faces && targetOrig == who.w) continue;
#else
                if (!Faces && targetOrig <= who.w) continue;
#endif
                const uint4 target = items[j];
                if (DirectRing) {
                    if (target.x == who.x || target.y == who.x || target.z == who.x ||
                        target.x == who.y || target.y == who.y || target.z == who.y) continue;
                }
                if (BodyFilter == 1 && bodies[who.x] != bodies[target.x]) continue;
                if (BodyFilter == 2 && bodies[who.x] == bodies[target.x]) continue;
                const float3 oa = make_float3(other.a.x, other.a.y, other.a.z);
                const float3 ob = make_float3(other.b.x, other.b.y, other.b.z);
                const float3 oc = make_float3(other.c.x, other.c.y, other.c.z);
                const float d2 = Faces ? metric<true>(a, oa, ob, oc) : metric<false>(a, b, oa, ob);
                if (!best.qualifies(d2, targetOrig)) continue;
                const bool local = DirectRing
                    ? (nearRing(who.x, target, rows, blocks) || (!Faces && nearRing(who.y, target, rows, blocks)))
                    : ((creases & (1u << lane)) != 0u);
                if (!local || d2 < FCD_LOCAL_CREASE_R2)
                    best.record(j | (local ? tag : 0u), targetOrig, d2);
            }
        }
    }
    #pragma unroll
    for (uint32_t s = 0u; s < K; ++s) nextOut[s] = best.indices[s];
    if (EmitPairs) {
        uint32_t n = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < K; ++s) n += static_cast<uint32_t>(best.indices[s] != FCD_INVALID_ID);
        if (n == 0u) return;
        const uint32_t first = atomicAdd(counts, n);
        const uint32_t capacity = Faces ? p.capacityT : p.capacityE;
        uint32_t written = 0u;
        #pragma unroll
        for (uint32_t s = 0u; s < K; ++s) {
            if (best.indices[s] == FCD_INVALID_ID) continue;
            if (first + written < capacity) {
                firstID[first + written] = who.w;
                secondID[first + written] = best.origIds[s];
            }
            ++written;
        }
    }
}

template <uint32_t K, bool DirectRing, int BodyFilter>
__global__ void k_signedQuery(SignedCudaParams p, const float* __restrict__ xyz, const uint4* __restrict__ items,
                              const float4* __restrict__ geoRaw, const SignedField* __restrict__ fine,
                              uint32_t* __restrict__ counts, const SignedField* __restrict__ bands,
                              const uint32_t* __restrict__ order, const uint2* __restrict__ rows,
                              const uint32_t* __restrict__ blocks, uint32_t* __restrict__ vtV,
                              uint32_t* __restrict__ vtF, uint32_t* __restrict__ ee0, uint32_t* __restrict__ ee1,
                              const SignedField* __restrict__ outer, const uint32_t* __restrict__ bodies,
                              uint32_t* __restrict__ retained) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.nv + p.ne) return;
    uint32_t prior[K];
    uint32_t next[K];
    #pragma unroll
    for (uint32_t s = 0u; s < K; ++s) {
        prior[s] = (p.reuse != 0u) ? retained[tid * K + s] : FCD_INVALID_ID;
        next[s] = FCD_INVALID_ID;
    }
    const uint32_t priorCount = (p.reuse != 0u) ? K : 0u;
    if (tid < p.nv)
        resolveOwner<true, K, DirectRing, BodyFilter, true>(
            p, xyz, items, geoRaw, fine, counts, bands, order, rows, blocks, vtV, vtF, outer, bodies,
            tid, prior, priorCount, false, nullptr, next);
    else
        resolveOwner<false, K, DirectRing, BodyFilter, true>(
            p, xyz, items, geoRaw, fine, counts + 1, bands, order, rows, blocks, ee0, ee1, outer, bodies,
            tid - p.nv, prior, priorCount, false, nullptr, next);
    if (p.reuse != 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < K; ++s) retained[tid * K + s] = next[s];
    }
}

template <uint32_t K, bool DirectRing, int BodyFilter>
__global__ void k_signedSeeds(SignedCudaParams p, const float* __restrict__ xyz, const uint4* __restrict__ items,
                              const float4* __restrict__ geoRaw, const SignedField* __restrict__ fine,
                              const SignedField* __restrict__ bands, const uint32_t* __restrict__ order,
                              const uint2* __restrict__ rows, const uint32_t* __restrict__ blocks,
                              uint32_t* __restrict__ vtHints, uint32_t* __restrict__ eeHints,
                              float4* __restrict__ prevPos4, const uint32_t* __restrict__ inverse,
                              const SignedField* __restrict__ outer, const uint32_t* __restrict__ bodies,
                              const uint32_t* __restrict__ motionFlags) {
    if (p.motionSlot >= 0 && motionFlags[p.motionSlot] == 0u) return;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.nv + p.ne) return;
    const bool face = tid < p.nv;
    const uint32_t i = face ? tid : tid - p.nv;
    uint32_t labels[K];
    #pragma unroll
    for (uint32_t s = 0u; s < K; ++s) labels[s] = FCD_INVALID_ID;
    if (face)
        resolveOwner<true, K, DirectRing, BodyFilter, false>(
            p, xyz, items, geoRaw, fine, nullptr, bands, order, rows, blocks, nullptr, nullptr, outer, bodies,
            i, nullptr, 0u, false, nullptr, labels);
    else
        resolveOwner<false, K, DirectRing, BodyFilter, false>(
            p, xyz, items, geoRaw, fine, nullptr, bands, order, rows, blocks, nullptr, nullptr, outer, bodies,
            i, nullptr, 0u, false, nullptr, labels);

    const uint32_t owner = face ? order[i] : items[p.nt + i].w;
    const uint32_t edgeBase = p.nv + p.nt;
    const uint32_t dst = inverse[(face ? 0u : edgeBase) + owner];
    uint32_t* outHints = (face ? vtHints : eeHints) + dst * K;
    #pragma unroll
    for (uint32_t s = 0u; s < K; ++s) {
        if (labels[s] == FCD_INVALID_ID) {
            outHints[s] = FCD_INVALID_ID;
        } else {
            const uint32_t target = items[(face ? 0u : p.nt) + (labels[s] & 0x7fffffffu)].w;
            outHints[s] = inverse[(face ? p.nv : edgeBase) + target];
        }
    }
    if (face) {
        prevPos4[dst] = make_float4(xyz[3u * owner], xyz[3u * owner + 1u], xyz[3u * owner + 2u], 0.f);
    }
}

template <uint32_t K, bool DirectRing, int BodyFilter>
__global__ void k_signedExact(SignedCudaParams p, const float* __restrict__ xyz, const uint4* __restrict__ items,
                              const float4* __restrict__ geoRaw, const SignedField* __restrict__ fine,
                              uint32_t* __restrict__ counts, const SignedField* __restrict__ bands,
                              const uint32_t* __restrict__ order, const uint2* __restrict__ rows,
                              const uint32_t* __restrict__ blocks, uint32_t* __restrict__ vtV,
                              uint32_t* __restrict__ vtF, uint32_t* __restrict__ ee0, uint32_t* __restrict__ ee1,
                              const SignedField* __restrict__ outer, const uint32_t* __restrict__ bodies,
                              uint32_t* __restrict__ stVtCand, uint32_t* __restrict__ stEeCand,
                              const uint32_t* __restrict__ inverse, const uint32_t* __restrict__ origToMat,
                              const uint32_t* __restrict__ stFacePerm, const uint32_t* __restrict__ stEdgePerm) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= p.nv + p.ne) return;
    const bool face = tid < p.nv;
    const uint32_t i = face ? tid : tid - p.nv;
    const uint32_t ownerOrig = face ? order[i] : items[p.nt + i].w;
    const uint32_t edgeBase = p.nv + p.nt;
    const uint32_t stOwner = inverse[(face ? 0u : edgeBase) + ownerOrig];
    uint32_t* stRow = (face ? stVtCand : stEeCand) + stOwner * K;
    const uint32_t nTargets = face ? p.nt : p.ne;

    uint32_t seeds[K];
    #pragma unroll
    for (uint32_t s = 0u; s < K; ++s) {
        const uint32_t stTarget = stRow[s];
        if (stTarget >= nTargets) {
            seeds[s] = FCD_INVALID_ID;
        } else if (p.stRemap != 0u) {
            seeds[s] = face ? stFacePerm[stTarget] : stEdgePerm[stTarget];
        } else {
            seeds[s] = stTarget;
        }
    }
    uint32_t next[K];
    #pragma unroll
    for (uint32_t s = 0u; s < K; ++s) next[s] = FCD_INVALID_ID;
    if (face)
        resolveOwner<true, K, DirectRing, BodyFilter, true>(
            p, xyz, items, geoRaw, fine, counts, bands, order, rows, blocks, vtV, vtF, outer, bodies,
            i, seeds, K, true, origToMat, next);
    else
        resolveOwner<false, K, DirectRing, BodyFilter, true>(
            p, xyz, items, geoRaw, fine, counts + 1, bands, order, rows, blocks, ee0, ee1, outer, bodies,
            i, seeds, K, true, origToMat + p.nt, next);

    #pragma unroll
    for (uint32_t s = 0u; s < K; ++s) {
        if (next[s] == FCD_INVALID_ID) {
            stRow[s] = FCD_INVALID_ID;
        } else {
            const uint32_t targetOrig = items[(face ? 0u : p.nt) + (next[s] & 0x7fffffffu)].w;
            stRow[s] = inverse[(face ? p.nv : edgeBase) + targetOrig];
        }
    }
}

template <typename T>
static T* allocRaw(size_t count) {
    T* ptr = nullptr;
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

template <typename T>
static T* uploadRaw(const T* src, size_t count) {
    T* ptr = allocRaw<T>(count);
    if (!ptr) return nullptr;
    if (count > 0 && cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

} // namespace

SignedTransportCuda::~SignedTransportCuda() { release(); }

void SignedTransportCuda::release() {
    cudaFree(d_items); d_items = nullptr;
    cudaFree(d_order); d_order = nullptr;
    cudaFree(d_directory); d_directory = nullptr;
    cudaFree(d_blocks); d_blocks = nullptr;
    cudaFree(d_origToMat); d_origToMat = nullptr;
    cudaFree(d_geometry); d_geometry = nullptr;
    cudaFree(d_fine); d_fine = nullptr;
    cudaFree(d_bands); d_bands = nullptr;
    cudaFree(d_outer); d_outer = nullptr;
    cudaFree(d_retained); d_retained = nullptr;
    retainedElems = 0;
}

bool SignedTransportCuda::init(const CollisionMesh& mesh, const uint32_t* d_bodyIds, int filter) {
    release();
    if (filter < 0 || filter > 2 || (filter != 0 && !d_bodyIds)) return false;
    FcdSignedTransport* plan = fcd_core_signed_build(
        mesh.restPositions.data(), mesh.vertexCount, mesh.faces.data(), mesh.faceCount,
        mesh.edges.data(), mesh.edgeCount, mesh.compIds.data());
    if (!plan) return false;
    const FcdSignedView view = fcd_core_signed_view(plan);

    nv = mesh.vertexCount;
    nt = mesh.faceCount;
    ne = mesh.edgeCount;
    auto words = [](uint32_t n) -> uint32_t { return (n + 31u) / 32u; };
    leafT = words(nt); leafE = words(ne);
    bandsT = words(leafT); bandsE = words(leafE);
    outerT = words(bandsT); outerE = words(bandsE);
    directRing = (view.rows == nullptr);
    bodyFilter = filter;
    d_bodies = d_bodyIds;

    std::vector<uint4> itemsHost(nt + ne);
    for (uint32_t i = 0; i < nt; ++i) {
        const auto& t = view.triangles[i];
        itemsHost[i] = make_uint4(t.a, t.b, t.c, t.id);
    }
    for (uint32_t i = 0; i < ne; ++i) {
        const auto& e = view.edges[i];
        itemsHost[nt + i] = make_uint4(e.a, e.b, e.c, e.id);
    }
    std::vector<uint32_t> origToMatHost(nt + ne, FCD_INVALID_ID);
    for (uint32_t i = 0; i < nt; ++i) origToMatHost[view.triangles[i].id] = i;
    for (uint32_t i = 0; i < ne; ++i) origToMatHost[nt + view.edges[i].id] = i;

    d_order = uploadRaw(view.vertices, nv);
    d_items = uploadRaw(itemsHost.data(), itemsHost.size());
    d_origToMat = uploadRaw(origToMatHost.data(), origToMatHost.size());
    if (directRing) {
        d_directory = uploadRaw(reinterpret_cast<const uint2*>(view.rings), nv);
        d_blocks = uploadRaw(view.neighbours, 2u * ne);
    } else {
        d_directory = uploadRaw(reinterpret_cast<const uint2*>(view.rows), nv + ne);
        d_blocks = uploadRaw(reinterpret_cast<const uint32_t*>(view.blocks), 3u * view.block_count);
    }
    d_geometry = allocRaw<float4>(3u * nt + 2u * ne);
    d_fine = allocRaw<SignedField>(leafT + leafE);
    d_bands = allocRaw<SignedField>(bandsT + bandsE);
    d_outer = allocRaw<SignedField>(outerT + outerE);

    fcd_core_signed_destroy(plan);
    if (!d_order || !d_items || !d_origToMat || !d_directory || !d_blocks ||
        !d_geometry || !d_fine || !d_bands || !d_outer) {
        release();
        return false;
    }
    return true;
}

bool SignedTransportCuda::setReuse(bool enabled, cudaStream_t stream) {
    if (!enabled) {
        if (d_retained) { cudaFree(d_retained); d_retained = nullptr; retainedElems = 0; }
        return true;
    }
    const size_t need = 8ULL * (static_cast<size_t>(nv) + static_cast<size_t>(ne));
    if (!d_retained || retainedElems < need) {
        cudaFree(d_retained);
        d_retained = allocRaw<uint32_t>(need);
        if (!d_retained) { retainedElems = 0; return false; }
        retainedElems = need;
    }
    return reset(stream) == cudaSuccess;
}

cudaError_t SignedTransportCuda::reset(cudaStream_t stream) {
    if (!d_retained) return cudaSuccess;
    const size_t bytes = std::max<size_t>(16, retainedElems * sizeof(uint32_t));
    return cudaMemsetAsync(d_retained, 0xff, bytes, stream);
}

#define FCD_DISPATCH_SIGNED(FN, ...)                                                    \
    do {                                                                                \
        if (topK == 8u) {                                                               \
            if (directRing) {                                                           \
                if (bodyFilter == 1) FN<8u, true, 1><<<grid, block, 0, stream>>>(__VA_ARGS__);  \
                else if (bodyFilter == 2) FN<8u, true, 2><<<grid, block, 0, stream>>>(__VA_ARGS__); \
                else FN<8u, true, 0><<<grid, block, 0, stream>>>(__VA_ARGS__);          \
            } else {                                                                    \
                if (bodyFilter == 1) FN<8u, false, 1><<<grid, block, 0, stream>>>(__VA_ARGS__); \
                else if (bodyFilter == 2) FN<8u, false, 2><<<grid, block, 0, stream>>>(__VA_ARGS__); \
                else FN<8u, false, 0><<<grid, block, 0, stream>>>(__VA_ARGS__);         \
            }                                                                           \
        } else {                                                                        \
            if (directRing) {                                                           \
                if (bodyFilter == 1) FN<4u, true, 1><<<grid, block, 0, stream>>>(__VA_ARGS__);  \
                else if (bodyFilter == 2) FN<4u, true, 2><<<grid, block, 0, stream>>>(__VA_ARGS__); \
                else FN<4u, true, 0><<<grid, block, 0, stream>>>(__VA_ARGS__);          \
            } else {                                                                    \
                if (bodyFilter == 1) FN<4u, false, 1><<<grid, block, 0, stream>>>(__VA_ARGS__); \
                else if (bodyFilter == 2) FN<4u, false, 2><<<grid, block, 0, stream>>>(__VA_ARGS__); \
                else FN<4u, false, 0><<<grid, block, 0, stream>>>(__VA_ARGS__);         \
            }                                                                           \
        }                                                                               \
    } while (0)

cudaError_t SignedTransportCuda::encodeStandalone(
    cudaStream_t stream, const float* d_pos, float queryRadius,
    uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1,
    uint32_t* d_counts, uint32_t maxVt, uint32_t maxEe,
    bool preserveCounters, uint32_t topK) {
    SignedCudaParams p{nv, nt, ne, leafT, leafE, bandsT, bandsE, outerT, outerE,
                       preserveCounters ? 1u : 0u, maxVt, maxEe, queryRadius,
                       d_retained != nullptr ? 1u : 0u, 0u, -1};
    auto* fine = static_cast<SignedField*>(d_fine);
    auto* bands = static_cast<SignedField*>(d_bands);
    auto* outer = static_cast<SignedField*>(d_outer);
    k_signedDeposit<<<std::max(1u, leafT + leafE), 32, 0, stream>>>(p, d_pos, d_items, d_geometry, fine, d_counts, nullptr);
    if (bandsT + bandsE > 0u)
        k_signedCombine<<<bandsT + bandsE, 32, 0, stream>>>(p, fine, bands, 0u, nullptr);
    if (outerT + outerE > 0u)
        k_signedCombine<<<outerT + outerE, 32, 0, stream>>>(p, bands, outer, 1u, nullptr);
    const uint32_t total = nv + ne;
    if (total > 0u) {
        const uint32_t block = 128u;
        const uint32_t grid = (total + block - 1u) / block;
        FCD_DISPATCH_SIGNED(k_signedQuery, p, d_pos, d_items, d_geometry, fine, d_counts, bands, d_order,
                            d_directory, d_blocks, d_vtV, d_vtF, d_ee0, d_ee1, outer, d_bodies, d_retained);
    }
    return cudaGetLastError();
}

cudaError_t SignedTransportCuda::encodeFastDiscovery(
    cudaStream_t stream, const float* d_pos, float queryRadius,
    uint32_t* d_counts, const uint32_t* d_motionFlags, int motionSlot,
    uint32_t* d_vtHints, uint32_t* d_eeHints, float4* d_prevPos4,
    const uint32_t* d_inverse, uint32_t topK) {
    SignedCudaParams p{nv, nt, ne, leafT, leafE, bandsT, bandsE, outerT, outerE,
                       1u, 0u, 0u, queryRadius, 0u, 0u, static_cast<int32_t>(motionSlot)};
    auto* fine = static_cast<SignedField*>(d_fine);
    auto* bands = static_cast<SignedField*>(d_bands);
    auto* outer = static_cast<SignedField*>(d_outer);
    k_signedDeposit<<<std::max(1u, leafT + leafE), 32, 0, stream>>>(p, d_pos, d_items, d_geometry, fine, d_counts, d_motionFlags);
    if (bandsT + bandsE > 0u)
        k_signedCombine<<<bandsT + bandsE, 32, 0, stream>>>(p, fine, bands, 0u, d_motionFlags);
    if (outerT + outerE > 0u)
        k_signedCombine<<<outerT + outerE, 32, 0, stream>>>(p, bands, outer, 1u, d_motionFlags);
    const uint32_t total = nv + ne;
    if (total > 0u) {
        const uint32_t block = 128u;
        const uint32_t grid = (total + block - 1u) / block;
        FCD_DISPATCH_SIGNED(k_signedSeeds, p, d_pos, d_items, d_geometry, fine, bands, d_order,
                            d_directory, d_blocks, d_vtHints, d_eeHints, d_prevPos4, d_inverse,
                            outer, d_bodies, d_motionFlags);
    }
    return cudaGetLastError();
}

cudaError_t SignedTransportCuda::encodeExactDiscovery(
    cudaStream_t stream, const float* d_pos, float queryRadius,
    uint32_t* d_vtV, uint32_t* d_vtF, uint32_t* d_ee0, uint32_t* d_ee1,
    uint32_t* d_counts, uint32_t maxVt, uint32_t maxEe, bool preserveCounters,
    uint32_t* d_stVtCand, uint32_t* d_stEeCand, const uint32_t* d_inverse,
    bool stRemap, const uint32_t* d_stFacePerm, const uint32_t* d_stEdgePerm,
    uint32_t topK) {
    SignedCudaParams p{nv, nt, ne, leafT, leafE, bandsT, bandsE, outerT, outerE,
                       preserveCounters ? 1u : 0u, maxVt, maxEe, queryRadius,
                       0u, stRemap ? 1u : 0u, -1};
    auto* fine = static_cast<SignedField*>(d_fine);
    auto* bands = static_cast<SignedField*>(d_bands);
    auto* outer = static_cast<SignedField*>(d_outer);
    k_signedDeposit<<<std::max(1u, leafT + leafE), 32, 0, stream>>>(p, d_pos, d_items, d_geometry, fine, d_counts, nullptr);
    if (bandsT + bandsE > 0u)
        k_signedCombine<<<bandsT + bandsE, 32, 0, stream>>>(p, fine, bands, 0u, nullptr);
    if (outerT + outerE > 0u)
        k_signedCombine<<<outerT + outerE, 32, 0, stream>>>(p, bands, outer, 1u, nullptr);
    const uint32_t total = nv + ne;
    if (total > 0u) {
        const uint32_t block = 128u;
        const uint32_t grid = (total + block - 1u) / block;
        FCD_DISPATCH_SIGNED(k_signedExact, p, d_pos, d_items, d_geometry, fine, d_counts, bands, d_order,
                            d_directory, d_blocks, d_vtV, d_vtF, d_ee0, d_ee1, outer, d_bodies,
                            d_stVtCand, d_stEeCand, d_inverse, d_origToMat, d_stFacePerm, d_stEdgePerm);
    }
    return cudaGetLastError();
}

#undef FCD_DISPATCH_SIGNED

} // namespace fcd
