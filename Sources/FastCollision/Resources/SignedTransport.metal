#include <metal_stdlib>
using namespace metal;
#include "fcd_gpu_common.h"

// Project a point on a simplex, or the relative offset on the product of
// two segments. A violated bound puts the minimizer on its supporting
// line. Restricting the coordinates in order identifies the final line
// with signs alone. Both domains then use one scalar quotient.
namespace fcd_signed {
using Real = float;
using Vec = float3;
// A fused cross product can leave a false normal on parallel segments.
// Restore the rounded product in each two-by-two determinant.
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
inline Vec normal(Vec u, Vec v) {
    const Vec p = u.zxy * v.yzx;
    return fma(u.yzx,v.zxy,-p) - fma(u.zxy,v.yzx,-p);
}

// Scale before squaring. A power of two preserves component ratios, and
// keeps a normal float's largest component in [1, 4) after multiplication.
inline Real directionScale(Vec v) {
    const Vec m = abs(v);
    const float largest = max(m.x, max(m.y, m.z));
    const uint biased = as_type<uint>(largest) >> 23;
    // For normal inputs frexp returns biased - 126, so the scale's
    // biased exponent is 254 - biased, clamped to [1, 253].
    if (biased > 0u && biased < 255u)
        return as_type<float>(max(1u, 254u - biased) << 23);
    int exponent;
    frexp(largest, exponent);
    return ldexp(1.f, clamp(1 - exponent, -126, 126));
}
#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(fast)
struct Projection {
    Vec point, begin, end, normal;
    bool plane;
    Real s, t;
};

// p = a + s*(b-a) + t*(c-a) + residual. Enforce t>=0, s>=0,
// then s+t<=1. For a collinear triangle start on the first line.
inline Projection vertexTriangle(Vec p, Vec a, Vec b, Vec c) {
    const Vec u = b - a, v = c - a, w = p - a;
    const Vec raw = normal(u,v);
    const Real scale = directionScale(raw);
    const Vec n = raw * scale;
    const Real area = dot(n, n);
    // The numerators and the squared normal must acquire the same scale².
    const Real s = dot(cross(a - c, p - c), n) * scale;
    const Real t = dot(cross(u, w), n) * scale;
    const Real r = dot(cross(c - b, p - b), n);
    const Real x = dot(w, u), y = dot(w, v);
    const bool ab = t < 0 || area == 0;
    const bool ca = ab ? x <= 0 : s < 0;
    const bool bc = ca ? y > dot(v, v) : (ab ? x > dot(u, u) : r < 0);
    const bool face = !(ab || ca || bc);
    return Projection{p, bc ? b : (ca ? c : a), bc ? c : (ca ? a : b), n, face, s, t};
}

// Minimize |w + t*v - s*u|. Restrict t first with s free. For parallel
// edges t=0 attains the free line fit. If u vanishes project a on [c,d].
inline Projection edgeEdge(Vec a, Vec b, Vec c, Vec d) {
    const Vec u = b - a, v = d - c, w = c - a;
    const Vec raw = normal(u,v);
    const Real scale = directionScale(raw);
    const Vec n = raw * scale;
    const Real area = dot(n, n);
    // Compensated determinants for parameter numerators prevent false interior
    // projections on nearly parallel separated coplanar edges (#278).
    const Real s = dot(normal(w, v), n) * scale, t = dot(normal(w, u), n) * scale;
    const bool high = t > area;
    const bool clipped = t < 0 || high || area == 0;
    const Vec fromA = high ? d - a : w;
    const Real value = clipped ? dot(fromA, u) : s;
    const Real limit = clipped ? dot(u, u) : area;
    const bool right = value > limit;
    const bool endpoint = value < 0 || right || limit == 0;
    const Vec point = endpoint ? (right ? b : a) : (high ? d : c);
    return Projection{point, endpoint ? c : a, endpoint ? d : b, n, !(clipped || endpoint), s, t};
}
} // namespace fcd_signed


#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

inline float3 diffError(float3 x, float3 y, float3 gap) {
    const float3 t = x - gap;
    return (x - (gap + t)) + (t - y);
}
// The interior separating normal annihilates both tangents. Translate the
// determinant to the approximate closest pair, and restore the part
// lost in computing its short displacement. The final normal removes
// first-order errors in the two material coordinates.
inline float smallHeight(float3 a, float3 b, float3 c, float3 e, float3 d, float s, float t, float3 n) {
    const float3 u = b - a, v = d - e, z = a - c;
    const float3 p = fma(s, u, z);
    const float3 q = fma(-t, v, p);
    const float3 h = z - p;
    const float3 low = diffError(a, c, z) + s * diffError(b, a, u) - t * diffError(d, e, v);
    const float3 delta = q + (fma(s, u, h) + diffError(z, p, h) + low);
    return dot(n, delta);
}
// The subtraction can round two distinct endpoint distances to the
// same float at a strict radius boundary. Carry its low part into
// the squared norm. The three products use a single rounded sum.
inline float endpointDistance(float3 a, float3 b, float3 v) {
    const float3 low = diffError(a,b,v);
    const float3 squares = v*v;
    const float3 error = fma(v,v,-squares) + 2.f*v*low;
    const float xy = squares.x+squares.y;
    const float total = xy+squares.z;
    const float p = xy-squares.x, q = total-xy;
    const float e = ((squares.x - (xy-p)) + (squares.y-p)) + ((xy - (total-q)) + (squares.z-q));
    return total + (e + error.x + error.y + error.z);
}
#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(fast)
template<bool Faces>
inline float metric(float3 a, float3 b, float3 c, float3 d) {
    const fcd_signed::Projection h = Faces ? fcd_signed::vertexTriangle(a,b,c,d)
                                           : fcd_signed::edgeEdge(a,b,c,d);
    const float3 fromStart = h.point - h.begin;
    const float3 fromEnd = h.point - h.end;
    const bool far = !h.plane && dot(fromStart,fromStart) > dot(fromEnd,fromEnd);
    const float3 edge = h.end - h.begin;
    const float3 dir = h.plane ? h.normal : edge * fcd_signed::directionScale(edge);
    const float3 axis = far ? -dir : dir;
    const float3 pos = far ? fromEnd : fromStart;
    const float projection = dot(axis,pos);
    const float scalar = h.plane ? projection : max(projection,0.f);
    // A collapsed segment takes the endpoint path before the reciprocal.
    if (!h.plane && scalar == 0.f) return endpointDistance(h.point,far ? h.end : h.begin,pos);
    const float norm = dot(dir,dir);
    const float inv = 1.f / norm;
    const float3 delta = fma(-scalar*inv,axis,h.plane ? float3(0.f) : pos);
    const float value = dot(delta,delta);
    if (h.plane && value < 1.e-6f * dot(pos,pos)) {
        const float height = Faces
            ? smallHeight(b,c,a,b,d,h.s*inv,-h.t*inv,h.normal)
            : smallHeight(a,b,c,c,d,h.s*inv,h.t*inv,h.normal);
        const float distance = height * rsqrt(norm);
        return distance * distance;
    }
    return value;
}

#pragma METAL fp math_mode(fast)
#pragma METAL fp contract(fast)

// A bit names a target in material order. The two signs on each
// spatial axis encode lower <= upper and upper >= lower respectively.
struct Field {
    float4 origin, upper, scale;
    uint x[64], y[64], z[64], canonical[32];
};
static_assert(sizeof(Field) == 944, "signed field layout");

#ifndef SIGNED_K
#define SIGNED_K 4
#endif
#ifndef SIGNED_MODE
#define SIGNED_MODE 0 // 0 = standalone, 1 = STNC Fast discovery, 2 = STNC Exact
#endif

struct Params {
    uint nv, nt, ne, leafT, leafE, bandsT, bandsE, outerT;
    uint outerE, preserve, capacityT, capacityE;
    float radius;
    uint reuse;   // 0 disabled, 1 write only after reset, 2 recheck and write
    uint stRemap; // 0 = identity STNC order, 1 = use stFacePerm / stEdgePerm
    uint pad0;
};

struct Box { float3 lo, hi; };
struct Geometry { float4 a, b, c; };

inline uint4 transposeStep(uint4 u, uint4 v, uint lane, uint bit, uint mask) {
    const bool high = (lane & bit) != 0;
    const uint keep = high ? ~mask : mask;
    const uint4 other = rotate(v,uint4(high ? 32u-bit : bit));
    return (u & keep) | (other & ~keep);
}

struct Shared {
    float4 lo[32], hi[32];
    uint4 left[64], right[64];
};

inline uint4 bins(float4 v, float4 origin, float4 scale) {
    return uint4(clamp((v - origin) * scale, 0.f, 31.f));
}

// One 32-thread workgroup owns one word. Only a full 32-lane SIMD
// group can exchange every bit directly. Other widths use shared memory.
inline void expose(device Field& field, float4 low, float4 high, bool live,
                   threadgroup Shared& s, uint i, uint width) {
    float4 origin, upper;
    if (width == 32) {
        origin = simd_min(low);
        upper = simd_max(high);
    } else {
        s.lo[i] = low;
        s.hi[i] = high;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 16; step != 0; step >>= 1) {
            if (i < step) {
                s.lo[i] = min(s.lo[i], s.lo[i + step]);
                s.hi[i] = max(s.hi[i], s.hi[i + step]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        origin = s.lo[0];
        upper = s.hi[0];
    }
    const float4 scale = 31.9999f / max(upper - origin, 1.e-19f);
    if (i == 0) {
        field.origin = origin;
        field.upper = upper;
        field.scale = scale;
    }
    const uint4 enter = bins(low,origin,scale);
    const uint4 leave = bins(high,origin,scale);
    const uint liveBits = 0u - uint(live);
    uint4 left = uint4(liveBits) << enter;
    uint4 right = uint4(liveBits) >> (31u - leave);
    // Each step exchanges one threshold bit with one label bit.
    // XOR selects the same partner in both paths.
    const uint keep[5] = {0x55555555u,0x33333333u,0x0f0f0f0fu,0x00ff00ffu,0x0000ffffu};
    #pragma unroll
    for (uint j = 0; j < 5; ++j) {
        const uint bit = 1u << j;
        if (width == 32) {
            left = transposeStep(left, simd_shuffle_xor(left, ushort(bit)), i, bit, keep[j]);
            right = transposeStep(right, simd_shuffle_xor(right, ushort(bit)), i, bit, keep[j]);
            continue;
        }
        // Alternate banks so the next store cannot race this load.
        const uint k = (j & 1u) * 32;
        s.left[k+i] = left;
        s.right[k+i] = right;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint other = k + (i ^ bit);
        left = transposeStep(left,s.left[other],i,bit,keep[j]);
        right = transposeStep(right,s.right[other],i,bit,keep[j]);
    }
    field.x[i] = left.x;
    field.y[i] = left.y;
    field.z[i] = left.z;
    field.x[i+32] = right.x;
    field.y[i+32] = right.y;
    field.z[i+32] = right.z;
    field.canonical[i] = right.w;
}

inline bool valid(float3 p) {
    return all((as_type<uint3>(p) & 0x7f800000u) != 0x7f800000u);
}

kernel void signedDeposit(constant Params& p [[buffer(0)]],
                          device const packed_float3* xyz [[buffer(1)]],
                          device const uint4* items [[buffer(2)]],
                          device Geometry* geo [[buffer(3)]],
                          device Field* fine [[buffer(4)]],
                          device uint* counts [[buffer(5)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint width [[threads_per_simdgroup]]) {
    if (g == 0 && lane < 2 && p.preserve == 0) counts[lane] = 0;
    if (g >= p.leafT + p.leafE) return;
    const bool face = g < p.leafT;
    const uint i = (face ? g : g - p.leafT) * 32 + lane;
    const uint n = face ? p.nt : p.ne;
    const uint4 id = items[(face ? 0 : p.nt) + min(i,n-1)];
    float3 a = float3(xyz[id.x]), b = float3(xyz[id.y]), c = float3(xyz[id.z]);
    const bool good = valid(a) && valid(b) && valid(c);
    if (!good) a = b = c = float3(0.f);
    if (i < n) {
        const float4 u = float4(a,as_type<float>(id.w)), v = float4(b,float(good));
        if (face) geo[i] = Geometry{u,v,float4(c,0.f)};
        else {
            device float4* lines = reinterpret_cast<device float4*>(geo + p.nt);
            lines[2*i] = u;
            lines[2*i+1] = v;
        }
    }
    threadgroup Shared s;
    expose(fine[g],float4(min(a,min(b,c)),float(id.w)),float4(max(a,max(b,c)),float(id.w)),
           good && i < n,s,lane,width);
}

kernel void signedCombine(constant Params& p [[buffer(0)]],
                          device const Field* fine [[buffer(4)]],
                          device Field* bands [[buffer(6)]],
                          device Field* outer [[buffer(14)]],
                          constant uint& level [[buffer(16)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint width [[threads_per_simdgroup]]) {
    const uint split = level ? p.outerT : p.bandsT;
    const uint nt = level ? p.bandsT : p.leafT;
    const uint ne = level ? p.bandsE : p.leafE;
    const bool face = g < split;
    const uint i = (face ? g : g - split) * 32 + lane;
    const uint n = face ? nt : ne;
    device const Field* input = level ? bands : fine;
    device Field* output = level ? outer : bands;
    device const Field& child = input[(face ? 0 : nt) + min(i,n-1)];
    threadgroup Shared s;
    expose(output[g],child.origin,child.upper,i<n,s,lane,width);
}

inline uint take(thread uint& mask) {
    uint i = ctz(mask);
    mask &= mask - 1;
    return i;
}

// Cartesian hull of the Euclidean aperture on this group. The gaps
// along the other two axes have already consumed part of the radius.
template<bool Faces>
inline uint support(device const Field& f, Box q, uint who, float limit) {
    const float3 g = max(max(f.origin.xyz - q.hi, q.lo - f.upper.xyz), 0.f);
    const float3 d = g*g;
    const float bound = limit*1.00004f + 1.e-15f;
    if (d.x+d.y+d.z > bound || (!Faces && f.upper.w <= float(who))) return 0;
    const float3 r = sqrt(max(0.f,bound-(d.yzx+d.zxy))) + 1.e-8f;
    const uint4 a = bins(float4(q.hi+r,0.f),f.origin,f.scale);
    const uint4 b = bins(float4(q.lo-r,float(who+1)),f.origin,f.scale);
    uint mask = f.x[a.x] & f.y[a.y] & f.z[a.z] & f.x[32+b.x] & f.y[32+b.y] & f.z[32+b.z];
    if (!Faces) mask &= f.canonical[b.w];
    return mask;
}

#if DIRECT_RING
inline bool nearRing(uint v, uint3 target, device const uint2* rows, device const packed_uint3* blocks) {
    const uint2 r = rows[v];
    device const uint* neighbors = reinterpret_cast<device const uint*>(blocks);
    for (uint j = r.x; j < r.y; ++j) {
        if (any(target == neighbors[j])) return true;
    }
    return false;
}
#endif

struct Best {
    uint indices[SIGNED_K];
    uint origIds[SIGNED_K];
    float distances[SIGNED_K];
    float radius2;
    float limit;
    uint worstOrig;
    uint worstSlot;

    inline void init(float r2) {
        radius2 = r2;
        limit = r2;
        worstOrig = FCD_INVALID_ID;
        worstSlot = 0u;
        #pragma unroll
        for (uint i = 0; i < SIGNED_K; ++i) {
            indices[i] = FCD_INVALID_ID;
            origIds[i] = FCD_INVALID_ID;
            distances[i] = r2;
        }
    }

    inline bool qualifies(float d2, uint origId) const {
        if (!(d2 < radius2)) return false;
        return d2 < limit || (d2 == limit && origId < worstOrig);
    }

    inline void record(uint target, uint origId, float d2) {
        if (!qualifies(d2, origId)) return;
        indices[worstSlot] = target;
        origIds[worstSlot] = origId;
        distances[worstSlot] = d2;
        uint ws = 0u;
        float wd = distances[0];
        uint wo = origIds[0];
        #pragma unroll
        for (uint i = 1; i < SIGNED_K; ++i) {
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

#if !DIRECT_RING
// Query the sorted per-owner exclusion/crease block row for a single target material index.
// Returns 0 = eligible non-local, 1 = eligible local crease, 2 = excluded (incident / earlier edge).
inline uint classifyRowBlock(uint matIdx, uint rowBegin, uint rowCount, device const packed_uint3* blocks) {
    const uint pkt = matIdx >> 5u;
    const uint bit = 1u << (matIdx & 31u);
    uint lo = 0u, hi = rowCount;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1u;
        const uint mp = blocks[rowBegin + mid].x;
        if (mp < pkt) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < rowCount && blocks[rowBegin + lo].x == pkt) {
        const uint3 blk = uint3(blocks[rowBegin + lo]);
        if (blk.y & bit) return 2u;
        if (blk.z & bit) return 1u;
    }
    return 0u;
}
#endif

template<bool Faces>
inline Geometry loadTarget(device const Geometry* geometry, uint j) {
    if (Faces) return geometry[j];
    device const float4* lines = reinterpret_cast<device const float4*>(geometry);
    const float4 a = lines[2*j], b = lines[2*j+1];
    return Geometry{a,b,b};
}

template<bool Faces>
inline void resolve(constant Params& p, device const packed_float3* xyz, device const uint4* items,
                    device const Geometry* geometry, device const Field* fine, device atomic_uint* counts,
                    device const Field* bands, device const uint* order, device const uint2* rows,
                    device const packed_uint3* blocks, device uint* firstID, device uint* secondID,
                    device const Field* outer, device const uint* bodies, uint i,
                    const thread uint* prior, uint priorCount, bool priorIsRawOrig,
                    device const uint* origToMat, thread uint* nextOut) {
    constexpr uint tag = 1u << 31;
    uint4 who;
    float3 a, b;
    if (Faces) {
        who = uint4(order[i]);
        a = b = float3(xyz[who.x]);
        if (!valid(a)) return;
    } else {
        items += p.nt;
        geometry += p.nt;
        fine += p.leafT;
        bands += p.bandsT;
        outer += p.outerT;
        who = items[i];
        const Geometry edge = loadTarget<false>(geometry,i);
        if (edge.b.w == 0.f) return;
        a = edge.a.xyz;
        b = edge.b.xyz;
    }
    const uint nItems = Faces ? p.nt : p.ne;
    const Box q = {min(a,b),max(a,b)};
    const float radius2 = p.radius * p.radius;
    Best best;
    best.init(radius2);
#if !DIRECT_RING
    const uint2 row = rows[Faces ? i : p.nv + i];
    uint cursor = row.x;
    const uint end = row.x + row.y;
#endif
    uint seedMat[SIGNED_K];
    uint seedCount = 0u;
    for (uint s = 0u; s < priorCount; ++s) {
        const uint raw = prior[s];
        if (raw == FCD_INVALID_ID) continue;
        uint j = 0u;
        bool close = false;
        if (priorIsRawOrig) {
            if (raw >= nItems) continue;
            if (!Faces && raw <= who.w) continue;
            j = origToMat[raw];
            if (j >= nItems) continue;
            // Deduplicate seeds before evaluating so duplicate seeds are never counted twice.
            bool dup = false;
            for (uint u = 0u; u < seedCount; ++u) {
                if (seedMat[u] == j) { dup = true; break; }
            }
            if (dup) continue;
#if DIRECT_RING
            const uint3 target = items[j].xyz;
            if (any(target == who.x) || any(target == who.y)) continue;
#if SIGNED_BODY == 1
            if (bodies[who.x] != bodies[target.x]) continue;
#elif SIGNED_BODY == 2
            if (bodies[who.x] == bodies[target.x]) continue;
#endif
            close = nearRing(who.x, target, rows, blocks) || (!Faces && nearRing(who.y, target, rows, blocks));
#else
#if SIGNED_BODY == 1
            if (bodies[who.x] != bodies[items[j].x]) continue;
#elif SIGNED_BODY == 2
            if (bodies[who.x] == bodies[items[j].x]) continue;
#endif
            const uint cls = classifyRowBlock(j, row.x, row.y, blocks);
            if (cls == 2u) continue;
            close = (cls == 1u);
#endif
        } else {
            j = raw & ~tag;
            close = (raw & tag) != 0u;
            bool dup = false;
            for (uint u = 0u; u < seedCount; ++u) {
                if (seedMat[u] == j) { dup = true; break; }
            }
            if (dup) continue;
        }
        seedMat[seedCount++] = j;
        const Geometry other = loadTarget<Faces>(geometry, j);
        if (other.b.w == 0.f) continue;
        const float d2 = Faces ? metric<true>(a,other.a.xyz,other.b.xyz,other.c.xyz)
                               : metric<false>(a,b,other.a.xyz,other.b.xyz);
        if ((!close || d2 < FCD_LOCAL_CREASE_R2))
            best.record(j | (close ? tag : 0u), items[j].w, d2);
    }

    const uint layers = Faces ? p.outerT : p.outerE;
    for (uint h = 0; h < layers; ++h) {
        uint parents = support<Faces>(outer[h],q,who.w,best.limit);
        uint cells = 0, members = 0, k = 0, g = 0, creases = 0;
        while (parents | cells | members) {
            if (!(cells | members)) {
                g = h*32 + take(parents);
                cells = support<Faces>(bands[g],q,who.w,best.limit);
            }
            if (!members && cells) {
                k = g*32 + take(cells);
                members = support<Faces>(fine[k],q,who.w,best.limit);
                if (seedCount > 0u) {
                    uint taken = 0u;
                    for (uint u = 0u; u < seedCount; ++u) {
                        if ((seedMat[u] >> 5u) == k) taken |= (1u << (seedMat[u] & 31u));
                    }
                    members &= ~taken;
                }
#if !DIRECT_RING
                // Both the support masks and the static row advance in
                // packet order. Each exclusion block is consumed once.
                while (cursor < end && blocks[cursor].x < k) ++cursor;
                creases = 0;
                if (cursor < end && blocks[cursor].x == k) {
                    const uint3 block = uint3(blocks[cursor++]);
                    members &= ~block.y;
                    creases = block.z;
                    if ((members & creases) && best.limit > FCD_LOCAL_CREASE_R2)
                        members &= ~creases | support<Faces>(fine[k],q,who.w,FCD_LOCAL_CREASE_R2);
                }
#endif
            }
            #pragma unroll
            for (uint n = 0; n < 2 && members; ++n) {
                const uint lane = take(members);
                const uint j = k*32 + lane;
                const Geometry other = loadTarget<Faces>(geometry,j);
                const uint targetOrig = as_type<uint>(other.a.w);
                if (!Faces && targetOrig <= who.w) continue;
#if DIRECT_RING
                const uint3 target = items[j].xyz;
                if (any(target == who.x) || any(target == who.y)) continue;
#endif
#if SIGNED_BODY == 1
                if (bodies[who.x] != bodies[items[j].x]) continue;
#elif SIGNED_BODY == 2
                if (bodies[who.x] == bodies[items[j].x]) continue;
#endif
                const float d2 = Faces ? metric<true>(a,other.a.xyz,other.b.xyz,other.c.xyz)
                                       : metric<false>(a,b,other.a.xyz,other.b.xyz);
                if (!best.qualifies(d2, targetOrig)) continue;
#if DIRECT_RING
                const bool local = nearRing(who.x,target,rows,blocks) || (!Faces && nearRing(who.y,target,rows,blocks));
#else
                const bool local = (creases & (1u << lane)) != 0;
#endif
                if (!local || d2 < FCD_LOCAL_CREASE_R2) best.record(j | (local ? tag : 0u), targetOrig, d2);
            }
        }
    }
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) nextOut[s] = best.indices[s];
#if SIGNED_MODE == 1
    // Fast discovery returns material labels to signedSeeds without emitting pairs.
    return;
#else
    uint n = 0u;
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) n += uint(best.indices[s] != FCD_INVALID_ID);
    if (n == 0u) return;
    const uint first = atomic_fetch_add_explicit(counts, n, memory_order_relaxed);
    const uint capacity = Faces ? p.capacityT : p.capacityE;
    uint written = 0u;
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) {
        if (best.indices[s] == FCD_INVALID_ID) continue;
        if (first + written < capacity) {
            firstID[first + written] = who.w;
            secondID[first + written] = best.origIds[s];
        }
        ++written;
    }
#endif
}

#if SIGNED_MODE == 1
// Four indirect grids: leaf bounds, two reductions, then seed queries.
// The preceding STNC motion check publishes one flag for the whole scene.
kernel void signedSchedule(device const uint* flags [[buffer(0)]],
                           constant uint& slot [[buffer(1)]],
                           constant uint4& sizes [[buffer(2)]],
                           device uint4* grids [[buffer(3)]]) {
    for (uint i = 0; i < 4; ++i)
        grids[i] = uint4(flags[slot] ? sizes[i] : 0u, 1u, 1u, 0u);
}

kernel void signedSeeds(constant Params& p [[buffer(0)]],
                        device const packed_float3* xyz [[buffer(1)]],
                        device const uint4* items [[buffer(2)]],
                        device const Geometry* geometry [[buffer(3)]],
                        device const Field* fine [[buffer(4)]],
                        device const Field* bands [[buffer(6)]],
                        device const uint* order [[buffer(7)]],
                        device const uint2* rows [[buffer(8)]],
                        device const packed_uint3* blocks [[buffer(9)]],
                        device uint* vtHints [[buffer(10)]],
                        device uint* eeHints [[buffer(11)]],
                        device float4* reference [[buffer(12)]],
                        device const uint* inverse [[buffer(13)]],
                        device const Field* outer [[buffer(14)]],
                        device const uint* bodies [[buffer(15)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.nv + p.ne) return;
    const bool face = tid < p.nv;
    const uint i = face ? tid : tid - p.nv;
    uint labels[SIGNED_K];
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) labels[s] = FCD_INVALID_ID;
    if (face)
        resolve<true>(p,xyz,items,geometry,fine,nullptr,bands,order,rows,blocks,nullptr,nullptr,
                      outer,bodies,i,nullptr,0u,false,nullptr,labels);
    else
        resolve<false>(p,xyz,items,geometry,fine,nullptr,bands,order,rows,blocks,nullptr,nullptr,
                       outer,bodies,i,nullptr,0u,false,nullptr,labels);

    // Signed order -> original IDs -> STNC order. Writes all K fresh hits per owner.
    const uint owner = face ? order[i] : items[p.nt + i].w;
    const uint edgeBase = p.nv + p.nt;
    const uint dst = inverse[(face ? 0u : edgeBase) + owner];
    device uint* outHints = (face ? vtHints : eeHints) + dst * SIGNED_K;
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) {
        if (labels[s] == FCD_INVALID_ID) {
            outHints[s] = FCD_INVALID_ID;
        } else {
            const uint target = items[(face ? 0u : p.nt) + (labels[s] & 0x7fffffffu)].w;
            outHints[s] = inverse[(face ? p.nv : edgeBase) + target];
        }
    }
    if (face) {
        reference[dst] = float4(float3(xyz[owner]), 0.f);
    }
}
#elif SIGNED_MODE == 2
kernel void signedExact(constant Params& p [[buffer(0)]],
                        device const packed_float3* xyz [[buffer(1)]],
                        device const uint4* items [[buffer(2)]],
                        device const Geometry* geometry [[buffer(3)]],
                        device const Field* fine [[buffer(4)]],
                        device atomic_uint* count [[buffer(5)]],
                        device const Field* bands [[buffer(6)]],
                        device const uint* order [[buffer(7)]],
                        device const uint2* rows [[buffer(8)]],
                        device const packed_uint3* blocks [[buffer(9)]],
                        device uint* vtV [[buffer(10)]], device uint* vtF [[buffer(11)]],
                        device uint* ee0 [[buffer(12)]], device uint* ee1 [[buffer(13)]],
                        device const Field* outer [[buffer(14)]], device const uint* bodies [[buffer(15)]],
                        device uint* stVtCand [[buffer(17)]],
                        device uint* stEeCand [[buffer(18)]],
                        device const uint* inverse [[buffer(19)]],
                        device const uint* origToMat [[buffer(20)]],
                        device const uint* stFacePerm [[buffer(21)]],
                        device const uint* stEdgePerm [[buffer(22)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.nv + p.ne) return;
    const bool face = tid < p.nv;
    const uint i = face ? tid : tid - p.nv;
    const uint ownerOrig = face ? order[i] : items[p.nt + i].w;
    const uint edgeBase = p.nv + p.nt;
    const uint stOwner = inverse[(face ? 0u : edgeBase) + ownerOrig];
    device uint* stRow = (face ? stVtCand : stEeCand) + stOwner * SIGNED_K;
    const uint nTargets = face ? p.nt : p.ne;

    // Gather STNC proposals and map to original target IDs.
    uint seeds[SIGNED_K];
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) {
        const uint stTarget = stRow[s];
        if (stTarget >= nTargets) {
            seeds[s] = FCD_INVALID_ID;
        } else if (p.stRemap != 0u) {
            seeds[s] = face ? stFacePerm[stTarget] : stEdgePerm[stTarget];
        } else {
            seeds[s] = stTarget;
        }
    }

    uint next[SIGNED_K];
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) next[s] = FCD_INVALID_ID;
    if (face)
        resolve<true>(p,xyz,items,geometry,fine,count,bands,order,rows,blocks,vtV,vtF,
                      outer,bodies,i,seeds,SIGNED_K,true,origToMat,next);
    else
        resolve<false>(p,xyz,items,geometry,fine,count+1,bands,order,rows,blocks,ee0,ee1,
                       outer,bodies,i,seeds,SIGNED_K,true,origToMat + p.nt,next);

    // Feed exact traversal winners directly back into STNC (mapped to STNC order).
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) {
        if (next[s] == FCD_INVALID_ID) {
            stRow[s] = FCD_INVALID_ID;
        } else {
            const uint targetOrig = items[(face ? 0u : p.nt) + (next[s] & 0x7fffffffu)].w;
            stRow[s] = inverse[(face ? p.nv : edgeBase) + targetOrig];
        }
    }
}
#else
kernel void signedQuery(constant Params& p [[buffer(0)]],
                        device const packed_float3* xyz [[buffer(1)]],
                        device const uint4* items [[buffer(2)]],
                        device const Geometry* geometry [[buffer(3)]],
                        device const Field* fine [[buffer(4)]],
                        device atomic_uint* count [[buffer(5)]],
                        device const Field* bands [[buffer(6)]],
                        device const uint* order [[buffer(7)]],
                        device const uint2* rows [[buffer(8)]],
                        device const packed_uint3* blocks [[buffer(9)]],
                        device uint* vtV [[buffer(10)]], device uint* vtF [[buffer(11)]],
                        device uint* ee0 [[buffer(12)]], device uint* ee1 [[buffer(13)]],
                        device const Field* outer [[buffer(14)]], device const uint* bodies [[buffer(15)]],
                        device uint* retained [[buffer(17)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.nv + p.ne) return;
    uint prior[SIGNED_K];
    uint next[SIGNED_K];
    #pragma unroll
    for (uint s = 0; s < SIGNED_K; ++s) {
        prior[s] = (p.reuse == 2u) ? retained[tid * SIGNED_K + s] : FCD_INVALID_ID;
        next[s] = FCD_INVALID_ID;
    }
    const uint priorCount = (p.reuse == 2u) ? SIGNED_K : 0u;
    if (tid < p.nv)
        resolve<true>(p,xyz,items,geometry,fine,count,bands,order,rows,blocks,vtV,vtF,
                      outer,bodies,tid,prior,priorCount,false,nullptr,next);
    else
        resolve<false>(p,xyz,items,geometry,fine,count+1,bands,order,rows,blocks,ee0,ee1,
                       outer,bodies,tid-p.nv,prior,priorCount,false,nullptr,next);
    if (p.reuse != 0u) {
        #pragma unroll
        for (uint s = 0; s < SIGNED_K; ++s) retained[tid * SIGNED_K + s] = next[s];
    }
}
#endif
