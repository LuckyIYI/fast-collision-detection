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
    int exponent;
    frexp(max(m.x, max(m.y, m.z)), exponent);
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
    const Real s = dot(cross(w, v), n) * scale, t = dot(cross(w, u), n) * scale;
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

struct Params {
    uint nv, nt, ne, leafT, leafE, bandsT, bandsE, outerT;
    uint outerE, preserve, capacityT, capacityE;
    float radius;
    uint reuse; // 0 disabled, 1 write only after reset, 2 recheck and write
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

// One workgroup owns one 32-bit word. Explicit workgroup barriers keep
// the representation independent of the number of lanes in a SIMD group.
inline void expose(device Field& field, float4 low, float4 high, bool live,
                   threadgroup Shared& s, uint i) {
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
    const float4 origin = s.lo[0], upper = s.hi[0];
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
    // Exchange one bit of the threshold with one bit of the label at
    // each step. Alternating banks prevent loads racing the next store.
    const uint keep[5] = {0x55555555u,0x33333333u,0x0f0f0f0fu,0x00ff00ffu,0x0000ffffu};
    #pragma unroll
    for (uint j = 0; j < 5; ++j) {
        const uint k = (j & 1u) * 32;
        const uint bit = 1u << j;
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
                          uint lane [[thread_index_in_threadgroup]]) {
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
           good && i < n,s,lane);
}

kernel void signedCombine(constant Params& p [[buffer(0)]],
                          device const Field* fine [[buffer(4)]],
                          device Field* bands [[buffer(6)]],
                          device Field* outer [[buffer(14)]],
                          constant uint& level [[buffer(16)]],
                          uint g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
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
    expose(output[g],child.origin,child.upper,i<n,s,lane);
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
    uint4 indices;
    float4 distances;
    float limit;
};
inline void record(thread Best& best, uint target, float d2) {
    const float4 a = best.distances;
    const uint slot = a.x == best.limit ? 0u : a.y == best.limit ? 1u : a.z == best.limit ? 2u : 3u;
    best.indices[slot] = target;
    best.distances[slot] = d2;
    best.limit = max(max(best.distances.x,best.distances.y),max(best.distances.z,best.distances.w));
}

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
                    uint4 prior, thread uint4& next) {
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
    const Box q = {min(a,b),max(a,b)};
    const float radius2 = p.radius * p.radius;
    Best best{uint4(FCD_INVALID_ID),float4(radius2),radius2};
#if !DIRECT_RING
    const uint2 row = rows[Faces ? i : p.nv + i];
    uint cursor = row.x;
    const uint end = row.x + row.y;
#endif
    // The tag belongs to the immutable one-ring relation. The distance
    // and the rank of every retained label are recomputed at this pose.
    constexpr uint tag = 1u << 31;
    const uint4 indices = prior & ~tag;
    if (p.reuse == 2u) {
        for (uint j = 0; j < 4 && prior[j] != FCD_INVALID_ID; ++j) {
            const Geometry other = loadTarget<Faces>(geometry, indices[j]);
            const float d2 = Faces ? metric<true>(a,other.a.xyz,other.b.xyz,other.c.xyz)
                                   : metric<false>(a,b,other.a.xyz,other.b.xyz);
            const bool close = (prior[j] & tag) != 0;
            if (other.b.w != 0.f && d2 < best.limit && (!close || d2 < FCD_LOCAL_CREASE_R2))
                record(best,prior[j],d2);
        }
    }
    const uint4 packets = indices >> 5u;
    const uint4 flags = uint4(1u) << (indices & 31u);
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
                if (p.reuse == 2u) {
                    const uint4 taken = select(uint4(0),flags,packets == k);
                    members &= ~(taken.x | taken.y | taken.z | taken.w);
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
                if (!Faces && as_type<uint>(other.a.w) <= who.w) continue;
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
                if (!(d2 < best.limit)) continue;
#if DIRECT_RING
                const bool local = nearRing(who.x,target,rows,blocks) || (!Faces && nearRing(who.y,target,rows,blocks));
#else
                const bool local = (creases & (1u << lane)) != 0;
#endif
                if (!local || d2 < FCD_LOCAL_CREASE_R2) record(best,j | (local ? tag : 0u),d2);
            }
        }
    }
    next = best.indices;
    const uint n = uint(dot(float4(best.indices != uint4(FCD_INVALID_ID)),float4(1.f)));
    if (n == 0) return;
    const uint first = atomic_fetch_add_explicit(counts,n,memory_order_relaxed);
    const uint capacity = Faces ? p.capacityT : p.capacityE;
    for (uint j = 0; j < n && first+j < capacity; ++j) {
        firstID[first+j] = who.w;
        secondID[first+j] = items[best.indices[j] & ~tag].w;
    }
}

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
                        device uint4* retained [[buffer(17)]],
                        uint tid [[thread_position_in_grid]]) {
    const uint4 prior = p.reuse == 2u ? retained[tid] : uint4(FCD_INVALID_ID);
    uint4 next = uint4(FCD_INVALID_ID);
    if (tid < p.nv)
        resolve<true>(p,xyz,items,geometry,fine,count,bands,order,rows,blocks,vtV,vtF,outer,bodies,tid,prior,next);
    else
        resolve<false>(p,xyz,items,geometry,fine,count+1,bands,order,rows,blocks,ee0,ee1,outer,bodies,tid-p.nv,prior,next);
    if (p.reuse != 0u) retained[tid] = next;
}
