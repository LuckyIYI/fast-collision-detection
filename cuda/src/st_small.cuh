// Full small-mesh search needs current geometry only. Clear the cached
// hash and long-edge state instead of building two unused proposal lists.
// Positions and previous positions are the same snapshot on every step.
__global__ void st_small_pack_kernel(StCudaParams u, const float* pos,
    const uint32_t* faces, const uint32_t* edges, StFaceGeo* fg, StEdgeGeo* eg,
    float4* prev, uint32_t* counts, uint32_t* flags, uint32_t* longs) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2) counts[i] = 0;
    if (i < ST_HASH_STATE_WORDS) flags[i] = 0;
    if (i < 4) longs[i] = 0;
    auto point = [&](unsigned v) {
        float3 p = readV3(pos,v);
        return make_float4(p.x,p.y,p.z,__uint_as_float(v));
    };
    if (i < u.vertexCount) {
        float3 p = readV3(pos,i);
        prev[i] = make_float4(p.x,p.y,p.z,0.f);
    }
    if (i < u.faceCount) {
        fg[i].a = point(faces[3*i]);
        fg[i].b = point(faces[3*i+1]);
        fg[i].c = point(faces[3*i+2]);
    }
    if (i < u.edgeCount) {
        eg[i].p0 = point(edges[2*i]);
        eg[i].p1 = point(edges[2*i+1]);
    }
}

// Each block handles eight queries. Within a query each of the
// sixteen lanes owns a word with 32 fixed IDs (stride 16).
// OR is order independent and never overflows for <=512 primitives.
struct SmallSlabs {
    static constexpr unsigned bins = 32;
    static constexpr unsigned lanes = 16;
    static constexpr unsigned capacity = lanes * 32;
    uint32_t bits[bins][lanes];
    int axis;
    float origin, scale;

    __device__ static float coord(float3 p, int k) {
        return k == 0 ? p.x : k == 1 ? p.y : p.z;
    }

    __device__ int bin(float x) const {
        return __float2int_rd(fminf(31.f, fmaxf(0.f, (x - origin) * scale)));
    }

    // Sampled bounds affect selectivity only. Outliers saturate into
    // the end bins. Always reduce the same samples in the same order.
    __device__ void project(unsigned n, float radius, const StFaceGeo* faces) {
        unsigned i = threadIdx.x;
        if (i < 32) {
            StFaceGeo f = faces[(i * n) >> 5];
            float3 a = make_float3(f.a.x, f.a.y, f.a.z);
            float3 b = make_float3(f.b.x, f.b.y, f.b.z);
            float3 c = make_float3(f.c.x, f.c.y, f.c.z);
            float3 lo = f3_min(a, f3_min(b,c)), hi = f3_max(a, f3_max(b,c));
            float3 sum = f3_sub(hi, lo);
            #pragma unroll
            for (int j = 16; j; j >>= 1) {
                lo.x = fminf(lo.x, __shfl_down_sync(0xffffffffu, lo.x, j));
                lo.y = fminf(lo.y, __shfl_down_sync(0xffffffffu, lo.y, j));
                lo.z = fminf(lo.z, __shfl_down_sync(0xffffffffu, lo.z, j));
                hi.x = fmaxf(hi.x, __shfl_down_sync(0xffffffffu, hi.x, j));
                hi.y = fmaxf(hi.y, __shfl_down_sync(0xffffffffu, hi.y, j));
                hi.z = fmaxf(hi.z, __shfl_down_sync(0xffffffffu, hi.z, j));
                sum.x += __shfl_down_sync(0xffffffffu, sum.x, j);
                sum.y += __shfl_down_sync(0xffffffffu, sum.y, j);
                sum.z += __shfl_down_sync(0xffffffffu, sum.z, j);
            }
            if (!i) {
                float best = 3.f; // dense projections use a direct scan
                int k = 0;
                float factor = 0.f;
                for (int a = 0; a < 3; ++a) {
                    float span = coord(hi,a) - coord(lo,a);
                    if (!(span > 1.e-15f && isfinite(span))) continue;
                    float cost = coord(sum,a) / span;
                    if (span > 4.f * radius) cost *= 0.125f;
                    if (cost < best) {
                        best = cost;
                        k = a;
                        factor = 32.f / span;
                    }
                }
                axis = k;
                origin = coord(lo,k);
                scale = factor;
            }
        }
    }

    __device__ void build(bool vt, const StCudaParams& u, const StFaceGeo* faces, const StEdgeGeo* edges) {
        for (unsigned i = threadIdx.x; i < bins * lanes; i += blockDim.x)
            bits[i / lanes][i % lanes] = 0;
        if (u.faceCount <= 16) {
            if (!threadIdx.x) scale = 0.f;
        } else {
            project(u.faceCount,u.queryRadius,faces);
        }
        __syncthreads();
        if (scale == 0.f) return;
        unsigned n = vt ? u.faceCount : u.edgeCount;
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x) {
            float4 p = vt ? faces[i].a : edges[i].p0;
            float4 q = vt ? faces[i].b : edges[i].p1;
            float a = coord(make_float3(p.x,p.y,p.z),axis);
            float b = coord(make_float3(q.x,q.y,q.z),axis);
            float lo = fminf(a,b), hi = fmaxf(a,b);
            if (vt) {
                float4 r = faces[i].c;
                float c = coord(make_float3(r.x,r.y,r.z),axis);
                lo = fminf(lo,c);
                hi = fmaxf(hi,c);
            }
            unsigned w = i & 15u;
            unsigned bit = 1u << (i >> 4);
            int end = bin(hi);
            for (int j = bin(lo); j <= end; ++j) atomicOr(&bits[j][w], bit);
        }
        __syncthreads();
    }

    // Each lane's winner is a different primitive. If at least four
    // lanes have a hit, their maximum bounds the true fourth distance.
    // Otherwise extend by the original query radius.
    template<class Top, class Visit>
    __device__ void search(float3 lo, float3 hi, unsigned n, unsigned lower, float r2,
                           Top& top, Visit visit) const {
        unsigned sub = threadIdx.x & 15u;
        if (scale == 0.f) {
            unsigned first = lower + ((sub - lower) & 15u);
            for (unsigned i = first; i < n; i += 16) visit(i);
            return;
        }
        float l = coord(lo,axis), h = coord(hi,axis);
        int a = max(0,bin(l)-1), b = min(31,bin(h)+1);
        unsigned skip = lower > sub ? (lower - sub + 15u) >> 4 : 0;
        // A final EE owner can have no higher-numbered edge in this lane.
        unsigned unseen = skip < 32u ? (~0u << skip) : 0u;
        unsigned mask = 0;
        for (int j = a; j <= b; ++j) mask |= bits[j][sub];
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            mask &= unseen;
            unseen &= ~mask;
            while (mask) {
                unsigned i = sub + 16u * (__ffs(mask) - 1);
                mask &= mask - 1;
                visit(i);
            }
            if (pass) break;
            bool hit = top.d0 < r2;
            unsigned any = __ballot_sync(0xffffffffu,hit);
            int count = __popc((any >> (threadIdx.x & 16u)) & 0xffffu);
            float upper = hit ? top.d0 : 0.f;
            #pragma unroll
            for (int k = 1; k < 16; k *= 2)
                upper = fmaxf(upper,__shfl_xor_sync(0xffffffffu,upper,k));
            float r = sqrtf(count >= 4 ? upper : r2);
            r += 0x1p-18f * (fmaxf(fabsf(l),fabsf(h)) + r) + 0x1p-60f;
            int left = bin(l-r), right = bin(h+r);
            for (int j = left; j < a; ++j) mask |= bits[j][sub];
            for (int j = b+1; j <= right; ++j) mask |= bits[j][sub];
        }
    }
};

// Only final IDs are consumed by the emit path.
template<bool VT, class Top>
__device__ void mergeSmall(Top& top) {
    Top cur = top;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned id = cur.id0;
        float d = cur.d0;
        #pragma unroll
        for (int k = 1; k < 16; k *= 2) {
            unsigned b = __shfl_xor_sync(0xffffffffu,id,k);
            float s = __shfl_xor_sync(0xffffffffu,d,k);
            if (betterCand<VT>(s,b,d,id)) { id=b; d=s; }
        }
        if (i == 0) top.id0 = id;
        if (i == 1) top.id1 = id;
        if (i == 2) top.id2 = id;
        if (i == 3) top.id3 = id;
        if (i < 3 && cur.id0 == id) {
            cur.id0=cur.id1; cur.id1=cur.id2; cur.id2=cur.id3;
            cur.d0=cur.d1; cur.d1=cur.d2; cur.d2=cur.d3;
        }
    }
}

template<int kAdj>
__global__ void st_small_pairs_kernel(
    StCudaParams u, unsigned vtBlocks, const float* pos,
    const void* adj, const StFaceGeo* faces, const StEdgeGeo* edges,
    uint32_t* vtOut, uint32_t* eeOut, uint32_t* vtRevIn, uint32_t* vtRevOut,
    uint32_t* eeRevIn, uint32_t* eeRevOut,
    uint32_t* counts, uint32_t* vv, uint32_t* vf, uint32_t* e0, uint32_t* e1
) {
    bool vt = blockIdx.x < vtBlocks;
    unsigned q = 8u * (vt ? blockIdx.x : blockIdx.x - vtBlocks) + (threadIdx.x >> 4);
    unsigned sub = threadIdx.x & 15u;
    unsigned slot = q * 4 + sub;
    bool valid = q < (vt ? u.vertexCount : u.edgeCount);
    float r2 = u.queryRadius * u.queryRadius;
    __shared__ SmallSlabs slabs;
    slabs.build(vt, u, faces, edges);
    uint32_t id = INVALID_ID, owner = q;
    if (vt) {
        StVtTop top;
        top.init(r2);
        RingCache<kAdj> ring;
        ring.initInvalid();
        float3 p = make_float3(0,0,0);
        if (valid) {
            p = readV3(pos,q);
            ring.load(adj,q);
        }
        slabs.search(p,p,u.faceCount,0,r2,top,[&](unsigned f) {
            if (valid) evalFaceCand<kAdj>(u,q,p,ring,adj,f,faces,top);
        });
        mergeSmall<true>(top);
        if (valid && sub < 4) {
            top.promoteNonLocal();
            id = top.slotPacked(sub);
            if (id != INVALID_ID) id &= ID_MASK;
            vtOut[slot] = id;
            vtRevIn[slot] = vtRevOut[slot] = INVALID_ID;
        }
    } else {
        StEeTop top;
        top.init(r2);
        RingCache<kAdj> a0, a1;
        a0.initInvalid();
        a1.initInvalid();
        float3 p = make_float3(0,0,0), end = p;
        unsigned v0 = 0, v1 = 0;
        if (valid) {
            float4 a = edges[q].p0, b = edges[q].p1;
            p = make_float3(a.x,a.y,a.z);
            end = make_float3(b.x,b.y,b.z);
            v0 = __float_as_uint(a.w);
            v1 = __float_as_uint(b.w);
            a0.load(adj,v0);
            a1.load(adj,v1);
        }
        float3 d = f3_sub(end,p);
        float3 lo = f3_min(p,end), hi = f3_max(p,end);
        float len = f3_dot(d,d);
        float inv = len >= 0x1p-126f ? 1.f / len : 0.f;
        slabs.search(lo,hi,u.edgeCount,q+1,r2,top,[&](unsigned e) {
            if (valid) evalEdgeCand<kAdj,false>(u,q,owner,v0,v1,p,d,len,inv,lo,hi,
                a0,a1,adj,e,edges,nullptr,top);
        });
        mergeSmall<false>(top);
        if (valid && sub < 4) {
            id = top.slotId(sub);
            eeOut[slot] = id;
            eeRevIn[slot] = eeRevOut[slot] = INVALID_ID;
        }
    }
    uint32_t dst = 0;
    bool emit = id != INVALID_ID && (vt || id > owner) && !(u.doHash & FCD_ST_FLAG_NO_EMIT);
    warpReserveSlots(emit ? 1u : 0u, counts + !vt, dst);
    if (emit && dst < (vt ? u.maxVtPairs : u.maxEePairs)) {
        (vt ? vv : e0)[dst] = owner;
        (vt ? vf : e1)[dst] = id;
    }
}
