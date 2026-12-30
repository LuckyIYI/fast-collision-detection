// Bounded bitset search for unfiltered, unremapped positive-stride K4 self queries.
// Host limits: 8..512 faces, <=512 vertices and <=512 edges. Full groups
// of 128 threads, 32-wide SIMD, and two independent queries per SIMD group.
#if FCD_ST_TOP_K == 4
inline float4 stSmallPoint(device const float* pos, uint id) {
    return float4(readV3(pos, id), as_type<float>(id));
}

kernel void st_small_pack(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* edges [[buffer(3)]],
    device StFaceGeo* fg [[buffer(4)]],
    device StEdgeGeo* eg [[buffer(5)]],
    device float4* prev [[buffer(6)]],
    device atomic_uint* counts [[buffer(7)]],
    device atomic_uint* flags [[buffer(8)]],
    device atomic_uint* indirect [[buffer(9)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < 2u && !(u.doHash & FCD_ST_FLAG_PRESERVE_COUNTERS))
        atomic_store_explicit(counts + i, 0u, memory_order_relaxed);
    if (i < 8u) atomic_store_explicit(flags + i, 0u, memory_order_relaxed);
    // Keep the y,z dimensions of both indirect dispatch records at one.
    if (i < 2u) atomic_store_explicit(indirect + i*4u, 0u, memory_order_relaxed);
    if (i < u.vertexCount) prev[i] = float4(readV3(pos,i), 0.0f);
    if (i < u.faceCount) {
        fg[i].a = stSmallPoint(pos,faces[3u*i]);
        fg[i].b = stSmallPoint(pos,faces[3u*i+1u]);
        fg[i].c = stSmallPoint(pos,faces[3u*i+2u]);
    }
    if (i < u.edgeCount) {
        eg[i].p0 = stSmallPoint(pos,edges[2u*i]);
        eg[i].p1 = stSmallPoint(pos,edges[2u*i+1u]);
    }
}

struct StSmallAxis {
    uint axis;
    float origin;
    float scale;
};

inline int stSmallBin(float x, StSmallAxis grid) {
    return int(clamp((x - grid.origin) * grid.scale, 0.0f, 31.0f));
}

// Fixed-order sample reduction, independent of atomic scheduling. Thin
// projections are preferred. Clamp samples outside the domain to end slabs.
inline StSmallAxis stSmallProject(uint i, constant StMetalParams& u,
                                  device const StFaceGeo* fg) {
    StSmallAxis g = {0u, 0.0f, 0.0f};
    if (u.faceCount <= 16u) return g;
    StFaceGeo f = fg[(i * u.faceCount) >> 5u];
    float3 lo = min(f.a.xyz,min(f.b.xyz,f.c.xyz));
    float3 hi = max(f.a.xyz,max(f.b.xyz,f.c.xyz));
    float3 widths = hi - lo;
    for (ushort k = 16; k > 0; k >>= 1) {
        lo.x = min(lo.x,simd_shuffle_xor(lo.x,k));
        lo.y = min(lo.y,simd_shuffle_xor(lo.y,k));
        lo.z = min(lo.z,simd_shuffle_xor(lo.z,k));
        hi.x = max(hi.x,simd_shuffle_xor(hi.x,k));
        hi.y = max(hi.y,simd_shuffle_xor(hi.y,k));
        hi.z = max(hi.z,simd_shuffle_xor(hi.z,k));
        widths.x += simd_shuffle_xor(widths.x,k);
        widths.y += simd_shuffle_xor(widths.y,k);
        widths.z += simd_shuffle_xor(widths.z,k);
    }
    float best = 3.0f;
    for (uint a = 0u; a < 3u; ++a) {
        float span = hi[a] - lo[a];
        if (!(span > 1.0e-15f) || (as_type<uint>(span) & 0x7f800000u) == 0x7f800000u) continue;
        float cost = widths[a] / span;
        if (span > 4.0f*u.queryRadius) cost *= 0.125f;
        if (cost < best) {
            best = cost; g.axis = a; g.origin = lo[a]; g.scale = 32.0f/span;
        }
    }
    return g;
}

// A candidate has a fixed word and bit, even in an entirely full slab.
// The EE direction constraint is applied in caller order (no remapping).
inline uint stSmallMask(threadgroup atomic_uint* bits, uint sub, int a, int b) {
    uint mask = 0u;
    for (int j = a; j <= b; ++j)
        mask |= atomic_load_explicit(bits + uint(j)*16u + sub, memory_order_relaxed);
    return mask;
}

inline float stSmallExtent(float d, float r2, float lo, float hi) {
    uint hits = d < r2 ? 1u : 0u;
    float upper = hits ? d : 0.0f;
    for (ushort k = 1; k < 16; k <<= 1) {
        hits += simd_shuffle_xor(hits,k);
        upper = max(upper,simd_shuffle_xor(upper,k));
    }
    float r = sqrt(hits >= 4u ? upper : r2);
    return r + (0x1p-18f * (max(abs(lo),abs(hi)) + r) + 0x1p-60f);
}

// Preserve the local marker while merging VT rows. Each ID occurs in
// exactly one lane. Only the winning lane advances its local list.
inline uint4 stSmallMerge(uint4 ids, float4 distances, uint4 localFlags) {
    uint4 result = uint4(INVALID_ID);
    for (uint rank = 0; rank < 4; ++rank) {
        uint best = ids.x | (localFlags.x << 31u);
        float d = distances.x;
        for (ushort k = 1; k < 16; k <<= 1) {
            uint other = simd_shuffle_xor(best,k);
            float dist = simd_shuffle_xor(d,k);
            if (dist < d || (dist == d && (other & 0x7fffffffu) < (best & 0x7fffffffu))) {
                best = other; d = dist;
            }
        }
        result[rank] = best;
        if (best != INVALID_ID && ids.x == (best & 0x7fffffffu)) {
            ids = uint4(ids.yzw,INVALID_ID);
            distances = float4(distances.yzw,distances.w);
            localFlags = uint4(localFlags.yzw,0u);
        }
    }
    return result;
}

inline uint stSmallRaw(uint id) {
    return id == INVALID_ID ? INVALID_ID : id & 0x7fffffffu;
}

kernel void st_small_pairs(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* adj [[buffer(2)]],
    device const StFaceGeo* fg [[buffer(3)]],
    device const StEdgeGeo* eg [[buffer(4)]],
    device uint* vtOut [[buffer(5)]],
    device uint* eeOut [[buffer(6)]],
    device uint* vtRevIn [[buffer(7)]],
    device uint* vtRevOut [[buffer(8)]],
    device uint* eeRevIn [[buffer(9)]],
    device uint* eeRevOut [[buffer(10)]],
    device atomic_uint* counts [[buffer(11)]],
    device uint* vv [[buffer(12)]],
    device uint* vf [[buffer(13)]],
    device uint* e0 [[buffer(14)]],
    device uint* e1 [[buffer(15)]],
    uint block [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tid = 32u * sg + lane;
    threadgroup atomic_uint bits[512];
    threadgroup StSmallAxis axisInfo;
    uint nv = (u.vertexCount + 7u) / 8u;
    bool vt = block < nv;
    uint q = 8u * (vt ? block : block - nv) + (tid >> 4u);
    uint sub = tid & 15u;
    uint n = vt ? u.faceCount : u.edgeCount;
    bool valid = q < (vt ? u.vertexCount : u.edgeCount);
    for (uint i = tid; i < 512u; i += 128u)
        atomic_store_explicit(&bits[i],0u,memory_order_relaxed);
    if (tid < 32u) {
        StSmallAxis g = stSmallProject(tid,u,fg);
        if (tid == 0u) axisInfo = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    StSmallAxis grid = axisInfo;
    uint ax = grid.axis;
    if (grid.scale > 0.0f) {
        for (uint i = tid; i < n; i += 128u) {
            float x = vt ? fg[i].a[ax] : eg[i].p0[ax];
            float y = vt ? fg[i].b[ax] : eg[i].p1[ax];
            float z = vt ? fg[i].c[ax] : y;
            int j0 = stSmallBin(min(x,min(y,z)),grid);
            int j1 = stSmallBin(max(x,max(y,z)),grid);
            uint bit = 1u << (i >> 4u);
            for (int j = j0; j <= j1; ++j)
                atomic_fetch_or_explicit(&bits[uint(j)*16u + (i & 15u)],bit,memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // No lane returns early. The reductions include padded queries.
    float r2 = u.queryRadius * u.queryRadius;
    StVtTop tv; tv.init(r2);
    StTop te; te.init(r2);
    DirectNeighbors r0 = {uint4(INVALID_ID),uint4(INVALID_ID)};
    DirectNeighbors r1 = r0;
    float3 p = float3(0.0f), endPoint = float3(0.0f);
    uint v0 = 0u, v1 = 0u;
    if (valid && vt) {
        p = readV3(pos,q); endPoint = p;
        r0 = loadVertAdj8(adj,q);
    } else if (valid) {
        StEdgeGeo edge = eg[q];
        p = edge.p0.xyz; endPoint = edge.p1.xyz;
        v0 = as_type<uint>(edge.p0.w); v1 = as_type<uint>(edge.p1.w);
        r0 = loadVertAdj8(adj,v0); r1 = loadVertAdj8(adj,v1);
    }
    float3 delta = endPoint - p;
    float len = dot(delta,delta);
    float inv = len >= 0x1p-126f ? 1.0f/len : 0.0f;
    float3 lo = min(p,endPoint), hi = max(p,endPoint);
    int a = max(0,stSmallBin(lo[ax],grid)-1);
    int b = min(31,stSmallBin(hi[ax],grid)+1);
    uint lower = vt ? 0u : q+1u;
    uint skip = lower > sub ? (lower-sub+15u) >> 4u : 0u;
    // The last EE owner can exhaust all 32 bits of its lane.
    uint unseen = skip < 32u ? ((~0u) << skip) : 0u;
    uint items = n > sub ? (n - sub + 15u) >> 4u : 0u;
    // A dense pass can also have exactly 32 valid IDs per lane.
    uint direct = items < 32u ? ((1u << items) - 1u) : ~0u;
    uint mask = grid.scale > 0.0f ? stSmallMask(bits,sub,a,b) : direct;
    for (uint pass = 0u; pass < 2u; ++pass) {
        mask &= unseen;
        unseen &= ~mask;
        while (valid && mask != 0u) {
            uint i = sub + 16u * uint(ctz(mask));
            mask &= mask-1u;
            // This specialization has no remap and no body filter. The
            // bound topology pointer fills the unused const arguments.
            if (vt) evalFaceCand(q,p,r0,i,fg,adj,tv);
            else evalEdgeCand(q,v0,v1,p,delta,len,inv,lo,hi,r0,r1,i,eg,adj,adj,te);
        }
        if (pass != 0u || grid.scale == 0.0f) break;
        float extent = stSmallExtent(vt ? tv.d0 : te.d0,r2,lo[ax],hi[ax]);
        int left = stSmallBin(lo[ax]-extent,grid);
        int right = stSmallBin(hi[ax]+extent,grid);
        mask = stSmallMask(bits,sub,left,a-1) | stSmallMask(bits,sub,b+1,right);
    }

    uint id = INVALID_ID;
    uint slot = q*4u + sub;
    if (vt) {
        uint4 w = stSmallMerge(uint4(tv.id0,tv.id1,tv.id2,tv.id3),
                               float4(tv.d0,tv.d1,tv.d2,tv.d3),
                               uint4(uint(tv.l0),uint(tv.l1),uint(tv.l2),uint(tv.l3)));
        tv.id0 = stSmallRaw(w.x); tv.id1 = stSmallRaw(w.y);
        tv.id2 = stSmallRaw(w.z); tv.id3 = stSmallRaw(w.w);
        tv.l0 = w.x != INVALID_ID && (w.x >> 31u) != 0u;
        tv.l1 = w.y != INVALID_ID && (w.y >> 31u) != 0u;
        tv.l2 = w.z != INVALID_ID && (w.z >> 31u) != 0u;
        tv.l3 = w.w != INVALID_ID && (w.w >> 31u) != 0u;
        tv.promoteNonLocal();
        if (valid && sub < 4u) {
            id = uint4(tv.id0,tv.id1,tv.id2,tv.id3)[sub];
            vtOut[slot] = id;
            vtRevIn[slot] = INVALID_ID; vtRevOut[slot] = INVALID_ID;
        }
    } else {
        uint4 w = stSmallMerge(uint4(te.id0,te.id1,te.id2,te.id3),
                               float4(te.d0,te.d1,te.d2,te.d3),uint4(0u));
        if (valid && sub < 4u) {
            id = w[sub];
            eeOut[slot] = id;
            eeRevIn[slot] = INVALID_ID; eeRevOut[slot] = INVALID_ID;
        }
    }
    uint emit = (id != INVALID_ID && (vt || id > q) && !(u.doHash & FCD_ST_FLAG_NO_EMIT)) ? 1u : 0u;
    uint total = simd_sum(emit);
    uint baseOffset = 0u;
    if (lane == 0u && total > 0u)
        baseOffset = atomic_fetch_add_explicit(&counts[vt ? 0u : 1u],total,memory_order_relaxed);
    uint dst = simd_broadcast_first(baseOffset) + simd_prefix_exclusive_sum(emit);
    if (emit != 0u && dst < (vt ? u.maxVtPairs : u.maxEePairs)) {
        if (vt) { vv[dst] = q; vf[dst] = id; }
        else { e0[dst] = q; e1[dst] = id; }
    }
}
#endif
