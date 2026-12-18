// Exact fourth-slot VT lookup. One small hierarchy over a fixed rest-pose face order.
// The output is for the solver. Hash's temporal and reverse hint tables are untouched.
#include "fcd_internal.cuh"
using namespace fcd;

struct Scene4 {
    const float3 *rest, *pos;
    const int3 *faces;
    const int *component, *adj;
    int n, f, stride;
    float r2;
};
__device__ inline bool near4(const Scene4 &s, int u, int v) {
    const int *a = s.adj + u * s.stride;
    for (int k = 0; k < s.stride; ++k) {
        if (a[k] == v)
            return true;
        if (a[k] < 0)
            break;
    }
    return false;
}

template <bool QuickReject = false>
__device__ inline bool exterior(const Scene4 &s, int u, int t) {
    int3 f = s.faces[t];
    if (s.component[u] != s.component[f.x])
        return true;
    if constexpr (QuickReject) {
        // One rest vertex well inside the radius certifies that the face is local.
        float3 d = f3_sub(s.rest[f.x], s.rest[u]);
        if (f3_dot(d, d) < s.r2 * 0.9999f)
            return false;
    }
    return fcd_tri_dist_sq_branchless(s.rest[f.x], s.rest[f.y], s.rest[f.z], s.rest[u]) >= s.r2;
}
namespace fast4 {
constexpr unsigned ALL = 0xffffffffu;
struct Box {
    float3 lo, hi;
};
struct Index {
    const int4 *faces;
    Box *leaves;
    Box *roots;
    int *hints;
    int rootsN;
};
template <int Width> __device__ inline Box reduce(Box b) {
#pragma unroll
    for (int step = Width / 2; step; step >>= 1) {
#define SHRINK(X, FN) X = FN(X, __shfl_down_sync(ALL, X, step, Width))
        SHRINK(b.lo.x, fminf);
        SHRINK(b.lo.y, fminf);
        SHRINK(b.lo.z, fminf);
        SHRINK(b.hi.x, fmaxf);
        SHRINK(b.hi.y, fmaxf);
        SHRINK(b.hi.z, fmaxf);
#undef SHRINK
    }
    return b;
}
template <int L> __global__ void refit(Scene4 s, Index x) {
    constexpr int count = 256 / L;
    __shared__ Box temp[count];
    int tid = threadIdx.x;
    int4 f = x.faces[min(int(256 * blockIdx.x + tid), s.f - 1)];
    float3 a = s.pos[f.x], b = s.pos[f.y], c = s.pos[f.z];
    Box box = reduce<L>(Box{f3_min(a, f3_min(b, c)), f3_max(a, f3_max(b, c))});
    if (tid % L == 0) {
        temp[tid / L] = box;
        x.leaves[count * blockIdx.x + tid / L] = box;
    }
    __syncthreads();
    if (tid < 32) {
        Box root = reduce<count>(temp[tid % count]);
        if (!tid)
            x.roots[blockIdx.x] = root;
    }
}
__device__ inline float bound(Box b, float3 p) {
    float3 diff = f3_max(make_float3(0, 0, 0), f3_max(f3_sub(b.lo, p), f3_sub(p, b.hi)));
    return f3_dot(diff, diff);
}
__device__ inline float dist3(float3 a, float3 b) {
    float3 d = f3_sub(a, b);
    return f3_dot(d, d);
}
__device__ inline bool valid(const Scene4 &s, int u, int4 f, float3 r, float d) {
    if (f.x == u || f.y == u || f.z == u)
        return false;
    if (s.component[u] != s.component[f.x])
        return true;
    // A single rest vertex strictly inside r certifies that the triangle is rest-close.
    float3 a = s.rest[f.x], b = s.rest[f.y], c = s.rest[f.z];
    if (fminf(dist3(a, r), fminf(dist3(b, r), dist3(c, r))) < s.r2 * 0.99995f)
        return false;
    if (fcd_tri_dist_sq_branchless(a, b, c, r) < s.r2)
        return false;
    if (d >= LOCAL_CREASE_R2 && (near4(s, u, f.x) || near4(s, u, f.y) || near4(s, u, f.z)))
        return false;
    return true;
}
__device__ inline void take(const Scene4 &s, int u, int4 f, float3 p, float3 r, int &which, float &best) {
    float3 a = s.pos[f.x], b = s.pos[f.y], c = s.pos[f.z];
    float d = fcd_tri_dist_sq_branchless(a, b, c, p);
    if ((d < best || (d == best && which >= 0 && f.w < which)) && valid(s, u, f, r, d)) {
        best = d;
        which = f.w;
    }
}
__device__ inline void merge(int &which, float &best) {
#pragma unroll
    for (int k = 16; k; k >>= 1) {
        float d = __shfl_xor_sync(ALL, best, k);
        int t = __shfl_xor_sync(ALL, which, k);
        if (d < best || (d == best && t >= 0 && (which < 0 || t < which))) {
            best = d;
            which = t;
        }
    }
}
// At most one complete four-contact row ends in any four successive output positions.
// The complete row need not be aligned, since incomplete rows may precede it.
// The optional verification pass inspects every triangle and never reads the hierarchy.
template <bool Verify, bool Recover>
__global__ void lookup(Scene4 s, Index x, const int *counts, const int *owners, int *ids, const int *boundary) {
    constexpr int L = 8;
    int lane = threadIdx.x % 32, warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int i = warp * 4 + lane;
    if (warp * 4 >= counts[0])
        return;
    unsigned matches = __ballot_sync(ALL, lane < 4 && i >= 3 && i < counts[0] && owners[i - 3] == owners[i]);
    if (!matches)
        return;
    i = warp * 4 + __ffs(matches) - 1;
    int u = owners[i];
    unsigned ext = __ballot_sync(ALL, lane < 4 && exterior<Recover && !Verify>(s, u, ids[i - 3 + lane]));
    float3 p = s.pos[u], r = s.rest[u];
    float best = s.r2;
    int which = -1, slot = i;
    if (ext) {
        if constexpr (!Recover) {
            return;
        } else {
            if (__popc(ext) != 1 || !boundary[u])
                return;
            // Keep all three local contacts. Only improve the sole exterior slot, by more than 10 nm.
            slot = i - 3 + (__ffs(ext) - 1);
            int3 t = s.faces[ids[slot]];
            float d = fcd_tri_dist_sq_branchless(s.pos[t.x], s.pos[t.y], s.pos[t.z], p);
            float limit = fmaxf(0.0f, sqrtf(d) - 1e-8f);
            best = fminf(best, limit * limit);
        }
    }
    if constexpr (Verify) {
        for (int face = lane; face < s.f; face += 32) {
            int3 t = s.faces[face];
            if (t.x == u || t.y == u || t.z == u || !exterior(s, u, face))
                continue;
            float d = fcd_tri_dist_sq_branchless(s.pos[t.x], s.pos[t.y], s.pos[t.z], p);
            if (d >= LOCAL_CREASE_R2 && (near4(s, u, t.x) || near4(s, u, t.y) || near4(s, u, t.z)))
                continue;
            if (d < best || (d == best && which >= 0 && face < which)) {
                best = d;
                which = face;
            }
        }
    } else {
        int t = x.hints[u];
        if (t >= 0) {
            int3 f = s.faces[t];
            take(s, u, make_int4(f.x, f.y, f.z, t), p, r, which, best);
        }
        constexpr int groups = 256 / L;
        constexpr int batch = 32 / L;
        for (int b = 0; b < x.rootsN; b += 32) {
            unsigned visible = __ballot_sync(ALL, b + lane < x.rootsN &&
                                                      bound(x.roots[b + lane], p) <= best * 1.0001f + 1e-12f);
            int carry = 0, pending = 0;
            while (visible) {
                int root = b + __ffs(visible) - 1;
                visible &= visible - 1;
                int offset = root * groups + lane;
                bool covered =
                    lane < groups && offset * L < s.f && bound(x.leaves[offset], p) <= best * 1.0001f + 1e-12f;
                // Each lane's current minimum is an upper bound on the final distance.
                unsigned close = __ballot_sync(ALL, covered);
                // Each eight-lane team processes one leaf. Prepend up to three leaves
                // from the previous roots and flush the tail on the last visible root.
                int count = carry + __popc(close);
                int stop = visible ? (count & ~(batch - 1)) : count;
                for (int first = 0; first < stop; first += batch) {
                    int rank = first + lane / L - carry;
                    int group = __fns(close, 0, max(1, rank + 1));
                    int t = rank < 0 ? pending : root * 256 + group * L + lane % L;
                    if (first + lane / L < count && t < s.f)
                        take(s, u, x.faces[t], p, r, which, best);
                }
                if (stop < count) {
                    // A negative rank keeps this lane's pending face across sparse roots.
                    int rank = stop + lane / L - carry;
                    int group = __fns(close, 0, max(1, rank + 1));
                    if (rank >= 0)
                        pending = root * 256 + group * L + lane % L;
                }
                carry = count - stop;
            }
        }
    }
    merge(which, best);
    if (lane == 0) {
        if constexpr (!Verify)
            x.hints[u] = which;
        if (which >= 0)
            ids[slot] = which;
    }
}
} // namespace fast4
#ifdef _WIN32
#define BENCH_EXPORT __declspec(dllexport)
#else
#define BENCH_EXPORT __attribute__((visibility("default")))
#endif
template <bool Recover>
static void launch(Scene4 s, fast4::Index x, const int *counts, const int *owners, int *ids,
                   const int *boundary, int verify, cudaStream_t stream) {
    int blocks = (s.n + 3) / 4;
    if (verify)
        fast4::lookup<true, Recover><<<blocks, 128, 0, stream>>>(s, x, counts, owners, ids, boundary);
    else {
        fast4::refit<8><<<x.rootsN, 256, 0, stream>>>(s, x);
        fast4::lookup<false, Recover><<<blocks, 128, 0, stream>>>(s, x, counts, owners, ids, boundary);
    }
}
// Null boundary flags retain the original fourth-slot rule.
extern "C" BENCH_EXPORT int crowded_fourth_boundary(
    const float3 *rest, const float3 *pos, const int3 *faces, const int *comp, const int *adj,
    int n, int f, int stride, float radius, const int *counts, const int *owners, int *ids,
    const int4 *ordered, fast4::Box *scratch, int *hints, int verify, cudaStream_t stream, const int *boundary) {
    if (n <= 0 || f <= 0)
        return 0;
    Scene4 s = {rest, pos, faces, comp, adj, n, f, stride, radius * radius};
    int roots = (f + 255) / 256;
    fast4::Index x = {ordered, scratch + roots, scratch, hints, roots};
    if (boundary)
        launch<true>(s, x, counts, owners, ids, boundary, verify, stream);
    else
        launch<false>(s, x, counts, owners, ids, nullptr, verify, stream);
    return int(cudaGetLastError());
}

// Preserve the original benchmark entry point for existing callers.
extern "C" BENCH_EXPORT int crowded_fourth(const float3 *rest, const float3 *pos, const int3 *faces,
                                           const int *comp, const int *adj, int n, int f, int stride,
                                           float radius, const int *counts, const int *owners, int *ids,
                                           const int4 *ordered, fast4::Box *scratch, int *hints, int verify,
                                           cudaStream_t stream) {
    return crowded_fourth_boundary(rest, pos, faces, comp, adj, n, f, stride, radius, counts, owners, ids,
                                   ordered, scratch, hints, verify, stream, nullptr);
}
