// Rods, cables and worm piles on the CUDA indexed-segment API (#197).
//
// Each scene runs a small position-based rod solver. All rod-rod contacts
// come from fcd_cuda_segments_encode, and motion per detection call is
// capped at half the detection margin, so the stateless pairs cover every
// contact the solver can see. Every detection input is kept on the device
// and replayed through the stateless query, temporal pairs and candidate
// tiles on the same positions.
//
// segments.cu is compiled into this file so that the checking pass can count
// refreshed meshlets and cached neighbors per call. Timed replays do not
// read those counters.
//
//   bash bench/rods/run_rods.sh             # full run
//   bash bench/rods/run_rods.sh --quick     # small smoke test
#include "../../cuda/src/segments.cu"

#include <cuda_profiler_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace rods {
using U = uint32_t;
using u64 = unsigned long long;

void check(cudaError_t e, const char *what, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s: %s\n", line, what, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CK(x) check((x), #x, __LINE__)
[[noreturn]] void die(const char *msg) {
    std::fprintf(stderr, "%s\n", msg);
    std::exit(1);
}

// Meters and seconds.
constexpr float kRadius = 1e-3f;              // rod radius
constexpr float kSeg = 4e-3f;                 // rest segment length
constexpr float kMargin = 1.5e-3f;            // detection distance is 2 * radius + margin
constexpr float kDetect = kRadius + 0.5f * kMargin;
constexpr float kDt = 1.f / 1200.f;           // one detection call per solver step
constexpr float kMaxStep = 0.5f * kMargin;    // per-vertex motion cap per call
constexpr float kGravity = 9.81f;
constexpr float kDrag = 1.f;                  // 1/s
constexpr int kIters = 12;                   // solver iterations per call
constexpr float kRelax = 1.5f;               // over-relaxation of averaged contact corrections
constexpr U kThreads = 256;

U blocksFor(u64 n) { return std::max<U>(1, U((n + kThreads - 1) / kThreads)); }

__host__ __device__ inline float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ inline float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ inline float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__host__ __device__ inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline float3 cross3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__host__ __device__ inline float len3(float3 a) { return sqrtf(dot3(a, a)); }
__device__ inline float3 ld3(const float *x, U i) { return make_float3(x[3 * i], x[3 * i + 1], x[3 * i + 2]); }
__device__ inline void st3(float *x, U i, float3 v) {
    x[3 * i] = v.x;
    x[3 * i + 1] = v.y;
    x[3 * i + 2] = v.z;
}
__device__ inline void add3(float *x, U i, float3 v) {
    atomicAdd(x + 3 * i, v.x);
    atomicAdd(x + 3 * i + 1, v.y);
    atomicAdd(x + 3 * i + 2, v.z);
}

// Containers and kinematic clamps. The pot is centered at the origin.
struct Env {
    int pot = 0, box = 0, stir = 0;
    float R = 0;
    float stirR = 0, stirOrbit = 0, stirSpeed = 0, stirStart = 0;
    float hx = 0, hz = 0, shakeA = 0, shakeF = 0, shakeStart = 0;
    float clampY = 0, twist = 0, pull = 0;
    float mu = 0.4f;
};

// Smooth start: zero velocity at t = 0, full rate after a few tau.
__host__ __device__ inline float ramp(float t, float tau) { return t <= 0.f ? 0.f : t - tau * (1.f - expf(-t / tau)); }
__host__ __device__ inline float boxShift(const Env &e, float t) {
    if (!e.box || t <= e.shakeStart)
        return 0.f;
    float s = t - e.shakeStart;
    return e.shakeA * fminf(1.f, s / 0.2f) * sinf(6.2831853f * e.shakeF * s);
}
__host__ __device__ inline float2 stirCenter(const Env &e, float t) {
    float th = e.stirSpeed / e.stirOrbit * ramp(t - e.stirStart, 0.2f);
    return make_float2(e.stirOrbit * cosf(th), e.stirOrbit * sinf(th));
}
// The moving clamp twists about the bundle axis and slides toward the other clamp.
__host__ __device__ inline float3 clampPose(const Env &e, float3 a, float t) {
    float th = e.twist * ramp(t, 0.2f), dx = -e.pull * ramp(t, 0.2f);
    float y = a.y - e.clampY, c = cosf(th), s = sinf(th);
    return make_float3(a.x + dx, e.clampY + y * c - a.z * s, y * s + a.z * c);
}

// ----------------------------------------------------------------------------
// Solver kernels
// ----------------------------------------------------------------------------

__global__ void predict(U n, const float *x, float *v, float *p, const float *w, float damp) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float3 xi = ld3(x, i);
    if (w[i] == 0.f) {
        st3(p, i, xi);
        return;
    }
    float3 vi = ld3(v, i);
    vi.y -= kGravity * kDt;
    vi = vi * damp;
    float s = len3(vi), vmax = kMaxStep / kDt;
    if (s > vmax)
        vi = vi * (vmax / s);
    st3(v, i, vi);
    st3(p, i, xi + vi * kDt);
}

__global__ void movePins(U n, const U *pins, const float *anchor, const U *group, float *p, Env e, float t) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    float3 a = make_float3(anchor[3 * k], anchor[3 * k + 1], anchor[3 * k + 2]);
    st3(p, pins[k], group[k] ? clampPose(e, a, t) : a);
}

// Gauss-Seidel distance constraints, one color at a time.
__global__ void project(U m, const U *ends, const U *color, U pass, const float *rest, const float *w, float *p,
                        float stiffness) {
    U e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m || color[e] != pass)
        return;
    U a = ends[2 * e], b = ends[2 * e + 1];
    float wa = w[a], wb = w[b], ws = wa + wb;
    if (ws == 0.f)
        return;
    float3 pa = ld3(p, a), pb = ld3(p, b), d = pb - pa;
    float l = len3(d);
    if (l < 1e-12f)
        return;
    float3 c = d * (stiffness * (l - rest[e]) / (l * ws));
    st3(p, a, pa + c * wa);
    st3(p, b, pb - c * wb);
}

__device__ void closestParams(float3 p1, float3 q1, float3 p2, float3 q2, float &s, float &t) {
    float3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    float a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r);
    s = t = 0.f;
    if (a < 1e-14f && e < 1e-14f)
        return;
    if (a < 1e-14f) {
        t = fminf(fmaxf(f / e, 0.f), 1.f);
        return;
    }
    float c = dot3(d1, r);
    if (e < 1e-14f) {
        s = fminf(fmaxf(-c / a, 0.f), 1.f);
        return;
    }
    float b = dot3(d1, d2), den = a * e - b * b;
    s = den > 1e-6f * a * e ? fminf(fmaxf((b * f - c * e) / den, 0.f), 1.f) : 0.f;
    t = (b * s + f) / e;
    if (t < 0.f) {
        t = 0.f;
        s = fminf(fmaxf(-c / a, 0.f), 1.f);
    } else if (t > 1.f) {
        t = 1.f;
        s = fminf(fmaxf((b - c) / a, 0.f), 1.f);
    }
}

// Jacobi contact projection with Coulomb-style friction on the closest points.
__global__ void contacts(const U *pairs, const u64 *count, U cap, const U *edges, const float *x, const float *p,
                         const float *w, float *dp, U *cnt, float mu) {
    u64 n = min(*count, u64(cap));
    for (u64 k = blockIdx.x * u64(blockDim.x) + threadIdx.x; k < n; k += u64(gridDim.x) * blockDim.x) {
        U i = pairs[2 * k], j = pairs[2 * k + 1];
        U v[4] = {edges[2 * i], edges[2 * i + 1], edges[2 * j], edges[2 * j + 1]};
        float3 a = ld3(p, v[0]), b = ld3(p, v[1]), c = ld3(p, v[2]), d = ld3(p, v[3]);
        float s, t;
        closestParams(a, b, c, d, s, t);
        float3 c1 = a + (b - a) * s, c2 = c + (d - c) * t, n3 = c1 - c2;
        float dist = len3(n3), gap = dist - 2.f * kRadius;
        if (gap >= 0.f)
            continue;
        if (dist > 1e-9f) {
            n3 = n3 * (1.f / dist);
        } else {
            n3 = cross3(b - a, d - c);
            float l = len3(n3);
            if (l < 1e-12f)
                continue;
            n3 = n3 * (1.f / l);
        }
        float g[4] = {1.f - s, s, -(1.f - t), -t};
        float wsum = 0.f;
        for (int q = 0; q < 4; ++q)
            wsum += w[v[q]] * g[q] * g[q];
        if (wsum <= 0.f)
            continue;
        float3 corr = n3 * (-gap / wsum);
        float3 xa = ld3(x, v[0]), xb = ld3(x, v[1]), xc = ld3(x, v[2]), xd = ld3(x, v[3]);
        float3 rel = (c1 - (xa + (xb - xa) * s)) - (c2 - (xc + (xd - xc) * t));
        float3 tan = rel - n3 * dot3(rel, n3);
        float tl = len3(tan);
        if (tl > 1e-12f) {
            float keep = tl <= mu * -gap ? 1.f : mu * -gap / tl;
            corr = corr - tan * (keep / wsum);
        }
        for (int q = 0; q < 4; ++q) {
            float wq = w[v[q]];
            if (wq == 0.f)
                continue;
            add3(dp, v[q], corr * (wq * g[q]));
            atomicAdd(cnt + v[q], 1u);
        }
    }
}

__global__ void applyAveraged(U n, float *p, float *dp, U *cnt, float relax) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !cnt[i])
        return;
    float inv = relax / float(cnt[i]);
    st3(p, i, ld3(p, i) + ld3(dp, i) * inv);
    st3(dp, i, make_float3(0.f, 0.f, 0.f));
    cnt[i] = 0;
}

__global__ void environment(U n, const float *x, float *p, const float *w, Env e, float t) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || w[i] == 0.f)
        return;
    float3 q = ld3(p, i), o = ld3(x, i);
    const float r = kRadius;
    float s0 = boxShift(e, t), s1 = boxShift(e, t + kDt);
    if (q.y < r) {
        float depth = r - q.y;
        q.y = r;
        float dx = q.x - o.x - (s1 - s0), dz = q.z - o.z, tl = sqrtf(dx * dx + dz * dz);
        if (tl > 0.f) {
            float k = tl <= e.mu * depth ? 1.f : e.mu * depth / tl;
            q.x -= dx * k;
            q.z -= dz * k;
        }
    }
    if (e.pot) {
        float d = sqrtf(q.x * q.x + q.z * q.z), lim = e.R - r;
        if (d > lim) {
            q.x *= lim / d;
            q.z *= lim / d;
        }
    }
    if (e.stir) {
        float2 c = stirCenter(e, t + kDt);
        float dx = q.x - c.x, dz = q.z - c.y, d = sqrtf(dx * dx + dz * dz), lim = e.stirR + r;
        if (d < lim) {
            if (d < 1e-9f) {
                dx = 1.f;
                dz = 0.f;
                d = 1.f;
            }
            q.x = c.x + dx * lim / d;
            q.z = c.y + dz * lim / d;
        }
    }
    if (e.box) {
        q.x = fminf(fmaxf(q.x, -e.hx + s1 + r), e.hx + s1 - r);
        q.z = fminf(fmaxf(q.z, -e.hz + r), e.hz - r);
    }
    st3(p, i, q);
}

__global__ void finalize(U n, float *x, float *v, const float *p, const float *w, unsigned *maxMove) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float3 xi = ld3(x, i), d = ld3(p, i) - xi;
    float l = len3(d);
    if (w[i] > 0.f && l > kMaxStep) {
        d = d * (kMaxStep / l);
        l = kMaxStep;
    }
    st3(v, i, w[i] > 0.f ? d * (1.f / kDt) : make_float3(0.f, 0.f, 0.f));
    st3(x, i, xi + d);
    atomicMax(maxMove, __float_as_uint(l));
}

// Deepest rod overlap at the recorded positions.
__global__ void deepestOverlap(const U *pairs, const u64 *count, U cap, const U *edges, const float *x,
                               unsigned *deepest, u64 *touching, u64 *deep) {
    u64 n = min(*count, u64(cap));
    for (u64 k = blockIdx.x * u64(blockDim.x) + threadIdx.x; k < n; k += u64(gridDim.x) * blockDim.x) {
        U i = pairs[2 * k], j = pairs[2 * k + 1];
        float3 a = ld3(x, edges[2 * i]), b = ld3(x, edges[2 * i + 1]);
        float3 c = ld3(x, edges[2 * j]), d = ld3(x, edges[2 * j + 1]);
        float s, t;
        closestParams(a, b, c, d, s, t);
        float dist = len3((a + (b - a) * s) - (c + (d - c) * t));
        if (dist < 2.f * kRadius) {
            atomicMax(deepest, __float_as_uint(2.f * kRadius - dist));
            atomicAdd(touching, 1ull);
            if (2.f * kRadius - dist > 0.5f * kRadius)
                atomicAdd(deep, 1ull);
        }
    }
}

// ----------------------------------------------------------------------------
// Scenes
// ----------------------------------------------------------------------------

struct Strand {
    U first, verts;
};

struct Scene {
    std::string name, about;
    std::vector<float> x, v, w;
    std::vector<U> edges, body, edgeColor;
    std::vector<Strand> strands;
    std::vector<U> pins, pinGroup;
    float bendK = 0.1f;
    Env env;
    U calls = 3000;
    U V() const { return U(x.size() / 3); }
    U S() const { return U(edges.size() / 2); }
};

void addStrand(Scene &sc, const std::vector<float3> &pts, U body, float3 vel = make_float3(0, 0, 0)) {
    U first = sc.V();
    for (auto &q : pts) {
        sc.x.insert(sc.x.end(), {q.x, q.y, q.z});
        sc.v.insert(sc.v.end(), {vel.x, vel.y, vel.z});
        sc.w.push_back(1.f);
    }
    for (U k = 0; k + 1 < pts.size(); ++k) {
        sc.edges.insert(sc.edges.end(), {first + k, first + k + 1});
        sc.body.push_back(body);
        sc.edgeColor.push_back(k % 2);
    }
    sc.strands.push_back({first, U(pts.size())});
}

// Long strands coiled as vertical helices in a pot. A stirrer circles inside
// the pot from stirStart on and drags the collapsed coils into a tangle.
Scene spaghetti(U strands, U segs, float coil, U seed) {
    Scene sc;
    sc.bendK = 0.05f;
    const float pitch = 4.5e-3f, gap = 6e-3f, cell = 2.f * coil + gap;
    float lo = 0.f, hi = 3.1f;
    for (int it = 0; it < 80; ++it) {
        float m = 0.5f * (lo + hi), chord = 2.f * coil * sinf(0.5f * m), rise = pitch * m / 6.2831853f;
        (chord * chord + rise * rise < kSeg * kSeg ? lo : hi) = m;
    }
    const float dth = lo;
    Env &e = sc.env;
    e.pot = e.stir = 1;
    e.stirR = 8e-3f;
    e.stirSpeed = 0.3f;
    e.stirStart = 0.6f;
    std::vector<float2> centers;
    for (float R = 2.f * cell;; R += 1e-3f) {
        centers.clear();
        e.R = R;
        e.stirOrbit = 0.5f * R;
        int m = int(R / cell) + 1;
        for (int j = -m; j <= m; ++j)
            for (int i = -m; i <= m; ++i) {
                float cx = i * cell, cz = j * cell;
                if (std::hypot(cx, cz) > R - coil - 3e-3f)
                    continue;
                if (std::hypot(cx - e.stirOrbit, cz) < e.stirR + coil + 4e-3f)
                    continue;
                centers.push_back(make_float2(cx, cz));
            }
        if (centers.size() >= strands)
            break;
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(0.f, 1.f);
    for (U s = 0; s < strands; ++s) {
        float hand = s % 2 ? 1.f : -1.f, phase = 6.2831853f * uni(rng), base = kRadius + 1e-3f + 8e-3f * uni(rng);
        std::vector<float3> pts(segs + 1);
        for (U k = 0; k <= segs; ++k) {
            float th = phase + hand * dth * k;
            pts[k] = make_float3(centers[s].x + coil * cosf(th), base + pitch * dth * k / 6.2831853f,
                                 centers[s].y + coil * sinf(th));
        }
        addStrand(sc, pts, s);
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "spaghetti %ux%u", strands, segs);
    sc.name = buf;
    std::snprintf(buf, sizeof buf,
                  "%u coiled strands of %u segments dropped into a %.0f mm pot, stirred from %.1f s at %.1f m/s",
                  strands, segs, 2e3f * e.R, e.stirStart, e.stirSpeed);
    sc.about = buf;
    return sc;
}

// Short stiff rods stacked crosswise above a box, dropped, then shaken
// sideways at 1 g from shakeStart on.
Scene worms(U count, U segs, U seed) {
    Scene sc;
    sc.bendK = 0.8f;
    Env &e = sc.env;
    e.box = 1;
    e.hx = e.hz = 80e-3f;
    e.shakeA = 10e-3f;
    e.shakeF = 5.f;
    e.shakeStart = 0.5f;
    const float len = segs * kSeg, spacing = 4.5e-3f, slot = len + 3e-3f;
    const U rows = U((2.f * e.hz - 2e-3f) / spacing), along = U((2.f * e.hx - 2e-3f) / slot);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    U placed = 0;
    for (U layer = 0; placed < count; ++layer) {
        bool alongX = layer % 2 == 0;
        float y = 20e-3f + layer * spacing;
        for (U row = 0; row < rows && placed < count; ++row)
            for (U a = 0; a < along && placed < count; ++a, ++placed) {
                float across = (float(row) - 0.5f * (rows - 1)) * spacing;
                float start = (float(a) - 0.5f * (along - 1)) * slot - 0.5f * len + 1e-3f * uni(rng);
                float dy = 0.4e-3f * uni(rng);
                std::vector<float3> pts(segs + 1);
                for (U k = 0; k <= segs; ++k) {
                    float s = start + k * kSeg;
                    pts[k] = alongX ? make_float3(s, y + dy, across) : make_float3(across, y + dy, s);
                }
                addStrand(sc, pts, placed, make_float3(0.1f * uni(rng), 0.f, 0.1f * uni(rng)));
            }
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "worms %ux%u", count, segs);
    sc.name = buf;
    std::snprintf(buf, sizeof buf,
                  "%u rods of %u segments dropped crosswise into a %.0f mm box, shaken sideways from %.1f s "
                  "(%.0f mm, %.0f Hz)",
                  count, segs, 2e3f * e.hx, e.shakeStart, 1e3f * e.shakeA, e.shakeF);
    sc.about = buf;
    return sc;
}

// Parallel cables clamped at both ends. One clamp twists about the bundle
// axis and slides toward the other, so the sagging bundle winds up.
Scene bundle(U cables, U segs) {
    Scene sc;
    sc.bendK = 0.3f;
    Env &e = sc.env;
    e.clampY = 0.8f;
    e.twist = 8.f;
    e.pull = 0.2f;
    const float spacing = 4.5e-3f;
    std::vector<float2> hex;
    for (int b = -12; b <= 12; ++b)
        for (int a = -12; a <= 12; ++a)
            hex.push_back(make_float2((a + 0.5f * b) * spacing, b * 0.8660254f * spacing));
    std::stable_sort(hex.begin(), hex.end(), [](float2 p, float2 q) {
        float rp = std::round(1e4f * std::hypot(p.x, p.y)), rq = std::round(1e4f * std::hypot(q.x, q.y));
        return rp != rq ? rp < rq : std::atan2(p.y, p.x) < std::atan2(q.y, q.x);
    });
    for (U c = 0; c < cables; ++c) {
        std::vector<float3> pts(segs + 1);
        for (U k = 0; k <= segs; ++k)
            pts[k] = make_float3(k * kSeg, e.clampY + hex[c].y, hex[c].x);
        addStrand(sc, pts, c);
        U first = sc.strands.back().first;
        for (U k : {0u, 1u, segs - 1, segs}) {
            sc.pins.push_back(first + k);
            sc.pinGroup.push_back(k > 1 ? 1u : 0u);
            sc.w[first + k] = 0.f;
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "bundle %ux%u", cables, segs);
    sc.name = buf;
    std::snprintf(buf, sizeof buf,
                  "%u clamped cables of %u segments; one clamp twists at %.0f rad/s and slides in at %.1f m/s",
                  cables, segs, e.twist, e.pull);
    sc.about = buf;
    return sc;
}

// ----------------------------------------------------------------------------
// Trajectory generation
// ----------------------------------------------------------------------------

// The queries run on a nonblocking stream, which does not wait for legacy
// stream copies or memsets, so finish those before returning.
template <class T> T *devUpload(const std::vector<T> &h) {
    T *d = nullptr;
    CK(cudaMalloc(&d, sizeof(T) * std::max<size_t>(1, h.size())));
    if (!h.empty())
        CK(cudaMemcpy(d, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    return d;
}
template <class T> T *devAlloc(size_t n) {
    T *d = nullptr;
    CK(cudaMalloc(&d, sizeof(T) * std::max<size_t>(1, n)));
    CK(cudaMemset(d, 0, sizeof(T) * std::max<size_t>(1, n)));
    CK(cudaDeviceSynchronize());
    return d;
}

struct SimOut {
    double meanPairs = 0;
    u64 maxPairs = 0;
    float maxMove = 0, deepest = 0, maxStrain = 0;
    u64 touching = 0, deep = 0;
    bool finite = true;
};

SimOut simulate(const Scene &sc, float *traj, cudaStream_t s) {
    const U V = sc.V(), S = sc.S();
    std::vector<float> rest(S), brest;
    std::vector<U> bends, bcolor;
    for (U e = 0; e < S; ++e) {
        U a = sc.edges[2 * e], b = sc.edges[2 * e + 1];
        float dx = sc.x[3 * b] - sc.x[3 * a], dy = sc.x[3 * b + 1] - sc.x[3 * a + 1],
              dz = sc.x[3 * b + 2] - sc.x[3 * a + 2];
        rest[e] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
    for (auto &st : sc.strands)
        for (U k = 0; k + 2 < st.verts; ++k) {
            bends.insert(bends.end(), {st.first + k, st.first + k + 2});
            bcolor.push_back((k / 2) % 2);
            brest.push_back(2.f * kSeg); // straight rest shape
        }
    const U B = U(bcolor.size());
    std::vector<float> anchor;
    for (U p : sc.pins)
        anchor.insert(anchor.end(), {sc.x[3 * p], sc.x[3 * p + 1], sc.x[3 * p + 2]});

    float *x = devUpload(sc.x), *v = devUpload(sc.v), *w = devUpload(sc.w), *p = devAlloc<float>(3 * V),
          *dp = devAlloc<float>(3 * V);
    U *cnt = devAlloc<U>(V), *edges = devUpload(sc.edges), *ecolor = devUpload(sc.edgeColor);
    float *drest = devUpload(rest), *dbrest = devUpload(brest), *danchor = devUpload(anchor);
    U *dbends = devUpload(bends), *dbcolor = devUpload(bcolor), *dpins = devUpload(sc.pins),
      *dgroup = devUpload(sc.pinGroup);
    unsigned *stats = devAlloc<unsigned>(2); // max move, deepest overlap
    u64 *touch = devAlloc<u64>(2);           // touching pairs, pairs deeper than half a radius

    std::vector<float> radii(S, kDetect);
    FcdSegments *det = fcd_cuda_segments_create(V, S, sc.edges.data(), radii.data(), nullptr);
    if (!det)
        die("fcd_cuda_segments_create failed");
    U cap = 16 * S;
    U *pairs = devAlloc<U>(2ull * cap);
    u64 *count = devAlloc<u64>(1);
    const float damp = std::exp(-kDrag * kDt);
    SimOut out;
    double pairSum = 0;
    for (U c = 0; c < sc.calls; ++c) {
        const float t = c * kDt;
        CK(cudaMemcpyAsync(traj + size_t(c) * 3 * V, x, sizeof(float) * 3 * V, cudaMemcpyDeviceToDevice, s));
        u64 n = 0;
        for (;;) {
            if (fcd_cuda_segments_encode(det, x, pairs, cap, reinterpret_cast<uint64_t *>(count), s))
                die("fcd_cuda_segments_encode failed");
            CK(cudaMemcpyAsync(&n, count, sizeof n, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            if (n <= cap)
                break;
            CK(cudaFree(pairs));
            cap = U(n + n / 4);
            pairs = devAlloc<U>(2ull * cap);
        }
        pairSum += double(n);
        out.maxPairs = std::max<u64>(out.maxPairs, n);
        deepestOverlap<<<1024, kThreads, 0, s>>>(pairs, count, cap, edges, x, stats + 1, touch, touch + 1);
        predict<<<blocksFor(V), kThreads, 0, s>>>(V, x, v, p, w, damp);
        if (!sc.pins.empty())
            movePins<<<blocksFor(sc.pins.size()), kThreads, 0, s>>>(U(sc.pins.size()), dpins, danchor, dgroup, p,
                                                                     sc.env, t + kDt);
        for (int it = 0; it < kIters; ++it) {
            for (U pass = 0; pass < 2; ++pass)
                project<<<blocksFor(S), kThreads, 0, s>>>(S, edges, ecolor, pass, drest, w, p, 1.f);
            for (U pass = 0; pass < 2; ++pass)
                project<<<blocksFor(B), kThreads, 0, s>>>(B, dbends, dbcolor, pass, dbrest, w, p, sc.bendK);
            // Containers first, so that rod contacts get the last word.
            environment<<<blocksFor(V), kThreads, 0, s>>>(V, x, p, w, sc.env, t);
            contacts<<<1024, kThreads, 0, s>>>(pairs, count, cap, edges, x, p, w, dp, cnt, sc.env.mu);
            applyAveraged<<<blocksFor(V), kThreads, 0, s>>>(V, p, dp, cnt, kRelax);
        }
        finalize<<<blocksFor(V), kThreads, 0, s>>>(V, x, v, p, w, stats);
        CK(cudaGetLastError());
    }
    CK(cudaStreamSynchronize(s));
    out.meanPairs = pairSum / sc.calls;
    unsigned st[2];
    CK(cudaMemcpy(st, stats, sizeof st, cudaMemcpyDeviceToHost));
    std::memcpy(&out.maxMove, &st[0], 4);
    std::memcpy(&out.deepest, &st[1], 4);
    u64 th[2];
    CK(cudaMemcpy(th, touch, sizeof th, cudaMemcpyDeviceToHost));
    out.touching = th[0];
    out.deep = th[1];
    std::vector<float> xh(3 * V);
    CK(cudaMemcpy(xh.data(), traj + size_t(sc.calls - 1) * 3 * V, sizeof(float) * 3 * V, cudaMemcpyDeviceToHost));
    for (float q : xh)
        out.finite = out.finite && std::isfinite(q);
    for (U e = 0; e < S; ++e) {
        U a = sc.edges[2 * e], b = sc.edges[2 * e + 1];
        float dx = xh[3 * b] - xh[3 * a], dy = xh[3 * b + 1] - xh[3 * a + 1], dz = xh[3 * b + 2] - xh[3 * a + 2];
        out.maxStrain = std::max(out.maxStrain, std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) / rest[e] - 1.f));
    }
    fcd_cuda_segments_destroy(det);
    for (void *ptr : std::initializer_list<void *>{x, v, w, p, dp, cnt, edges, ecolor, drest, dbrest, danchor, dbends,
                                                   dbcolor, dpins, dgroup, stats, touch, pairs, count})
        CK(cudaFree(ptr));
    return out;
}

// ----------------------------------------------------------------------------
// Replay: timing and checks
// ----------------------------------------------------------------------------

enum class Mode { Stateless, Pairs, Tiles };
const char *modeName(Mode m) {
    return m == Mode::Stateless ? "stateless" : m == Mode::Pairs ? "temporal pairs" : "candidate tiles";
}

struct Replay {
    std::string name;
    U V = 0, S = 0, calls = 0;
    const float *traj = nullptr;
    std::vector<U> edges, labels;
    std::vector<float> radii;
    bool useLabels = false;
    U groups() const { return (S + 7) / 8; }
};

struct Bufs {
    float *x = nullptr;
    U *pairs = nullptr, *pairs2 = nullptr, pairCap = 0;
    u64 *count = nullptr, *count2 = nullptr;
    FcdSegmentTile *tiles = nullptr;
    U *tileCount = nullptr, tileCap = 0;
    u64 *ka = nullptr, *ka2 = nullptr, *kb = nullptr, *kb2 = nullptr, *tk = nullptr, *tk2 = nullptr, *tm = nullptr,
        *tm2 = nullptr, *bits = nullptr;
    void *sortTmp = nullptr;
    size_t sortBytes = 0;
    U *diff = nullptr, *refreshed = nullptr, *maxDeg = nullptr;
};

FcdSegments *makeDet(const Replay &r, Mode m, float pad, U budget) {
    FcdSegments *d = fcd_cuda_segments_create(r.V, r.S, r.edges.data(), r.radii.data(),
                                              r.useLabels ? r.labels.data() : nullptr);
    if (!d)
        die("fcd_cuda_segments_create failed");
    if (m != Mode::Stateless && fcd_cuda_segments_enable_temporal(d, pad, budget) != 0)
        die("fcd_cuda_segments_enable_temporal failed");
    return d;
}

int enqueue(FcdSegments *d, Mode m, const Bufs &b, cudaStream_t s) {
    auto *count = reinterpret_cast<uint64_t *>(b.count);
    if (m == Mode::Stateless)
        return fcd_cuda_segments_encode(d, b.x, b.pairs, b.pairCap, count, s);
    if (m == Mode::Pairs)
        return fcd_cuda_segments_encode_temporal(d, b.x, b.pairs, b.pairCap, count, s);
    return fcd_cuda_segments_candidates(d, b.x, b.tiles, b.tileCap, b.tileCount, s);
}

void loadFrame(const Replay &r, const Bufs &b, U c, cudaStream_t s) {
    CK(cudaMemcpyAsync(b.x, r.traj + size_t(c) * 3 * r.V, sizeof(float) * 3 * r.V, cudaMemcpyDeviceToDevice, s));
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

struct Timing {
    double mean = 0, p50 = 0, p95 = 0, first = 0;
};

// Each call is captured once as a CUDA graph and replayed on every input, so
// host launch overhead does not enter the per-call GPU time. Every repetition
// starts from a fresh handle; the first call of each is reported separately.
Timing timeMode(const Replay &r, Mode m, float pad, U budget, const Bufs &b, cudaStream_t s,
                std::vector<cudaEvent_t> &ev, int reps) {
    std::vector<double> means, firsts, steady;
    for (int rep = 0; rep < reps; ++rep) {
        FcdSegments *d = makeDet(r, m, pad, budget);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        if (enqueue(d, m, b, s))
            die("enqueue failed");
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiateWithFlags(&ge, g, 0));
        for (U c = 0; c < r.calls; ++c) {
            loadFrame(r, b, c, s);
            CK(cudaEventRecord(ev[2 * c], s));
            CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(ev[2 * c + 1], s));
        }
        CK(cudaStreamSynchronize(s));
        double sum = 0;
        for (U c = 0; c < r.calls; ++c) {
            float ms;
            CK(cudaEventElapsedTime(&ms, ev[2 * c], ev[2 * c + 1]));
            if (c == 0) {
                firsts.push_back(ms);
            } else {
                sum += ms;
                steady.push_back(ms);
            }
        }
        means.push_back(sum / (r.calls - 1));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
        fcd_cuda_segments_destroy(d);
    }
    std::sort(steady.begin(), steady.end());
    Timing t;
    t.mean = median(means);
    t.first = median(firsts);
    t.p50 = steady[steady.size() / 2];
    t.p95 = steady[std::min(steady.size() - 1, size_t(0.95 * steady.size()))];
    return t;
}

__global__ void cacheStats(U groups, const uint64_t *stamp, const uint64_t *clock, const U *degree, U *refreshed,
                           U *maxDeg) {
    U g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups)
        return;
    if (stamp[g] == *clock)
        atomicAdd(refreshed, 1u);
    atomicMax(maxDeg, degree[g]);
}
__global__ void pairKeys(const U *pairs, U n, u64 *keys) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n)
        keys[k] = (u64(pairs[2 * k]) << 32) | pairs[2 * k + 1];
}
__global__ void tileKeys(const FcdSegmentTile *t, U n, u64 *keys, u64 *masks) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        keys[k] = (u64(t[k].first) << 32) | t[k].second;
        masks[k] = t[k].mask;
    }
}
__global__ void countDiff(const u64 *a, const u64 *b, U n, U *diff) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n && a[k] != b[k])
        atomicAdd(diff, 1u);
}
__device__ bool hasBit(const u64 *keys, const u64 *masks, U n, u64 key, U bit) {
    U lo = 0, hi = n;
    while (lo < hi) {
        U mid = (lo + hi) / 2;
        if (keys[mid] < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < n && keys[lo] == key && ((masks[lo] >> bit) & 1ull);
}
// Bit 8*a+b of tile (first, second) covers segments first+a and second+b.
__global__ void coverage(const u64 *pairKeys, U n, const u64 *tk, const u64 *tm, U nt, U *missing) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n)
        return;
    U i = U(pairKeys[k] >> 32), j = U(pairKeys[k]), gi = i & ~7u, gj = j & ~7u;
    bool ok = hasBit(tk, tm, nt, (u64(gi) << 32) | gj, 8 * (i - gi) + (j - gj)) ||
              hasBit(tk, tm, nt, (u64(gj) << 32) | gi, 8 * (j - gj) + (i - gi));
    if (!ok)
        atomicAdd(missing, 1u);
}
__global__ void popcountMasks(const u64 *masks, U n, u64 *bits) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n)
        atomicAdd(bits, u64(__popcll(masks[k])));
}

void sortKeys(const Bufs &b, const u64 *in, u64 *out, U n, cudaStream_t s) {
    size_t bytes = b.sortBytes;
    CK(cub::DeviceRadixSort::SortKeys(b.sortTmp, bytes, in, out, int(n), 0, 64, s));
}

struct Check {
    U overflowPairs = 0, overflowTiles = 0, mismatched = 0, refreshMax = 0, maxDegree = 0;
    u64 uncovered = 0;
    double refreshMean = 0, pairsMean = 0, tilesMean = 0, bitsPerPair = 0;
};

// Runs stateless, temporal pairs and candidate tiles on every input. Temporal
// pairs must equal the stateless pairs, and the tiles must cover each of them.
Check validate(const Replay &r, float pad, U budget, const Bufs &b, FcdSegments *stateless, cudaStream_t s) {
    FcdSegments *dp = makeDet(r, Mode::Pairs, pad, budget), *dt = makeDet(r, Mode::Tiles, pad, budget);
    Temporal &tp = *dp->temporal;
    Check out;
    double refreshSum = 0, pairSum = 0, tileSum = 0, bitSum = 0, bitPairs = 0;
    U tileCalls = 0;
    for (U c = 0; c < r.calls; ++c) {
        loadFrame(r, b, c, s);
        if (fcd_cuda_segments_encode(stateless, b.x, b.pairs, b.pairCap, reinterpret_cast<uint64_t *>(b.count), s) ||
            fcd_cuda_segments_encode_temporal(dp, b.x, b.pairs2, b.pairCap, reinterpret_cast<uint64_t *>(b.count2),
                                              s) ||
            fcd_cuda_segments_candidates(dt, b.x, b.tiles, b.tileCap, b.tileCount, s))
            die("query failed");
        CK(cudaMemsetAsync(b.refreshed, 0, 2 * sizeof(U), s));
        cacheStats<<<blocksFor(tp.groups), kThreads, 0, s>>>(tp.groups, tp.stamp, tp.clock, tp.degree, b.refreshed,
                                                             b.maxDeg);
        u64 cs, ct;
        U cc, rs[2];
        CK(cudaMemcpyAsync(&cs, b.count, sizeof cs, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(&ct, b.count2, sizeof ct, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(&cc, b.tileCount, sizeof cc, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rs, b.refreshed, sizeof rs, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        if (cs > b.pairCap)
            die("pair capacity exceeded during the check");
        const U n = U(cs);
        pairSum += n;
        if (c > 0) {
            refreshSum += rs[0];
            out.refreshMax = std::max(out.refreshMax, rs[0]);
        }
        out.maxDegree = std::max(out.maxDegree, rs[1]);
        pairKeys<<<blocksFor(n), kThreads, 0, s>>>(b.pairs, n, b.ka);
        sortKeys(b, b.ka, b.ka2, n, s);
        if (ct == ~0ull) {
            ++out.overflowPairs;
        } else if (ct != cs) {
            ++out.mismatched;
        } else {
            pairKeys<<<blocksFor(n), kThreads, 0, s>>>(b.pairs2, n, b.kb);
            sortKeys(b, b.kb, b.kb2, n, s);
            CK(cudaMemsetAsync(b.diff, 0, sizeof(U), s));
            countDiff<<<blocksFor(n), kThreads, 0, s>>>(b.ka2, b.kb2, n, b.diff);
            U diff;
            CK(cudaMemcpyAsync(&diff, b.diff, sizeof diff, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            out.mismatched += diff != 0;
        }
        if (cc == UINT32_MAX) {
            ++out.overflowTiles;
        } else {
            tileKeys<<<blocksFor(cc), kThreads, 0, s>>>(b.tiles, cc, b.tk, b.tm);
            size_t bytes = b.sortBytes;
            CK(cub::DeviceRadixSort::SortPairs(b.sortTmp, bytes, b.tk, b.tk2, b.tm, b.tm2, int(cc), 0, 64, s));
            CK(cudaMemsetAsync(b.diff, 0, sizeof(U), s));
            CK(cudaMemsetAsync(b.bits, 0, sizeof(u64), s));
            coverage<<<blocksFor(n), kThreads, 0, s>>>(b.ka2, n, b.tk2, b.tm2, cc, b.diff);
            popcountMasks<<<blocksFor(cc), kThreads, 0, s>>>(b.tm2, cc, b.bits);
            U missing;
            u64 bits;
            CK(cudaMemcpyAsync(&missing, b.diff, sizeof missing, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(&bits, b.bits, sizeof bits, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            out.uncovered += missing;
            tileSum += cc;
            bitSum += double(bits);
            bitPairs += n;
            ++tileCalls;
        }
    }
    fcd_cuda_segments_destroy(dp);
    fcd_cuda_segments_destroy(dt);
    out.refreshMean = refreshSum / std::max(1u, r.calls - 1);
    out.pairsMean = pairSum / r.calls;
    out.tilesMean = tileCalls ? tileSum / tileCalls : 0;
    out.bitsPerPair = bitPairs > 0 ? bitSum / bitPairs : 0;
    return out;
}

// Independent CPU reference, the same scalar distance as cuda/tests/segments.cu.
struct Vec {
    double x, y, z;
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double t) const { return {x * t, y * t, z * t}; }
    double dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
};
double distance2(Vec p, Vec q, Vec a, Vec b) {
    Vec u = q - p, v = b - a, w = p - a;
    double A = u.dot(u), B = u.dot(v), C = v.dot(v), D = u.dot(w), E = v.dot(w);
    double det = A * C - B * B;
    double s = det > 0 ? std::clamp((B * E - C * D) / det, 0., 1.) : 0.;
    double t = C > 0 ? (B * s + E) / C : 0.;
    if (t < 0 || t > 1 || C == 0) {
        t = std::clamp(t, 0., 1.);
        s = A > 0 ? std::clamp((B * t - D) / A, 0., 1.) : 0.;
    }
    Vec r = w - u * (-s) - v * t;
    return r.dot(r);
}

std::vector<u64> cpuPairs(const std::vector<float> &xyz, const Replay &r) {
    auto point = [&](U i) { return Vec{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}; };
    std::vector<Vec> lo(r.S), hi(r.S);
    double h = 0;
    for (U i = 0; i < r.S; ++i) {
        Vec a = point(r.edges[2 * i]), b = point(r.edges[2 * i + 1]);
        double q = r.radii[i];
        lo[i] = {std::min(a.x, b.x) - q, std::min(a.y, b.y) - q, std::min(a.z, b.z) - q};
        hi[i] = {std::max(a.x, b.x) + q, std::max(a.y, b.y) + q, std::max(a.z, b.z) + q};
        h = std::max({h, hi[i].x - lo[i].x, hi[i].y - lo[i].y, hi[i].z - lo[i].z});
    }
    auto cellOf = [&](double v) { return int64_t(std::floor(v / h)); };
    auto key = [](int64_t a, int64_t b, int64_t c) {
        return (u64(a + (1 << 20)) << 42) | (u64(b + (1 << 20)) << 21) | u64(c + (1 << 20));
    };
    std::unordered_map<u64, std::vector<U>> cells;
    for (U i = 0; i < r.S; ++i)
        for (int64_t a = cellOf(lo[i].x); a <= cellOf(hi[i].x); ++a)
            for (int64_t b = cellOf(lo[i].y); b <= cellOf(hi[i].y); ++b)
                for (int64_t c = cellOf(lo[i].z); c <= cellOf(hi[i].z); ++c)
                    cells[key(a, b, c)].push_back(i);
    std::vector<u64> out;
    for (auto &[cell, list] : cells)
        for (size_t p = 0; p < list.size(); ++p)
            for (size_t q = p + 1; q < list.size(); ++q) {
                U i = std::min(list[p], list[q]), j = std::max(list[p], list[q]);
                Vec l{std::max(lo[i].x, lo[j].x), std::max(lo[i].y, lo[j].y), std::max(lo[i].z, lo[j].z)};
                Vec u{std::min(hi[i].x, hi[j].x), std::min(hi[i].y, hi[j].y), std::min(hi[i].z, hi[j].z)};
                if (l.x > u.x || l.y > u.y || l.z > u.z || key(cellOf(l.x), cellOf(l.y), cellOf(l.z)) != cell)
                    continue;
                U a = r.edges[2 * i], b = r.edges[2 * i + 1], c = r.edges[2 * j], d = r.edges[2 * j + 1];
                if (a == c || a == d || b == c || b == d || (r.useLabels && r.labels[i] == r.labels[j]))
                    continue;
                double rr = double(r.radii[i]) + r.radii[j];
                if (distance2(point(a), point(b), point(c), point(d)) <= rr * rr)
                    out.push_back((u64(i) << 32) | j);
            }
    std::sort(out.begin(), out.end());
    return out;
}

// Bytes each handle requests from cudaMalloc (allocation granularity aside).
size_t statelessBytes(const FcdSegments *d, bool labels) {
    size_t n = d->tree.size[0], bytes = n * (8 + 4 + 16) + (labels ? 4 * n : 0) + sizeof(Box) + d->bytes;
    for (U l = 0; l <= d->tree.root; ++l)
        bytes += sizeof(Box) * d->tree.size[l];
    return bytes;
}
size_t temporalBytes(U n, U budget) {
    size_t g = (n + 7) / 8, b = std::min<size_t>(g, budget);
    return n * sizeof(Box) + g * (sizeof(Box) + 8 + 4) + 8 + 4 + 2 * g * b * sizeof(FcdSegmentTile);
}

// (padding, budget) pairs. Budget 0 stands for the number of meshlets.
using Configs = std::vector<std::pair<float, U>>;

struct Options {
    bool quick = false, profile = false;
    std::string scene, csv;
    int reps = 3;
    float profilePad = 0.5e-3f;
    U profileBudget = 512;
    Mode profileMode = Mode::Pairs;
};

FILE *csvFile = nullptr;

void runReplay(const Replay &r, u64 maxPairs, const Options &opt, Configs configs, cudaStream_t s,
               std::vector<cudaEvent_t> &ev) {
    Bufs b;
    b.pairCap = U(maxPairs + maxPairs / 4 + 1024);
    U maxBudget = 0;
    for (auto &c : configs) {
        if (c.second == 0 || c.second > r.groups())
            c.second = r.groups();
        maxBudget = std::max(maxBudget, c.second);
    }
    if (opt.profile)
        maxBudget = std::min(r.groups(), opt.profileBudget);
    b.tileCap = r.groups() * maxBudget;
    b.x = devAlloc<float>(3 * r.V);
    b.pairs = devAlloc<U>(2ull * b.pairCap);
    b.count = devAlloc<u64>(1);
    b.tiles = devAlloc<FcdSegmentTile>(b.tileCap);
    b.tileCount = devAlloc<U>(1);

    std::printf("\n### %s\n\n", r.name.c_str());
    std::printf("%u segments in %u meshlets, %u calls%s.\n", r.S, r.groups(), r.calls,
                r.useLabels ? ", body_ids per strand (cross-strand pairs only)" : "");
    std::fflush(stdout);

    if (opt.profile) {
        CK(cudaProfilerStart());
        Mode m = opt.profileMode;
        Timing t = timeMode(r, m, opt.profilePad, opt.profileBudget, b, s, ev, 1);
        CK(cudaProfilerStop());
        std::printf("Profiled %s (padding %.2f mm, budget %u): %.4f ms mean\n", modeName(m), 1e3f * opt.profilePad,
                    opt.profileBudget, t.mean);
    } else {
        b.pairs2 = devAlloc<U>(2ull * b.pairCap);
        b.count2 = devAlloc<u64>(1);
        b.ka = devAlloc<u64>(b.pairCap);
        b.ka2 = devAlloc<u64>(b.pairCap);
        b.kb = devAlloc<u64>(b.pairCap);
        b.kb2 = devAlloc<u64>(b.pairCap);
        b.tk = devAlloc<u64>(b.tileCap);
        b.tk2 = devAlloc<u64>(b.tileCap);
        b.tm = devAlloc<u64>(b.tileCap);
        b.tm2 = devAlloc<u64>(b.tileCap);
        b.bits = devAlloc<u64>(1);
        b.diff = devAlloc<U>(1);
        b.refreshed = devAlloc<U>(2);
        b.maxDeg = b.refreshed + 1;
        size_t k1 = 0, k2 = 0;
        CK(cub::DeviceRadixSort::SortKeys(nullptr, k1, b.ka, b.ka2, int(b.pairCap), 0, 64, s));
        CK(cub::DeviceRadixSort::SortPairs(nullptr, k2, b.tk, b.tk2, b.tm, b.tm2, int(b.tileCap), 0, 64, s));
        b.sortBytes = std::max(k1, k2);
        CK(cudaMalloc(&b.sortTmp, b.sortBytes));

        FcdSegments *stateless = makeDet(r, Mode::Stateless, 0, 0);
        // CPU reference on five evenly spaced inputs.
        U cpuMismatch = 0;
        u64 cpuPairsTotal = 0, onlyGpu = 0, onlyCpu = 0;
        double worstGap = 0; // largest |d^2 / (ri + rj)^2 - 1| among differing pairs
        for (U k = 0; k < 5; ++k) {
            U c = U(u64(k) * (r.calls - 1) / 4);
            std::vector<float> xyz(3 * r.V);
            CK(cudaMemcpy(xyz.data(), r.traj + size_t(c) * 3 * r.V, sizeof(float) * 3 * r.V, cudaMemcpyDeviceToHost));
            loadFrame(r, b, c, s); // same stream as the query
            if (fcd_cuda_segments_encode(stateless, b.x, b.pairs, b.pairCap, reinterpret_cast<uint64_t *>(b.count), s))
                die("encode failed");
            u64 n;
            CK(cudaMemcpyAsync(&n, b.count, sizeof n, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            std::vector<U> gp(2 * n);
            CK(cudaMemcpy(gp.data(), b.pairs, sizeof(U) * 2 * n, cudaMemcpyDeviceToHost));
            std::vector<u64> gk(n);
            for (u64 q = 0; q < n; ++q)
                gk[q] = (u64(gp[2 * q]) << 32) | gp[2 * q + 1];
            std::sort(gk.begin(), gk.end());
            auto ck = cpuPairs(xyz, r);
            cpuPairsTotal += ck.size();
            if (ck == gk)
                continue;
            ++cpuMismatch;
            std::vector<u64> diff;
            std::set_difference(gk.begin(), gk.end(), ck.begin(), ck.end(), std::back_inserter(diff));
            onlyGpu += diff.size();
            size_t before = diff.size();
            std::set_difference(ck.begin(), ck.end(), gk.begin(), gk.end(), std::back_inserter(diff));
            onlyCpu += diff.size() - before;
            for (u64 key : diff) {
                U i = U(key >> 32), j = U(key);
                auto pt = [&](U v) { return Vec{xyz[3 * v], xyz[3 * v + 1], xyz[3 * v + 2]}; };
                double rr = double(r.radii[i]) + r.radii[j];
                double d2 = distance2(pt(r.edges[2 * i]), pt(r.edges[2 * i + 1]), pt(r.edges[2 * j]),
                                      pt(r.edges[2 * j + 1]));
                worstGap = std::max(worstGap, std::fabs(d2 / (rr * rr) - 1.0));
            }
        }
        if (!cpuMismatch)
            std::printf("CPU reference: stateless pairs match on all 5 sampled calls (%llu pairs).\n", cpuPairsTotal);
        else
            std::printf("CPU reference: %llu pairs agree on 5 sampled calls; %llu only on the GPU and %llu only on "
                        "the CPU, all with squared distance within %.1e of the squared contact distance.\n",
                        cpuPairsTotal - onlyCpu, onlyGpu, onlyCpu, worstGap);
        const size_t baseBytes = statelessBytes(stateless, r.useLabels);
        Timing base = timeMode(r, Mode::Stateless, 0, 0, b, s, ev, opt.reps);

        std::printf("\n| Query | Padding (mm) | Budget | Mean ms | p95 ms | First call ms | Speedup | Refreshed "
                    "meshlets | Max neighbors | Overflow calls | Candidate bits per pair | Cache MiB |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        std::printf("| stateless | | | %.4f | %.4f | %.4f | 1.00× | | | | | %.1f (handle) |\n", base.mean, base.p95,
                    base.first, baseBytes / 1048576.0);
        if (csvFile)
            std::fprintf(csvFile, "\"%s\",%u,%u,%d,stateless,,,%.5f,%.5f,%.5f,%.5f,1,,,,,,,,,,%zu\n",
                         r.name.c_str(), r.S, r.groups(), int(r.useLabels), base.mean, base.p50, base.p95, base.first,
                         baseBytes);
        U mismatchedTotal = 0;
        u64 uncoveredTotal = 0;
        for (auto [pad, budget] : configs) {
            Check ch = validate(r, pad, budget, b, stateless, s);
            mismatchedTotal += ch.mismatched;
            uncoveredTotal += ch.uncovered;
            for (Mode m : {Mode::Pairs, Mode::Tiles}) {
                Timing t = timeMode(r, m, pad, budget, b, s, ev, opt.reps);
                U over = m == Mode::Pairs ? ch.overflowPairs : ch.overflowTiles;
                double refresh = ch.refreshMean / r.groups();
                size_t bytes = temporalBytes(r.S, budget);
                char bitsText[32] = "", speedText[32] = "–";
                if (m == Mode::Tiles && ch.bitsPerPair > 0)
                    std::snprintf(bitsText, sizeof bitsText, "%.2f", ch.bitsPerPair);
                if (!over) // with overflow the output is discarded, so no speedup
                    std::snprintf(speedText, sizeof speedText, "%.2f×", base.mean / t.mean);
                std::printf("| %s | %.2f | %u | %.4f | %.4f | %.4f | %s | %.2f%% | %u | %u | %s | %.1f |\n",
                            modeName(m), 1e3f * pad, budget, t.mean, t.p95, t.first, speedText, 100.0 * refresh,
                            ch.maxDegree, over, bitsText, bytes / 1048576.0);
                std::fflush(stdout);
                if (csvFile)
                    std::fprintf(csvFile,
                                 "\"%s\",%u,%u,%d,%s,%.3f,%u,%.5f,%.5f,%.5f,%.5f,%.4f,%.6f,%.6f,%u,%u,%u,%llu,%.1f,"
                                 "%.1f,%.4f,%zu\n",
                                 r.name.c_str(), r.S, r.groups(), int(r.useLabels),
                                 m == Mode::Pairs ? "pairs" : "tiles", 1e3f * pad, budget, t.mean, t.p50, t.p95,
                                 t.first, base.mean / t.mean, refresh, double(ch.refreshMax) / r.groups(),
                                 ch.maxDegree, over, ch.mismatched, ch.uncovered, ch.pairsMean, ch.tilesMean,
                                 ch.bitsPerPair, bytes);
            }
        }
        std::printf("\nTemporal pairs that differ from the stateless pairs (calls without overflow): %u. "
                    "Stateless pairs missing from the candidate tiles: %llu.\n",
                    mismatchedTotal, uncoveredTotal);
        fcd_cuda_segments_destroy(stateless);
        for (void *ptr : std::initializer_list<void *>{b.pairs2, b.count2, b.ka, b.ka2, b.kb, b.kb2, b.tk, b.tk2, b.tm,
                                                       b.tm2, b.bits, b.diff, b.refreshed, b.sortTmp})
            CK(cudaFree(ptr));
    }
    for (void *ptr : std::initializer_list<void *>{b.x, b.pairs, b.count, b.tiles, b.tileCount})
        CK(cudaFree(ptr));
}

Replay makeReplay(const Scene &sc, const float *traj, bool labels, bool shuffled) {
    Replay r;
    r.V = sc.V();
    r.S = sc.S();
    r.calls = sc.calls;
    r.traj = traj;
    r.radii.assign(r.S, kDetect);
    r.useLabels = labels;
    r.edges = sc.edges;
    r.labels = sc.body;
    r.name = sc.name;
    if (labels)
        r.name += ", body_ids";
    if (shuffled) {
        std::vector<U> perm(r.S);
        for (U i = 0; i < r.S; ++i)
            perm[i] = i;
        std::mt19937 rng(7);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (U k = 0; k < r.S; ++k) {
            r.edges[2 * k] = sc.edges[2 * perm[k]];
            r.edges[2 * k + 1] = sc.edges[2 * perm[k] + 1];
            r.labels[k] = sc.body[perm[k]];
        }
        r.name += ", shuffled segment order";
    }
    return r;
}

struct Variant {
    bool labels, shuffled;
    Configs configs;
};

int run(int argc, char **argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
                die("missing option value");
            return argv[++i];
        };
        if (a == "--quick") {
            opt.quick = true;
        } else if (a == "--scene") {
            opt.scene = next();
        } else if (a == "--csv") {
            opt.csv = next();
        } else if (a == "--reps") {
            opt.reps = std::max(1, std::atoi(next().c_str()));
        } else if (a == "--profile") {
            opt.profile = true;
            std::string m = next();
            opt.profileMode = m == "stateless" ? Mode::Stateless : m == "tiles" ? Mode::Tiles : Mode::Pairs;
        } else if (a == "--pad") {
            opt.profilePad = 1e-3f * float(std::atof(next().c_str()));
        } else if (a == "--budget") {
            opt.profileBudget = U(std::atoi(next().c_str()));
        } else {
            std::fprintf(stderr,
                         "usage: rods [--quick] [--scene NAME] [--csv FILE] [--reps N]\n"
                         "            [--profile stateless|pairs|tiles --pad MM --budget N]\n");
            return 2;
        }
    }
    if (opt.quick)
        opt.reps = 1;
    int dev, driver, runtime;
    cudaDeviceProp prop;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    CK(cudaDriverGetVersion(&driver));
    CK(cudaRuntimeGetVersion(&runtime));
    std::printf("# Rods on the CUDA segment API\n\n");
    std::printf("%s (sm_%d%d, %.0f GB), CUDA runtime %d.%d, driver API %d.%d.\n", prop.name, prop.major, prop.minor,
                prop.totalGlobalMem / 1e9, runtime / 1000, runtime % 1000 / 10, driver / 1000, driver % 1000 / 10);
    std::printf("Rod radius %.1f mm, segment %.1f mm, detection radius %.2f mm per segment (pairs within %.1f mm), "
                "%.0f calls per second, motion capped at %.2f mm per call.\n",
                1e3f * kRadius, 1e3f * kSeg, 1e3f * kDetect, 2e3f * kDetect, 1.f / kDt, 1e3f * kMaxStep);
    if (!opt.csv.empty()) {
        csvFile = std::fopen(opt.csv.c_str(), "w");
        if (!csvFile)
            die("cannot open csv file");
        std::fprintf(csvFile, "scene,segments,meshlets,body_ids,query,padding_mm,budget,mean_ms,p50_ms,p95_ms,"
                              "first_ms,speedup,refreshed_mean,refreshed_max,max_neighbors,overflow_calls,"
                              "mismatched_calls,uncovered_pairs,pairs_mean,tiles_mean,bits_per_pair,bytes\n");
    }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    struct Job {
        Scene (*make)(bool quick);
        std::vector<Variant> variants;
    };
    // Padding sweep with a budget that does not overflow, then a budget sweep
    // at 0.5 mm padding.
    Configs sweep, large, shuffled;
    if (opt.quick) {
        sweep = large = {{0.5e-3f, 32}, {0.5e-3f, 512}};
        shuffled = {{0.5e-3f, 0}};
    } else {
        for (float pad : {0.f, 0.25e-3f, 0.5e-3f, 1e-3f, 2e-3f})
            sweep.push_back({pad, 512});
        for (U budget : {16u, 32u, 64u, 128u})
            sweep.push_back({0.5e-3f, budget});
        large = {{0.25e-3f, 512}, {0.5e-3f, 512}, {1e-3f, 512}, {0.5e-3f, 128}, {0.5e-3f, 256}};
        shuffled = {{0.5e-3f, 512}, {0.5e-3f, 0}};
    }
    std::vector<Job> jobs = {
        {[](bool q) { return q ? spaghetti(8, 256, 12e-3f, 1) : spaghetti(32, 1024, 12e-3f, 1); },
         {{false, false, sweep}, {false, true, shuffled}}},
        {[](bool q) { return q ? worms(1024, 4, 2) : worms(8192, 4, 2); }, {{false, false, sweep}}},
        {[](bool q) { return q ? worms(512, 8, 3) : worms(4096, 8, 3); }, {{false, false, sweep}}},
        {[](bool q) { return q ? worms(256, 16, 4) : worms(2048, 16, 4); }, {{false, false, sweep}}},
        {[](bool q) { return q ? bundle(16, 128) : bundle(64, 512); }, {{false, false, sweep}, {true, false, sweep}}},
        {[](bool q) { return q ? spaghetti(16, 512, 12e-3f, 5) : spaghetti(64, 2048, 16e-3f, 5); },
         {{false, false, large}}},
    };
    std::vector<cudaEvent_t> ev;
    for (auto &job : jobs) {
        Scene sc = job.make(opt.quick);
        if (opt.quick)
            sc.calls = 360;
        if (!opt.scene.empty() && sc.name.find(opt.scene) == std::string::npos)
            continue;
        while (ev.size() < 2 * sc.calls) {
            cudaEvent_t e;
            CK(cudaEventCreate(&e));
            ev.push_back(e);
        }
        float *traj = nullptr;
        CK(cudaMalloc(&traj, sizeof(float) * 3 * size_t(sc.V()) * sc.calls));
        std::fprintf(stderr, "simulating %s ...\n", sc.name.c_str());
        SimOut so = simulate(sc, traj, s);
        std::printf("\n## %s\n\n%s. %u vertices, %u segments, %u calls (%.2f s).\n", sc.name.c_str(),
                    sc.about.c_str(), sc.V(), sc.S(), sc.calls, sc.calls * kDt);
        std::printf("Trajectory: largest move per call %.2f mm (%.2f radii). Touching rods overlap by more than "
                    "half a radius in %.3f%% of %llu contacts; the deepest overlap is %.0f%% of the radius. "
                    "Largest stretch at the end %.2f%%, %s. Pairs per call %.0f mean, %llu max.\n",
                    1e3f * so.maxMove, so.maxMove / kRadius, so.touching ? 100.0 * so.deep / so.touching : 0.0,
                    so.touching, 100.f * so.deepest / kRadius, 100.f * so.maxStrain,
                    so.finite ? "all positions finite" : "NON-FINITE POSITIONS", so.meanPairs, so.maxPairs);
        std::fflush(stdout);
        for (auto &var : job.variants) {
            Replay r = makeReplay(sc, traj, var.labels, var.shuffled);
            std::fprintf(stderr, "replaying %s ...\n", r.name.c_str());
            runReplay(r, so.maxPairs, opt, var.configs, s, ev);
        }
        CK(cudaFree(traj));
    }
    for (auto e : ev)
        CK(cudaEventDestroy(e));
    CK(cudaStreamDestroy(s));
    if (csvFile)
        std::fclose(csvFile);
    return 0;
}
} // namespace rods

int main(int argc, char **argv) { return rods::run(argc, argv); }
