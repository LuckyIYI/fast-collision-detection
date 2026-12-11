// Convert raw detector pairs into NeDO contact pairs on device (filter_rings 1).
// VT: (v, f) with v not in f and exact distance < r. EE: undirected (lo, hi) in NeDO edge ids, no shared vertex,
// distance < r, each pair once. 1-ring pairs come only from the static candidate lists (fcd keeps them only within
// 2.4 mm), so fcd's own 1-ring pairs are dropped to avoid duplicates. Two-sided EE duplicates are removed with a
// generation-stamped hash set, so no clearing is needed between calls (CUDA Graph capturable).
#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

__device__ inline double3 ld(const float* x, int i) { return make_double3(x[3 * i], x[3 * i + 1], x[3 * i + 2]); }
__device__ inline double3 sub(double3 a, double3 b) { return make_double3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline double3 add(double3 a, double3 b) { return make_double3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline double3 mul(double3 a, double s) { return make_double3(a.x * s, a.y * s, a.z * s); }
__device__ inline double dot3(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline double3 cross3(double3 a, double3 b) {
    return make_double3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ inline double clamp01(double t) { return fmin(fmax(t, 0.0), 1.0); }

__device__ inline double pointSegSq(double3 offset, double3 edge) {
    const double lenSq = dot3(edge, edge);
    const double t = lenSq > 0.0 ? clamp01(dot3(offset, edge) / lenSq) : 0.0;
    const double3 d = sub(offset, mul(edge, t));
    return dot3(d, d);
}

// Classify the projected point against the triangle's oriented edges.
__device__ double pointTriSq(double3 p, double3 a, double3 b, double3 c) {
    const double3 ab = sub(b, a), bc = sub(c, b), ca = sub(a, c);
    const double3 ap = sub(p, a), bp = sub(p, b), cp = sub(p, c);
    const double3 normal = cross3(ab, sub(c, a));
    const double areaSq = dot3(normal, normal);
    if (areaSq > 0.0 && dot3(cross3(ab, ap), normal) >= 0.0 &&
        dot3(cross3(bc, bp), normal) >= 0.0 && dot3(cross3(ca, cp), normal) >= 0.0) {
        const double height = dot3(ap, normal);
        return (height * height) / areaSq;
    }
    return fmin(fmin(pointSegSq(ap, ab), pointSegSq(bp, bc)), pointSegSq(cp, ca));
}

// Ericson 5.1.9.
__device__ double segSegSq(double3 p1, double3 q1, double3 p2, double3 q2) {
    double3 d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2);
    double a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r), c = dot3(d1, r), b = dot3(d1, d2);
    if (a == 0.0) return pointSegSq(r, d2);
    if (e == 0.0) return pointSegSq(sub(p2, p1), d1);
    const double3 normal = cross3(d1, d2);
    const double den = dot3(normal, normal);
    constexpr double relativeTol = 32.0 * DBL_EPSILON;
    double s = den > relativeTol * relativeTol * a * e
        ? clamp01(dot3(cross3(d2, r), normal) / den) : 0.0;
    double t = (b * s + f) / e;
    if (t < 0.0) s = clamp01(-c / a);
    else if (t > 1.0) s = clamp01((b - c) / a);
    t = clamp01(t);
    double3 dd = add(r, sub(mul(d1, s), mul(d2, t)));
    return dot3(dd, dd);
}

__device__ inline bool adjacent(const int* off, const int* nbr, int u, int w) {
    for (int k = off[u]; k < off[u + 1]; ++k) if (nbr[k] == w) return true;
    return false;
}

struct Args {
    const float* x;
    const uint32_t* rawCounts; const uint32_t* vtV; const uint32_t* vtF; const uint32_t* ee0; const uint32_t* ee1;
    uint32_t maxVt, maxEe;
    const int* faces; const int* edges; const int* fcd2nedo; const int* adjOff; const int* adjNbr;
    const int* locV; const int* locF; uint32_t nLocVt; const int* locA; const int* locB; uint32_t nLocEe;
    double r2; uint32_t ne;
    unsigned long long* table; uint32_t tableMask; uint32_t* gen;
    int* outV; int* outF; int* outA; int* outB; uint32_t capVt, capEe;
    uint32_t* outCounts; long long* summary;
};

__global__ void kBegin(Args g) {
    g.outCounts[0] = 0u; g.outCounts[1] = 0u; g.gen[0] += 1u;
}

__device__ inline void pushVt(const Args& g, int v, int f) {
    uint32_t s = atomicAdd(g.outCounts + 0, 1u);
    if (s < g.capVt) { g.outV[s] = v; g.outF[s] = f; }
}
__device__ inline void pushEe(const Args& g, int a, int b) {
    uint32_t s = atomicAdd(g.outCounts + 1, 1u);
    if (s < g.capEe) { g.outA[s] = a; g.outB[s] = b; }
}

__global__ void kVt(Args g) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.maxVt) {
        if (i >= min(g.rawCounts[0], g.maxVt)) return;
        int v = (int)g.vtV[i], f = (int)g.vtF[i];
        int a = g.faces[3 * f], b = g.faces[3 * f + 1], c = g.faces[3 * f + 2];
        if (v == a || v == b || v == c) return;
        if (adjacent(g.adjOff, g.adjNbr, v, a) || adjacent(g.adjOff, g.adjNbr, v, b) || adjacent(g.adjOff, g.adjNbr, v, c)) return;
        if (pointTriSq(ld(g.x, v), ld(g.x, a), ld(g.x, b), ld(g.x, c)) < g.r2) pushVt(g, v, f);
        return;
    }
    i -= g.maxVt;
    if (i >= g.nLocVt) return;
    int v = g.locV[i], f = g.locF[i];
    if (pointTriSq(ld(g.x, v), ld(g.x, g.faces[3 * f]), ld(g.x, g.faces[3 * f + 1]), ld(g.x, g.faces[3 * f + 2])) < g.r2) pushVt(g, v, f);
}

constexpr int KEY_BITS = 36;
constexpr unsigned long long KEY_MASK = (1ull << KEY_BITS) - 1ull;

__device__ bool insertOnce(const Args& g, unsigned long long key) {
    const unsigned long long stamp = (unsigned long long)g.gen[0] << KEY_BITS;
    unsigned long long h = key * 0x9E3779B97F4A7C15ull;
    uint32_t slot = (uint32_t)(h >> 40) & g.tableMask;
    for (uint32_t probe = 0; probe <= g.tableMask; ++probe) {
        unsigned long long old = g.table[slot];
        while (true) {
            if ((old & ~KEY_MASK) == stamp) {
                if ((old & KEY_MASK) == key) return false;
                break;  // occupied this generation by another key
            }
            unsigned long long prev = atomicCAS(g.table + slot, old, stamp | key);
            if (prev == old) return true;
            old = prev;
        }
        slot = (slot + 1u) & g.tableMask;
    }
    return false;
}

__global__ void kEe(Args g) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.maxEe) {
        if (i >= min(g.rawCounts[1], g.maxEe)) return;
        int a = g.fcd2nedo[g.ee0[i]], b = g.fcd2nedo[g.ee1[i]];
        int lo = min(a, b), hi = max(a, b);
        int p = g.edges[2 * lo], q = g.edges[2 * lo + 1], r = g.edges[2 * hi], s = g.edges[2 * hi + 1];
        if (lo == hi || p == r || p == s || q == r || q == s) return;
        if (adjacent(g.adjOff, g.adjNbr, p, r) || adjacent(g.adjOff, g.adjNbr, p, s) ||
            adjacent(g.adjOff, g.adjNbr, q, r) || adjacent(g.adjOff, g.adjNbr, q, s)) return;
        if (!(segSegSq(ld(g.x, p), ld(g.x, q), ld(g.x, r), ld(g.x, s)) < g.r2)) return;
        if (insertOnce(g, (unsigned long long)lo * g.ne + (unsigned long long)hi)) pushEe(g, lo, hi);
        return;
    }
    i -= g.maxEe;
    if (i >= g.nLocEe) return;
    int a = g.locA[i], b = g.locB[i];
    if (segSegSq(ld(g.x, g.edges[2 * a]), ld(g.x, g.edges[2 * a + 1]), ld(g.x, g.edges[2 * b]), ld(g.x, g.edges[2 * b + 1])) < g.r2)
        pushEe(g, a, b);
}

__global__ void kSummary(Args g) {
    // Keep NeDO's four-value readback, using the unused grid row maxima for overflow flags.
    g.summary[0] = g.outCounts[0];
    g.summary[1] = g.rawCounts[0] > g.maxVt || g.outCounts[0] > g.capVt;
    g.summary[2] = g.outCounts[1];
    g.summary[3] = g.rawCounts[1] > g.maxEe || g.outCounts[1] > g.capEe;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int32_t fcd_nedo_convert(
    const float* x, const uint32_t* rawCounts, const uint32_t* vtV, const uint32_t* vtF,
    const uint32_t* ee0, const uint32_t* ee1, uint32_t maxVt, uint32_t maxEe,
    const int* faces, const int* edges, const int* fcd2nedo, const int* adjOff, const int* adjNbr,
    const int* locV, const int* locF, uint32_t nLocVt, const int* locA, const int* locB, uint32_t nLocEe,
    double r2, uint32_t ne, unsigned long long* table, uint32_t tableMask, uint32_t* gen,
    int* outV, int* outF, int* outA, int* outB, uint32_t capVt, uint32_t capEe,
    uint32_t* outCounts, long long* summary, cudaStream_t stream) {
    // Leave room for the generation stamp and at least one free hash slot.
    if (ne >= (1u << (KEY_BITS / 2)) || tableMask < maxEe || (tableMask & (tableMask + 1u)) != 0u) return -1;
    Args g{x, rawCounts, vtV, vtF, ee0, ee1, maxVt, maxEe, faces, edges, fcd2nedo, adjOff, adjNbr,
           locV, locF, nLocVt, locA, locB, nLocEe, r2, ne, table, tableMask, gen,
           outV, outF, outA, outB, capVt, capEe, outCounts, summary};
    kBegin<<<1, 1, 0, stream>>>(g);
    const uint32_t nVt = maxVt + nLocVt, nEe = maxEe + nLocEe;
    if (nVt) kVt<<<(nVt - 1) / 256 + 1, 256, 0, stream>>>(g);
    if (nEe) kEe<<<(nEe - 1) / 256 + 1, 256, 0, stream>>>(g);
    if (summary) kSummary<<<1, 1, 0, stream>>>(g);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
