#include "fcd_mesh.hpp"
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>

namespace fcd {

static inline uint64_t makeEdgeKey(uint32_t a, uint32_t b) {
    uint32_t lo = a < b ? a : b;
    uint32_t hi = a < b ? b : a;
    return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

// ID-independent adjacency tables. Mirrors the "ID-independent adjacency tables" section of
// CollisionMesh.swift rule for rule; see the comments there. Ties compare exact values, so keep the
// arithmetic in the same order as the Swift code and do not let the compiler fuse multiply-adds.
// GCC ignores this pragma; its default x86-64 flags emit no FMA here (build with -ffp-contract=off
// when targeting FMA hardware to keep the tables bit-identical to the Swift builder).
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
// buildEdgeAdj8 runs its ranking lambdas once per candidate edge; clang does not inline them on its own.
#if defined(__clang__)
#define FCD_ALWAYS_INLINE __attribute__((always_inline))
#else
#define FCD_ALWAYS_INLINE
#endif
namespace {
struct Pt3 {
    double x, y, z;
};

inline Pt3 operator-(const Pt3& p, const Pt3& q) { return {p.x - q.x, p.y - q.y, p.z - q.z}; }
inline Pt3 operator-(const Pt3& p) { return {-p.x, -p.y, -p.z}; }
inline bool operator!=(const Pt3& p, const Pt3& q) { return p.x != q.x || p.y != q.y || p.z != q.z; }
inline double dot3(const Pt3& p, const Pt3& q) { return p.x * q.x + p.y * q.y + p.z * q.z; }

// Unit vector; false for a zero vector.
inline bool unit3(const Pt3& d, Pt3& out) {
    const double len2 = dot3(d, d);
    if (!(len2 > 0.0)) return false;
    const double len = std::sqrt(len2);
    out = {d.x / len, d.y / len, d.z / len};
    return true;
}

// x, then y, then z decide (the first that differs, by !=, NaN included). Written without branches,
// which shuffled IDs make unpredictable.
inline bool lexLess(const Pt3& p, const Pt3& q) {
    return (p.x < q.x) | ((p.x == q.x) & ((p.y < q.y) | ((p.y == q.y) & (p.z < q.z))));
}

inline Pt3 restPoint(const float* rest, size_t v) {
    return {static_cast<double>(rest[v * 3]), static_cast<double>(rest[v * 3 + 1]), static_cast<double>(rest[v * 3 + 2])};
}

// Face centroid, summed in lexicographic order so the result does not depend on the corner order.
inline Pt3 restCentroid(Pt3 p0, Pt3 p1, Pt3 p2) {
    if (lexLess(p1, p0)) std::swap(p0, p1);
    if (lexLess(p2, p1)) std::swap(p1, p2);
    if (lexLess(p1, p0)) std::swap(p0, p1);
    return {(p0.x + p1.x + p2.x) / 3.0, (p0.y + p1.y + p2.y) / 3.0, (p0.z + p1.z + p2.z) / 3.0};
}
} // namespace

void CollisionMesh::buildVertFace2() {
    vertFace2.assign(static_cast<size_t>(vertexCount) * 2, UINT32_MAX);
    if (faceCount == 0) return;
    // Faces stream past in ID order, which is the order each vertex compares its incident faces in.
    // The first pass keeps each vertex's running first choice in out[v * 2], the second pass (which
    // needs the first choice's direction) its running second choice in out[v * 2 + 1].
    const float* rest = restPositions.data();
    const uint32_t* face = faces.data();
    uint32_t* out = vertFace2.data();
    std::vector<Pt3> centroid(faceCount);
    std::vector<double> key(static_cast<size_t>(vertexCount) * 2);
    std::vector<Pt3> firstDirection(vertexCount);
    std::vector<char> hasFirstDirection(vertexCount);
    // Take f if the slot is empty or k is lower (on equal k, if f's centroid is lexicographically lower).
    auto offer = [&](size_t v, size_t slot, uint32_t f, double k) {
        const size_t i = v * 2 + slot;
        const uint32_t current = out[i];
        const double held = key[i];
        const bool empty = current == UINT32_MAX;
        const bool lowerCentroid = lexLess(centroid[f], centroid[empty ? f : current]);
        const bool take = empty | (k < held) | ((k == held) & lowerCentroid);
        out[i] = take ? f : current;
        key[i] = take ? k : held;
    };
    for (uint32_t f = 0; f < faceCount; ++f) {
        const uint32_t* fv = face + static_cast<size_t>(f) * 3;
        const uint32_t i0 = fv[0], i1 = fv[1], i2 = fv[2];
        const Pt3 p0 = restPoint(rest, i0), p1 = restPoint(rest, i1), p2 = restPoint(rest, i2);
        centroid[f] = restCentroid(p0, p1, p2);
        if (i0 != i1 && i1 != i2 && i2 != i0) {
            Pt3 u01{}, u12{}, u20{};
            const bool h01 = unit3(p1 - p0, u01), h12 = unit3(p2 - p1, u12), h20 = unit3(p0 - p2, u20);
            offer(i0, 0, f, h01 && h20 ? dot3(u01, -u20) : 2.0);
            offer(i1, 0, f, h01 && h12 ? dot3(-u01, u12) : 2.0);
            offer(i2, 0, f, h20 && h12 ? dot3(u20, -u12) : 2.0);
            continue;
        }
        // A repeated vertex: the corner spans the vertices other than v, and a face counts once per vertex.
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t v = fv[k];
            if ((k >= 1 && v == i0) || (k == 2 && v == i1)) continue;
            uint32_t others[3];
            int otherCount = 0;
            for (uint32_t j = 0; j < 3; ++j) {
                if (fv[j] != v) others[otherCount++] = fv[j];
            }
            double c = 2.0;
            Pt3 u{}, w{};
            if (otherCount == 2) {
                const Pt3 pv = restPoint(rest, v);
                if (unit3(restPoint(rest, others[0]) - pv, u) && unit3(restPoint(rest, others[1]) - pv, w)) c = dot3(u, w);
            }
            offer(v, 0, f, c);
        }
    }
    for (uint32_t f = 0; f < faceCount; ++f) {
        const uint32_t* fv = face + static_cast<size_t>(f) * 3;
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t v = fv[k];
            if ((k >= 1 && v == fv[0]) || (k == 2 && v == fv[1])) continue;
            const uint32_t first = out[static_cast<size_t>(v) * 2];
            if (first == f) continue;
            const Pt3 pv = restPoint(rest, v);
            if (out[static_cast<size_t>(v) * 2 + 1] == UINT32_MAX) {
                hasFirstDirection[v] = unit3(centroid[first] - pv, firstDirection[v]);
            }
            double opposition = 2.0;
            Pt3 d;
            if (hasFirstDirection[v] && unit3(centroid[f] - pv, d)) opposition = dot3(d, firstDirection[v]);
            offer(v, 1, f, opposition);
        }
    }
}

void CollisionMesh::buildEdgeAdj8(bool edgesMayRepeat, size_t wideDegree) {
    edgeAdj8.assign(static_cast<size_t>(edgeCount) * 8, UINT32_MAX);
    if (edgeCount == 0) return;
    const float* rest = restPositions.data();
    const uint32_t* edge = edges.data();
    auto point = [rest](size_t v) { return restPoint(rest, v); };
    // Half-edges grouped by vertex (CSR), in edge-ID order: the far vertex, the edge, and the unit
    // direction towards the far vertex. A self-loop is listed once, with no direction.
    std::vector<size_t> start(static_cast<size_t>(vertexCount) + 1, 0);
    for (size_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edge[e * 2], b = edge[e * 2 + 1];
        ++start[a + 1];
        if (b != a) ++start[b + 1];
    }
    size_t maxDegree = 0;
    for (size_t v = 0; v < vertexCount; ++v) {
        maxDegree = std::max(maxDegree, start[v + 1]);
        start[v + 1] += start[v];
    }
    const size_t halfCount = start[vertexCount];
    struct Half {
        double x, y, z;
        uint32_t far, edge;
        bool hasDir;
    };
    std::vector<Half> half(halfCount);
    std::vector<size_t> halfAt(static_cast<size_t>(edgeCount) * 2);  // the half-edges at edges[e * 2 + k]
    std::vector<size_t> cursor(start.begin(), start.end() - 1);
    for (size_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edge[e * 2], b = edge[e * 2 + 1];
        Pt3 u{0.0, 0.0, 0.0};
        const bool valid = unit3(point(b) - point(a), u);
        size_t h = cursor[a]++;
        half[h] = {u.x, u.y, u.z, b, static_cast<uint32_t>(e), valid};
        halfAt[e * 2] = h;
        halfAt[e * 2 + 1] = h;
        if (b == a) continue;
        h = cursor[b]++;
        half[h] = {-u.x, -u.y, -u.z, a, static_cast<uint32_t>(e), valid};
        halfAt[e * 2 + 1] = h;
    }
    // Apex of the face in which x -> y appears in winding order, per edge and direction (0: lower ID
    // first). A directed edge in several faces keeps the apex whose rest position is lexicographically
    // smallest. faceEdges names the edge (the highest-ID copy of a repeated edge) joining each side.
    std::vector<uint32_t> apex(static_cast<size_t>(edgeCount) * 2, UINT32_MAX);
    for (size_t f = 0; f < faceCount; ++f) {
        const uint32_t* fv = faces.data() + f * 3;
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t x = fv[k], y = fv[(k + 1) % 3], z = fv[(k + 2) % 3];
            const uint32_t side = faceEdges[f * 3 + k];
            if (x == y || y == z || z == x || side == UINT32_MAX) continue;
            const size_t i = static_cast<size_t>(side) * 2 + (x < y ? 0 : 1);
            if (apex[i] == UINT32_MAX || lexLess(point(z), point(apex[i]))) apex[i] = z;
        }
    }
    const bool finite = std::all_of(restPositions.begin(), restPositions.end(), [](float x) { return std::isfinite(x); });
    // High-valence vertices: valid half-edges sorted by one direction component (see rank below).
    const bool wide = maxDegree >= wideDegree && finite;
    std::vector<size_t> sortedHalf, sortedEnd;
    std::vector<double> sortedKey;
    std::vector<int> sortAxis;
    auto component = [&](size_t h, int axis) { return axis == 0 ? half[h].x : (axis == 1 ? half[h].y : half[h].z); };
    if (wide) {
        sortedHalf.resize(halfCount);
        sortedKey.resize(halfCount);
        sortedEnd.resize(vertexCount);
        sortAxis.resize(vertexCount);
        for (size_t v = 0; v < vertexCount; ++v) {
            if (start[v + 1] - start[v] < wideDegree) continue;
            size_t n = 0;
            const double inf = std::numeric_limits<double>::infinity();
            double low[3] = {inf, inf, inf}, high[3] = {-inf, -inf, -inf};
            for (size_t h = start[v]; h < start[v + 1]; ++h) {
                if (!half[h].hasDir) continue;
                sortedHalf[start[v] + n++] = h;
                const double d[3] = {half[h].x, half[h].y, half[h].z};
                for (int c = 0; c < 3; ++c) { low[c] = std::min(low[c], d[c]); high[c] = std::max(high[c], d[c]); }
            }
            const double sx = high[0] - low[0], sy = high[1] - low[1], sz = high[2] - low[2];
            const int axis = sx >= sy && sx >= sz ? 0 : (sy >= sz ? 1 : 2);
            std::sort(sortedHalf.begin() + start[v], sortedHalf.begin() + start[v] + n,
                      [&](size_t p, size_t q) { return component(p, axis) < component(q, axis); });
            for (size_t i = start[v]; i < start[v] + n; ++i) sortedKey[i] = component(sortedHalf[i], axis);
            sortedEnd[v] = start[v] + n;
            sortAxis[v] = axis;
        }
    }

    // Candidate ranking key: class (2 = leading wing, 1 = trailing wing, 0 = other), straightness
    // (cosine to the edge direction, -2 when undefined), then the far vertex's rest position, then
    // list order (half-edge index; none for jumps).
    auto straighter = [&](double s1, int64_t h1, double s2, int64_t h2, bool byOrder) FCD_ALWAYS_INLINE {
        if (s1 != s2) return s1 > s2;
        const Pt3 p = point(half[h1].far), q = point(half[h2].far);
        if (p != q) return lexLess(p, q);
        return byOrder && h1 < h2;
    };
    auto straightness = [&](size_t h, const Pt3& q, bool qValid) {
        return qValid && half[h].hasDir ? half[h].x * q.x + half[h].y * q.y + half[h].z * q.z : -2.0;
    };
    // A unit half-edge direction whose component differs from the unit query's by `gap` has
    // straightness at most 1 - gap * gap / 2 (up to rounding, covered by the margin).
    auto bound = [](double gap) { return 1.0 - gap * gap / 2.0 + 1e-9; };
    // The half-edges of a high-valence vertex in order of their sort-axis component, nearest to the
    // query's first.
    struct OutwardScan {
        const double* key;
        const size_t* half;
        int64_t first, end, down, up;
        double target;
        bool next(size_t& h, double& gap) {
            const double gapDown = down >= first ? target - key[down] : std::numeric_limits<double>::infinity();
            const double gapUp = up < end ? key[up] - target : std::numeric_limits<double>::infinity();
            if (std::isinf(gapDown) && std::isinf(gapUp)) return false;
            if (gapDown <= gapUp) { h = half[down--]; gap = gapDown; } else { h = half[up++]; gap = gapUp; }
            return true;
        }
    };
    auto outwards = [&](size_t v, const Pt3& q) {
        const double target = sortAxis[v] == 0 ? q.x : (sortAxis[v] == 1 ? q.y : q.z);
        size_t low = start[v], high = sortedEnd[v];
        while (low < high) {
            const size_t mid = (low + high) / 2;
            if (sortedKey[mid] < target) low = mid + 1; else high = mid;
        }
        return OutwardScan{sortedKey.data(), sortedHalf.data(), static_cast<int64_t>(start[v]),
                           static_cast<int64_t>(sortedEnd[v]), static_cast<int64_t>(low) - 1, static_cast<int64_t>(low), target};
    };
    // Per endpoint: the top six (half-edge, class, straightness); the six best straightness values.
    int64_t top[12];
    int topClass[12];
    double topStraight[12];
    double bestValues[6];
    struct Ranking {
        int count = 0;
        int64_t straightest = -1;
        double straightestValue = 0.0;
    };
    // Offer half-edge h (straightness s, class cls) to the ranking in top[base...].
    auto consider = [&](Ranking& r, int base, int64_t h, double s, int cls) FCD_ALWAYS_INLINE {
        int64_t* tops = top + base;
        int* topClasses = topClass + base;
        double* topStraights = topStraight + base;
        // Cheap rejection of a candidate that can change neither result.
        if (r.count == 6 && cls == 0 && !(s >= topStraights[5]) && !(s >= r.straightestValue)) return;
        if (r.straightest < 0 || straighter(s, h, r.straightestValue, r.straightest, true)) {
            r.straightest = h;
            r.straightestValue = s;
        }
        auto ranksBefore = [&](int i) {
            return cls != topClasses[i] ? cls > topClasses[i] : straighter(s, h, topStraights[i], tops[i], true);
        };
        if (r.count == 6 && !ranksBefore(5)) return;
        int i = r.count == 6 ? 5 : r.count;
        if (r.count < 6) ++r.count;
        while (i > 0 && ranksBefore(i - 1)) {
            tops[i] = tops[i - 1]; topClasses[i] = topClasses[i - 1]; topStraights[i] = topStraights[i - 1];
            --i;
        }
        tops[i] = h; topClasses[i] = cls; topStraights[i] = s;
    };
    // Keep the six largest straightness values offered so far in bestValues[0 .. n).
    auto countValue = [&](int& n, double s) {
        if (n == 6 && !(s > bestValues[5])) return;
        int i = n == 6 ? 5 : n;
        if (n < 6) ++n;
        while (i > 0 && s > bestValues[i - 1]) { bestValues[i] = bestValues[i - 1]; --i; }
        bestValues[i] = s;
    };
    // The edges at v other than those joining v to w (other than e when e is a self-loop): the six
    // best-ranked into top[base...], in rank order, and the straightest. q is the unit direction
    // from w to v.
    auto rank = [&](size_t v, size_t w, size_t e, int64_t lead, int64_t trail, const Pt3& q, bool qValid,
                    int base, int64_t& straightest) FCD_ALWAYS_INLINE {
        Ranking r;
        if (!(wide && v != w && qValid && start[v + 1] - start[v] >= wideDegree)) {
            for (size_t h = start[v]; h < start[v + 1]; ++h) {
                const int64_t o = half[h].far;
                if (v != w ? o == static_cast<int64_t>(w) : half[h].edge == e) continue;
                consider(r, base, static_cast<int64_t>(h), straightness(h, q, qValid), o == lead ? 2 : (o == trail ? 1 : 0));
            }
            straightest = r.straightest;
            return r.count;
        }
        // High valence: with finite positions the ranking is a strict total order, so the candidates
        // can be offered in any order. Offer the wings (found from the apex side), then the others
        // outwards from q, and stop once the bound drops below the sixth-best straightness offered:
        // six candidates then rank ahead of every half-edge not yet visited.
        int valueCount = 0;
        for (int wing = 0; wing < 2; ++wing) {
            const int64_t z = wing == 0 ? lead : trail;
            if (z < 0 || (wing == 1 && z == lead)) continue;
            const bool fromZ = start[z + 1] - start[z] <= start[v + 1] - start[v];
            const size_t x = fromZ ? static_cast<size_t>(z) : v, y = fromZ ? v : static_cast<size_t>(z);
            for (size_t h = start[x]; h < start[x + 1]; ++h) {
                if (half[h].far != y) continue;
                const size_t e2 = half[h].edge;
                const size_t hv = fromZ ? halfAt[e2 * 2 + (edge[e2 * 2] == v ? 0 : 1)] : h;
                const double s = straightness(hv, q, true);
                consider(r, base, static_cast<int64_t>(hv), s, 2 - wing);
                countValue(valueCount, s);
            }
        }
        OutwardScan scan = outwards(v, q);
        size_t h;
        double gap;
        while (scan.next(h, gap)) {
            if (valueCount == 6 && bound(gap) < bestValues[5]) break;
            const int64_t o = half[h].far;
            if (o == static_cast<int64_t>(w) || o == lead || o == trail) continue;
            const double s = straightness(h, q, true);
            consider(r, base, static_cast<int64_t>(h), s, 0);
            countValue(valueCount, s);
        }
        // Half-edges without a direction (straightness -2) were not sorted.
        if (valueCount < 6 || bestValues[5] <= -2.0) {
            for (size_t k = start[v]; k < start[v + 1]; ++k) {
                if (half[k].hasDir) continue;
                const int64_t o = half[k].far;
                if (o == static_cast<int64_t>(w) || o == lead || o == trail) continue;
                consider(r, base, static_cast<int64_t>(k), -2.0, 0);
            }
        }
        straightest = r.straightest;
        return r.count;
    };
    // The jump from v through the half-edge `via` (to x): the straightest edge at x that touches
    // neither endpoint of the edge (a, b), first in list order on ties.
    auto jump = [&](size_t via, size_t a, size_t b) -> int64_t {
        const size_t x = half[via].far;
        const Pt3 q{half[via].x, half[via].y, half[via].z};
        const bool qValid = half[via].hasDir;
        int64_t best = -1;
        double bestValue = 0.0;
        if (!(wide && qValid && start[x + 1] - start[x] >= wideDegree)) {
            for (size_t h = start[x]; h < start[x + 1]; ++h) {
                const size_t o = half[h].far;
                if (o == a || o == b) continue;
                const double s = straightness(h, q, qValid);
                if (best < 0 || straighter(s, static_cast<int64_t>(h), bestValue, best, false)) { best = static_cast<int64_t>(h); bestValue = s; }
            }
            return best;
        }
        OutwardScan scan = outwards(x, q);
        size_t h;
        double gap;
        while (scan.next(h, gap)) {
            if (best >= 0 && bound(gap) < bestValue) break;
            const size_t o = half[h].far;
            if (o == a || o == b) continue;
            const double s = straightness(h, q, true);
            if (best < 0 || straighter(s, static_cast<int64_t>(h), bestValue, best, true)) { best = static_cast<int64_t>(h); bestValue = s; }
        }
        if (best < 0) {
            for (size_t k = start[x]; k < start[x + 1]; ++k) {
                const size_t o = half[k].far;
                if (half[k].hasDir || o == a || o == b) continue;
                if (best < 0 || straighter(-2.0, static_cast<int64_t>(k), bestValue, best, true)) { best = static_cast<int64_t>(k); bestValue = -2.0; }
            }
        }
        return best;
    };

    // Whether rank(v, w, ...) scans every edge at v (rather than searching outwards).
    auto scansAll = [&](size_t v, size_t w, bool qValid) {
        return !(wide && v != w && qValid && start[v + 1] - start[v] >= wideDegree);
    };
    // The jumps reuse the rankings. With finite rest positions the jump from v through `via` (to x) is
    // the straightest edge at x not joining x to v, unless that edge leads to the other endpoint.
    // rankedStraightest[h], for a half-edge h from x to v whose ranking scanned every edge at x, is
    // that straightest edge (-1 for none); kUnranked for the other half-edges.
    constexpr int64_t kUnranked = -2;
    std::vector<int64_t> rankedStraightest(finite ? halfCount : 0, kUnranked);
    std::vector<int64_t> viaOf(static_cast<size_t>(edgeCount) * 2, -1);  // the straightest edge at s, at t
    for (size_t e = 0; e < edgeCount; ++e) {
        const size_t a = edge[e * 2], b = edge[e * 2 + 1];
        const bool bFirst = lexLess(point(b), point(a));
        const size_t s = bFirst ? b : a, t = bFirst ? a : b;
        int64_t leadS = -1, leadT = -1;
        if (s != t) {
            size_t c = e;
            if (edgesMayRepeat) {
                // Repeated edges share the wings of the highest-ID copy (see faceEdges).
                const bool fromA = start[a + 1] - start[a] <= start[b + 1] - start[b];
                const size_t x = fromA ? a : b, y = fromA ? b : a;
                for (size_t h = start[x]; h < start[x + 1]; ++h) {
                    if (half[h].far == y && half[h].edge > c) c = half[h].edge;
                }
            }
            const uint32_t zs = apex[c * 2 + (s < t ? 0 : 1)], zt = apex[c * 2 + (t < s ? 0 : 1)];
            leadS = zs == UINT32_MAX ? -1 : static_cast<int64_t>(zs);
            leadT = zt == UINT32_MAX ? -1 : static_cast<int64_t>(zt);
        }
        // Unit direction from a to b; the direction from t to s is the one into s.
        const size_t ha = halfAt[e * 2];
        const Pt3 u{half[ha].x, half[ha].y, half[ha].z};
        const bool uValid = half[ha].hasDir;
        int64_t viaS = -1, viaT = -1;
        const int rs = rank(s, t, e, leadS, leadT, s == b ? u : -u, uValid, 0, viaS);
        const int rt = s == t ? 0 : rank(t, s, e, leadT, leadS, t == b ? u : -u, uValid, 6, viaT);
        if (finite && s != t) {
            if (scansAll(s, t, uValid)) rankedStraightest[halfAt[e * 2 + (s == a ? 0 : 1)]] = viaS;
            if (scansAll(t, s, uValid)) rankedStraightest[halfAt[e * 2 + (t == a ? 0 : 1)]] = viaT;
        }
        viaOf[e * 2] = viaS;
        viaOf[e * 2 + 1] = viaT;
        uint32_t* row = edgeAdj8.data() + e * 8;
        int n = 0, i = 0, j = 0;
        while (n < 6 && (i < rs || j < rt)) {
            if (i < rs) row[n++] = half[top[i++]].edge;
            if (n < 6 && j < rt) row[n++] = half[top[6 + j++]].edge;
        }
    }
    // Two-hop jumps: from each endpoint along its straightest edge, then straight on.
    for (size_t e = 0; e < edgeCount; ++e) {
        const size_t a = edge[e * 2], b = edge[e * 2 + 1];
        uint32_t* row = edgeAdj8.data() + e * 8;
        int slot = 6;
        for (int side = 0; side < 2; ++side) {
            const int64_t via = viaOf[e * 2 + side];
            if (via < 0) continue;
            const size_t x = half[via].far;
            if (x == a || x == b) continue;
            int64_t best = kUnranked;
            if (finite) {
                const size_t e2 = half[via].edge;
                best = rankedStraightest[halfAt[e2 * 2 + (edge[e2 * 2] == x ? 0 : 1)]];
                if (best >= 0 && (half[best].far == a || half[best].far == b)) best = kUnranked;
            }
            if (best == kUnranked) best = jump(static_cast<size_t>(via), a, b);
            if (best >= 0 && (slot == 6 || row[6] != half[best].edge)) row[slot++] = half[best].edge;
        }
    }
}

bool CollisionMesh::facesAreInRange(const uint32_t* facesPtr, uint32_t fCount, uint32_t vCount) {
    const size_t indexCount = static_cast<size_t>(fCount) * 3;
    for (size_t i = 0; i < indexCount; ++i) {
        if (facesPtr[i] >= vCount) return false;
    }
    return true;
}

namespace {
// Open-addressing (linear probing) map from an undirected edge key to an edge ID. Vertex IDs are below
// UINT32_MAX, so no key equals kNoKey.
class EdgeIdMap {
public:
    static constexpr uint64_t kNoKey = UINT64_MAX;
    explicit EdgeIdMap(size_t expected) { resize(expected); }
    // The ID stored for key, or UINT32_MAX.
    uint32_t find(uint64_t key) const {
        const size_t i = probe(key);
        return keys_[i] == key ? ids_[i] : UINT32_MAX;
    }
    // Store id for key, replacing any earlier ID.
    void assign(uint64_t key, uint32_t id) {
        size_t i = probe(key);
        if (keys_[i] != key) {
            if ((count_ + 1) * 2 > keys_.size()) {
                resize(count_ + 1);
                i = probe(key);
            }
            keys_[i] = key;
            ++count_;
        }
        ids_[i] = id;
    }
    // The ID stored for key; stores and returns id if key has none yet.
    uint32_t findOrAdd(uint64_t key, uint32_t id) {
        size_t i = probe(key);
        if (keys_[i] == key) return ids_[i];
        if ((count_ + 1) * 2 > keys_.size()) {
            resize(count_ + 1);
            i = probe(key);
        }
        keys_[i] = key;
        ids_[i] = id;
        ++count_;
        return id;
    }

private:
    size_t probe(uint64_t key) const {
        size_t i = static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> shift_);
        while (keys_[i] != key && keys_[i] != kNoKey) i = (i + 1) & mask_;
        return i;
    }
    // At most half the slots are used.
    void resize(size_t needed) {
        size_t slots = 16;
        int bits = 4;
        while (slots < needed * 2) { slots <<= 1; ++bits; }
        if (slots <= keys_.size()) return;
        std::vector<uint64_t> oldKeys(slots, kNoKey);
        std::vector<uint32_t> oldIds(slots);
        oldKeys.swap(keys_);  // keys_ is now the empty larger table
        oldIds.swap(ids_);
        mask_ = slots - 1;
        shift_ = 64 - bits;
        for (size_t j = 0; j < oldKeys.size(); ++j) {
            if (oldKeys[j] == kNoKey) continue;
            const size_t i = probe(oldKeys[j]);
            keys_[i] = oldKeys[j];
            ids_[i] = oldIds[j];
        }
    }
    std::vector<uint64_t> keys_;
    std::vector<uint32_t> ids_;
    size_t mask_ = 0, count_ = 0;
    int shift_ = 64;
};

// Lists above this length are tested for membership with a stamp array instead of a scan.
constexpr size_t kScanLimit = 16;
} // namespace

CollisionMesh::CollisionMesh(
    const float* restPosPtr,
    uint32_t vCount,
    const uint32_t* facesPtr,
    uint32_t fCount,
    const uint32_t* explicitEdgesPtr,
    uint32_t explicitEdgeCount,
    bool useExplicitEdges
) {
    vertexCount = vCount;
    faceCount = fCount;
    if (restPosPtr && vCount > 0u) {
        restPositions.assign(restPosPtr, restPosPtr + static_cast<size_t>(vCount) * 3);
    }
    if (facesPtr && fCount > 0u) {
        faces.assign(facesPtr, facesPtr + static_cast<size_t>(fCount) * 3);
    }

    // 1) Build unique undirected edges (or use caller-provided edge list) + faceEdges in one pass.
    // Extracted edges are numbered in order of first appearance; a repeated explicit edge maps to its
    // highest-ID copy.
    const bool hasExplicitEdges = useExplicitEdges || (explicitEdgesPtr != nullptr);
    faceEdges.assign(static_cast<size_t>(fCount) * 3, UINT32_MAX);
    if (hasExplicitEdges) {
        if (explicitEdgesPtr && explicitEdgeCount > 0u) {
            edges.assign(explicitEdgesPtr, explicitEdgesPtr + static_cast<size_t>(explicitEdgeCount) * 2);
            EdgeIdMap edgeKeyToId(explicitEdgeCount);
            for (uint32_t e = 0; e < explicitEdgeCount; ++e) {
                edgeKeyToId.assign(makeEdgeKey(edges[e * 2], edges[e * 2 + 1]), e);
            }
            for (size_t i = 0; i < static_cast<size_t>(fCount) * 3; ++i) {
                const size_t base = i - i % 3;
                faceEdges[i] = edgeKeyToId.find(makeEdgeKey(faces[i], faces[i % 3 == 2 ? base : i + 1]));
            }
        }
    } else {
        edges.reserve(static_cast<size_t>(fCount) * 3);
        // A closed manifold mesh has 1.5 edges per face; the map grows if there are more.
        EdgeIdMap edgeKeyToId(static_cast<size_t>(fCount) * 3 / 2);
        for (uint32_t f = 0; f < fCount; ++f) {
            const size_t base = static_cast<size_t>(f) * 3;
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t a = faces[base + k];
                const uint32_t b = faces[base + ((k + 1) % 3)];
                const uint32_t next = static_cast<uint32_t>(edges.size() / 2);
                const uint32_t id = edgeKeyToId.findOrAdd(makeEdgeKey(a, b), next);
                if (id == next) {
                    edges.push_back(a < b ? a : b);
                    edges.push_back(a < b ? b : a);
                }
                faceEdges[base + k] = id;
            }
        }
    }
    edgeCount = static_cast<uint32_t>(edges.size() / 2);

    // Two incident faces per vertex for reverse-neighbor feedback, chosen from the rest geometry so
    // that the choice does not depend on how the caller numbered its faces.
    buildVertFace2();

    // 2) Compute average edge length + vertex 1-ring adjacency (CSR: the neighbours of v are
    // ring[ringStart[v] .. ringStart[v + 1]), in edge-ID order; a self-loop is listed twice)
    std::vector<size_t> ringStart(static_cast<size_t>(vCount) + 1, 0);
    for (uint32_t e = 0; e < edgeCount; ++e) {
        ++ringStart[edges[e * 2] + static_cast<size_t>(1)];
        ++ringStart[edges[e * 2 + 1] + static_cast<size_t>(1)];
    }
    for (size_t v = 0; v < vCount; ++v) ringStart[v + 1] += ringStart[v];
    std::vector<uint32_t> ring(ringStart[vCount]);
    {
        std::vector<size_t> cursor(ringStart.begin(), ringStart.end() - 1);
        for (uint32_t e = 0; e < edgeCount; ++e) {
            const uint32_t a = edges[e * 2];
            const uint32_t b = edges[e * 2 + 1];
            ring[cursor[a]++] = b;
            ring[cursor[b]++] = a;
        }
    }
    double lenSum = 0.0;
    for (uint32_t e = 0; e < edgeCount; ++e) {
        const uint32_t a = edges[e * 2];
        const uint32_t b = edges[e * 2 + 1];
        const float dx = restPositions[b * 3 + 0] - restPositions[a * 3 + 0];
        const float dy = restPositions[b * 3 + 1] - restPositions[a * 3 + 1];
        const float dz = restPositions[b * 3 + 2] - restPositions[a * 3 + 2];
        lenSum += static_cast<double>(std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    avgEdgeLen = edgeCount > 0 ? static_cast<float>(lenSum / static_cast<double>(edgeCount)) : 0.01f;

    // 3) Connected components (BFS) so multi-layer garments split cleanly in BVH8
    compIds.assign(vCount, UINT32_MAX);
    uint32_t nextComp = 0;
    {
        std::vector<uint32_t> queue(vCount);
        for (uint32_t v = 0; v < vCount; ++v) {
            if (compIds[v] != UINT32_MAX) continue;
            compIds[v] = nextComp;
            size_t head = 0, tail = 0;
            queue[tail++] = v;
            while (head < tail) {
                const uint32_t cur = queue[head++];
                for (size_t i = ringStart[cur]; i < ringStart[cur + static_cast<size_t>(1)]; ++i) {
                    const uint32_t nb = ring[i];
                    if (compIds[nb] == UINT32_MAX) {
                        compIds[nb] = nextComp;
                        queue[tail++] = nb;
                    }
                }
            }
            ++nextComp;
        }
    }

    // 4) Pure 1-ring vertAdj8 (for BVH8 lazy leaf 1-ring exclusion) + Graph-JFA vertGraph8
    vertAdj8.assign(static_cast<size_t>(vCount) * 8, UINT32_MAX);
    vertGraph8.assign(static_cast<size_t>(vCount) * 8, UINT32_MAX);
    std::vector<uint32_t> vertStamp;  // vertStamp[n] == v: n is in the 1-ring of v (long rings only)
    for (uint32_t v = 0; v < vCount; ++v) {
        const uint32_t* r1 = ring.data() + ringStart[v];
        const size_t r1Size = ringStart[static_cast<size_t>(v) + 1] - ringStart[v];
        const size_t nAdj = std::min<size_t>(8, r1Size);
        for (size_t i = 0; i < nAdj; ++i) {
            vertAdj8[static_cast<size_t>(v) * 8 + i] = r1[i];
        }
        size_t out = 0;
        const size_t nG = std::min<size_t>(6, r1Size);
        for (size_t i = 0; i < nG; ++i) {
            vertGraph8[static_cast<size_t>(v) * 8 + out++] = r1[i];
        }
        // Add 2-hop and 4-hop jump links for fast Graph-JFA propagation
        if (r1Size > 0 && out < 8) {
            const bool stamped = r1Size > kScanLimit;
            if (stamped) {
                if (vertStamp.empty()) vertStamp.assign(vCount, UINT32_MAX);
                for (size_t i = 0; i < r1Size; ++i) vertStamp[r1[i]] = v;
            }
            uint32_t hop2 = UINT32_MAX;
            for (size_t i = 0; i < r1Size && hop2 == UINT32_MAX; ++i) {
                const uint32_t n1 = r1[i];
                for (size_t j = ringStart[n1]; j < ringStart[n1 + static_cast<size_t>(1)]; ++j) {
                    const uint32_t n2 = ring[j];
                    if (n2 != v && !(stamped ? vertStamp[n2] == v : std::find(r1, r1 + r1Size, n2) != r1 + r1Size)) {
                        hop2 = n2;
                        break;
                    }
                }
            }
            if (hop2 != UINT32_MAX) {
                vertGraph8[static_cast<size_t>(v) * 8 + out++] = hop2;
                uint32_t cur = hop2;
                for (int step = 0; step < 2; ++step) {
                    const size_t candCount = ringStart[cur + static_cast<size_t>(1)] - ringStart[cur];
                    if (candCount > 0) {
                        const uint32_t next = ring[ringStart[cur] + (static_cast<size_t>(v) + cur) % candCount];
                        if (next != v) cur = next;
                    }
                }
                if (cur != hop2 && cur != v && out < 8) {
                    vertGraph8[static_cast<size_t>(v) * 8 + out] = cur;
                }
            }
        }
    }

    // 5) Face adjacency (edge-sharing faces + 1 2-hop face). CSR lists: the faces on each edge in
    // face order (a face twice if two of its sides are that edge), then per face the faces it shares
    // an edge with, by edge ID and then pair order, as pairwise appends would list them.
    std::vector<size_t> efStart(static_cast<size_t>(edgeCount) + 1, 0);
    for (size_t i = 0; i < static_cast<size_t>(fCount) * 3; ++i) {
        if (faceEdges[i] != UINT32_MAX) ++efStart[faceEdges[i] + static_cast<size_t>(1)];
    }
    for (size_t e = 0; e < edgeCount; ++e) efStart[e + 1] += efStart[e];
    std::vector<uint32_t> edgeFaces(efStart[edgeCount]);
    {
        std::vector<size_t> cursor(efStart.begin(), efStart.end() - 1);
        for (size_t i = 0; i < static_cast<size_t>(fCount) * 3; ++i) {
            if (faceEdges[i] != UINT32_MAX) edgeFaces[cursor[faceEdges[i]]++] = static_cast<uint32_t>(i / 3);
        }
    }
    std::vector<size_t> faStart(static_cast<size_t>(fCount) + 1, 0);
    for (size_t e = 0; e < edgeCount; ++e) {
        const size_t m = efStart[e + 1] - efStart[e];
        if (m < 2) continue;
        for (size_t i = efStart[e]; i < efStart[e + 1]; ++i) faStart[edgeFaces[i] + static_cast<size_t>(1)] += m - 1;
    }
    for (size_t f = 0; f < fCount; ++f) faStart[f + 1] += faStart[f];
    std::vector<uint32_t> fAdj(faStart[fCount]);
    {
        std::vector<size_t> cursor(faStart.begin(), faStart.end() - 1);
        for (size_t e = 0; e < edgeCount; ++e) {
            const uint32_t* fs = edgeFaces.data() + efStart[e];
            const size_t m = efStart[e + 1] - efStart[e];
            if (m < 2) continue;
            for (size_t i = 0; i < m; ++i) {
                for (size_t j = i + 1; j < m; ++j) {
                    fAdj[cursor[fs[i]]++] = fs[j];
                    fAdj[cursor[fs[j]]++] = fs[i];
                }
            }
        }
    }
    faceAdj4.assign(static_cast<size_t>(fCount) * 4, UINT32_MAX);
    std::vector<uint32_t> faceStamp;  // faceStamp[g] == f: g is adjacent to f (long lists only)
    for (uint32_t f = 0; f < fCount; ++f) {
        const uint32_t* adj = fAdj.data() + faStart[f];
        const size_t adjSize = faStart[static_cast<size_t>(f) + 1] - faStart[f];
        size_t out = 0;
        const size_t nDirect = std::min<size_t>(3, adjSize);
        for (size_t i = 0; i < nDirect; ++i) {
            faceAdj4[static_cast<size_t>(f) * 4 + out++] = adj[i];
        }
        const bool stamped = adjSize > kScanLimit;
        if (stamped) {
            if (faceStamp.empty()) faceStamp.assign(fCount, UINT32_MAX);
            for (size_t i = 0; i < adjSize; ++i) faceStamp[adj[i]] = f;
        }
        bool found2Hop = false;
        for (size_t i = 0; i < adjSize && !found2Hop; ++i) {
            const uint32_t nf = adj[i];
            for (size_t j = faStart[nf]; j < faStart[nf + static_cast<size_t>(1)]; ++j) {
                const uint32_t nnf = fAdj[j];
                if (nnf != f && !(stamped ? faceStamp[nnf] == f : std::find(adj, adj + adjSize, nnf) != adj + adjSize) && out < 4) {
                    faceAdj4[static_cast<size_t>(f) * 4 + out++] = nnf;
                    found2Hop = true;
                    break;
                }
            }
        }
    }

    // 6) Edge adjacency (up to 6 vertex-sharing edges + 2 2-hop edges), ordered by rest geometry
    buildEdgeAdj8(explicitEdgesPtr != nullptr);
}

std::vector<uint32_t> CollisionMesh::buildBvh8Order(
    const std::vector<Vec3f>& centroids,
    const std::vector<uint32_t>& compIds,
    int numLevels
) {
    const size_t n = centroids.size();
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
    if (n <= 8) return order;

    auto keyLess = [&](uint32_t a, uint32_t b, int axis, bool byComp) -> bool {
        if (byComp) {
            const uint32_t ca = compIds[a], cb = compIds[b];
            if (ca != cb) return ca < cb;
        }
        const Vec3f& pa = centroids[a];
        const Vec3f& pb = centroids[b];
        if (axis == 0) return pa.x < pb.x;
        if (axis == 1) return pa.y < pb.y;
        return pa.z < pb.z;
    };

    auto quickSelect = [&](size_t loInit, size_t hiInit, size_t k, int axis, bool byComp) {
        bool hasLowerBound = false;
        float lowerCoordinate = 0;
        uint32_t lowerComponent = 0;
        size_t lo = loInit;
        size_t hi = hiInit - 1;
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (keyLess(order[mid], order[lo], axis, byComp)) std::swap(order[lo], order[mid]);
            if (keyLess(order[hi], order[lo], axis, byComp)) std::swap(order[lo], order[hi]);
            if (keyLess(order[hi], order[mid], axis, byComp)) std::swap(order[mid], order[hi]);
            const uint32_t pivot = order[mid];
            std::swap(order[mid], order[hi]);
            const Vec3f& point = centroids[pivot];
            const float coordinate = axis == 0 ? point.x : (axis == 1 ? point.y : point.z);
            const uint32_t component = byComp ? compIds[pivot] : 0;
            size_t store = lo;
            // A previous right split removed every key below its pivot.
            if (!hasLowerBound || component != lowerComponent || coordinate != lowerCoordinate) {
                for (size_t i = lo; i < hi; ++i) {
                    if (keyLess(order[i], pivot, axis, byComp)) {
                        std::swap(order[i], order[store]);
                        ++store;
                    }
                }
            }
            std::swap(order[store], order[hi]);
            if (store == k) return;
            if (store < k) {
                hasLowerBound = true;
                lowerCoordinate = coordinate;
                lowerComponent = component;
                lo = store + 1;
            } else {
                hi = store - 1;
            }
        }
    };

    auto splitRange = [&](size_t start, size_t end, size_t mid) {
        const float big = std::numeric_limits<float>::max();
        Vec3f bLo{big, big, big};
        Vec3f bHi{-big, -big, -big};
        uint32_t minC = UINT32_MAX, maxC = 0;
        for (size_t i = start; i < end; ++i) {
            const uint32_t id = order[i];
            const Vec3f& p = centroids[id];
            bLo.x = std::min(bLo.x, p.x); bLo.y = std::min(bLo.y, p.y); bLo.z = std::min(bLo.z, p.z);
            bHi.x = std::max(bHi.x, p.x); bHi.y = std::max(bHi.y, p.y); bHi.z = std::max(bHi.z, p.z);
            const uint32_t c = compIds[id];
            if (c < minC) minC = c;
            if (c > maxC) maxC = c;
        }
        const float ex = bHi.x - bLo.x;
        const float ey = bHi.y - bLo.y;
        const float ez = bHi.z - bLo.z;
        const int axis = (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
        quickSelect(start, end, mid, axis, minC != maxC);
    };

    auto partitionPow2 = [&](auto&& self, size_t start, size_t end, size_t halfSpan, size_t smallestHalf) -> void {
        if (end - start <= 8 || halfSpan < smallestHalf) return;
        const size_t mid = start + halfSpan;
        if (mid < end) splitRange(start, end, mid);
        const size_t nextHalf = halfSpan >> 1;
        if (nextHalf >= smallestHalf) {
            self(self, start, std::min(mid, end), nextHalf, smallestHalf);
            if (mid < end) self(self, mid, end, nextHalf, smallestHalf);
        }
    };

    const int maxShift = static_cast<int>(sizeof(size_t) * 8) - 4;
    int shift = 0;
    if (numLevels > 1) {
        const int clampedLevels = std::min(numLevels - 1, maxShift / 3);
        shift = 3 * clampedLevels;
    }
    const size_t rootSpan = size_t(1) << shift;
#ifdef __APPLE__
    // Partition the top of the tree first. Every remaining subtree owns one
    // disjoint slice of the order array and uses the same serial split rule.
    constexpr size_t span = 2048;
    if (n >= 4 * span && rootSpan * 8 >= n) {
        partitionPow2(partitionPow2, 0, n, rootSpan * 4, span);
        struct Work {
            decltype(partitionPow2)& partition;
            size_t count;
        } work{partitionPow2, n};
        dispatch_apply_f((n + span - 1) / span, DISPATCH_APPLY_AUTO, &work, [](void* ptr, size_t i) {
            auto& job = *static_cast<Work*>(ptr);
            job.partition(job.partition, i * span, std::min((i + 1) * span, job.count), span / 2, 8);
        });
        return order;
    }
#endif
    partitionPow2(partitionPow2, 0, n, rootSpan * 4, 8);
    return order;
}

} // namespace fcd

#undef FCD_ALWAYS_INLINE
