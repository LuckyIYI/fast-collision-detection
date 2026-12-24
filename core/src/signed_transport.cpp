#include "signed_transport.hpp"
#include "signed_distance.hpp"
#include "fcd_mesh.hpp"
#include "fcd_params.h"
#include "fcd_signed_transport.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Index = uint32_t;
using Word = uint32_t;
using fcd::projection::Vec;
using Primitive = FcdSignedPrimitive;
using IndexRange = FcdSignedRange;
using Directory = FcdSignedRow;
using Block = FcdSignedBlock;
static_assert(sizeof(Primitive) == 16 && sizeof(Block) == 12, "packed topology records");
static_assert(sizeof(Directory) == 8 && sizeof(IndexRange) == 8, "two words per row");
constexpr Index width = 32;
constexpr Index none = FCD_INVALID_ID;
struct Topology {
    std::vector<Index> vertices;
    std::vector<Primitive> triangles, edges;
    std::vector<Index> triOrigToMat, edgeOrigToMat;
    std::vector<Directory> rows;
    std::vector<Block> blocks;
    std::vector<IndexRange> rings;
    std::vector<Index> neighbors;
    std::vector<Index> bodyIds;
    int bodyFilter = 0; // 0 = all, 1 = selfOnly, 2 = externalOnly
};

struct Triple {
    double x, y, z;
};

Triple read(const float* p, Index i) {
    std::size_t j = 3U * i;
    return Triple{p[j], p[j + 1], p[j + 2]};
}

Triple add(Triple a, Triple b) {
    return Triple{a.x + b.x, a.y + b.y, a.z + b.z};
}

Triple scale(Triple a, double k) {
    return Triple{k * a.x, k * a.y, k * a.z};
}

// Rest centroids affect the ordering only. Every result carries its original ID.
struct Quantizer {
    Triple origin;
    double multiplier;
    static Index coordinate(double s) { return static_cast<Index>(std::clamp(s, 0., 1023.)); }
    Index key(Triple p) const {
        // Compose ten octal Hilbert digits. The state is the signed
        // permutation of local axes and the accumulated Gray parity.
        const Index v[3] = {coordinate((p.x - origin.x) * multiplier),
                            coordinate((p.y - origin.y) * multiplier),
                            coordinate((p.z - origin.z) * multiplier)};
        int axes[3] = {1, 2, 3};
        Index result = 0;
        Index parity = 0;
        for (int k = 9; k >= 0; --k) {
            for (Index i = 0; i < 3; ++i) {
                const int axis = axes[i];
                Index bit = ((v[std::abs(axis) - 1] >> k) & 1U) ^ static_cast<Index>(axis < 0);
                parity ^= bit;
                result = 2U * result + parity;
                if (bit != 0) {
                    axes[0] = -axes[0];
                } else {
                    std::swap(axes[0], axes[i]);
                }
            }
        }
        return result;
    }
};

Quantizer box(const float* xyz, Index n) {
    Triple lo = read(xyz, 0);
    Triple hi = lo;
    for (Index i = 1; i < n; ++i) {
        const Triple p = read(xyz, i);
        lo = Triple{std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = Triple{std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    double span = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1.e-12});
    return Quantizer{lo, 1023.99 / span};
}

struct Key {
    Index component, code, original;
};

bool earlier(Key a, Key b) {
    if (a.component != b.component)
        return a.component < b.component;
    if (a.code != b.code)
        return a.code < b.code;
    return a.original < b.original;
}

template <Index Corners>
void order(std::vector<Primitive>& ids, std::vector<Key>& keys, const Quantizer& grid, const float* xyz,
           const Index* indices, Index count, const Index* components) {
    static_assert(Corners == 2 || Corners == 3, "Edge or triangle");
    keys.resize(count);
    ids.resize(count);
    for (Index i = 0; i < count; ++i) {
        const Index off = Corners * i;
        const Index a = indices[off];
        Triple p = add(read(xyz, a), read(xyz, indices[off + 1]));
        if constexpr (Corners == 3)
            p = add(p, read(xyz, indices[off + 2]));
        p = scale(p, 1. / static_cast<double>(Corners));
        keys[i] = Key{components ? components[a] : 0U, grid.key(p), i};
    }
    std::sort(keys.begin(), keys.end(), earlier);
    for (Index i = 0; i < count; ++i) {
        const Index j = keys[i].original;
        const Index off = Corners * j;
        ids[i] = Primitive{indices[off], indices[off + 1], indices[off + Corners - 1], j};
    }
}

// Full adjacency, including every neighbour of a high-valence vertex.
struct Incidence {
    std::vector<IndexRange> range;
    std::vector<Index> entries;

    Incidence(std::size_t count, const std::vector<Primitive>& items, Index corners, bool graph)
        : range(count, IndexRange{0, 0}), entries(items.size() * corners) {
        for (const Primitive& x : items) {
            ++range[x.a].stop;
            ++range[x.b].stop;
            if (corners == 3)
                ++range[x.c].stop;
        }
        Index pos = 0;
        for (IndexRange& r : range) {
            pos += r.stop;
            r.start = pos;
            r.stop = pos;
        }
        for (Index i = 0; i < items.size(); ++i) {
            const Primitive x = items[i];
            entries[--range[x.a].start] = graph ? x.b : i;
            entries[--range[x.b].start] = graph ? x.a : i;
            if (corners == 3)
                entries[--range[x.c].start] = i;
        }
    }
};

[[maybe_unused]] Index pop(Word x) {
    x -= (x >> 1) & 0x55555555U;
    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);
    x = (x + (x >> 4)) & 0x0f0f0f0fU;
    return (x * 0x01010101U) >> 24;
}

// Emit one mask per occupied 32-label packet.
struct Row {
    struct Pair {
        Word incident, close;
    };
    std::vector<Pair> columns;
    std::vector<Index> active;
    explicit Row(std::size_t packets) : columns(packets, Pair{0, 0}) { active.reserve(packets); }

    void addMask(Index packet, Pair p) {
        Pair& x = columns[packet];
        if ((x.incident | x.close) == 0U) {
            active.push_back(packet);
        }
        x.incident |= p.incident;
        x.close |= p.close;
    }

    template <bool Nearby> void addStar(const Incidence& index, Index v) {
        const IndexRange r = index.range[v];
        for (Index j = r.start; j < r.stop; ++j) {
            const Index i = index.entries[j];
            const Word bit = 1U << (i & 31U);
            addMask(i >> 5, Pair{Nearby ? 0U : bit, Nearby ? bit : 0U});
        }
    }
    void collect(Index v, const Incidence& items, const Incidence& graph) {
        addStar<false>(items, v);
        const IndexRange ring = graph.range[v];
        for (Index j = ring.start; j < ring.stop; ++j) {
            addStar<true>(items, graph.entries[j]);
        }
    }

    void clear() {
        for (Index k : active)
            columns[k] = Pair{0, 0};
        active.clear();
    }

    void commit(Topology& p, Index index, const std::vector<Word>& earlierEdge) {
        const Index first = static_cast<Index>(p.blocks.size());
        p.rows[index] = Directory{first, static_cast<Index>(active.size())};
        // Both channels on the device consume packet IDs in ascending order.
        std::sort(active.begin(), active.end());
        for (Index k : active) {
            const Word exclude = columns[k].incident | earlierEdge[k];
            p.blocks.push_back(Block{k, exclude, columns[k].close & ~exclude});
        }
        clear();
    }
};

bool compile(Topology& p, const Incidence& ring, const Incidence& faces, const Incidence& edges) {
    const Index nv = static_cast<Index>(p.vertices.size());
    const Index ne = static_cast<Index>(p.edges.size());
    const Index nt = static_cast<Index>(p.triangles.size());
    const Index packets = (std::max(ne, nt) + 31U) >> 5;
    const std::size_t limit = std::min<std::size_t>(12ULL * (nv + ne), none - 1);
    p.rows.resize(nv + ne);
    p.blocks.reserve(4ULL * (nv + ne));
    Row row(packets);
    std::vector<Word> prefix(packets, 0);
    for (Index i = 0; i < nv; ++i) {
        row.collect(p.vertices[i], faces, ring);
        if (p.blocks.size() + row.active.size() > limit)
            return false;
        row.commit(p, i, prefix);
    }
    std::vector<Index> sorted(ne);
    for (Index j = 0; j < ne; ++j)
        sorted[p.edges[j].id] = j;
    for (Index i : sorted) {
        const Primitive edge = p.edges[i];
        row.collect(edge.a, edges, ring);
        row.collect(edge.b, edges, ring);
#ifndef FCD_EE_BOTH_SIDES
        prefix[i >> 5] |= 1U << (i & 31U);
#endif
        if (p.blocks.size() + row.active.size() > limit)
            return false;
        row.commit(p, nv + i, prefix);
    }
    return true;
}

bool validIds(const Index* ids, Index n, Index nv) {
    if (n && !ids)
        return false;
    for (Index j = 0; j < n; ++j) {
        if (ids[j] >= nv)
            return false;
    }
    return true;
}

void prepare(Topology& p, const float* xyz, Index nv, const Index* faces, Index nt, const Index* edges,
             Index ne, const Index* components) {
    const Quantizer grid = box(xyz, nv);
    std::vector<Key> keys(nv);
    for (Index i = 0; i < nv; ++i) {
        keys[i] = Key{components ? components[i] : 0U, grid.key(read(xyz, i)), i};
    }
    std::sort(keys.begin(), keys.end(), earlier);
    p.vertices.resize(nv);
    for (Index i = 0; i < nv; ++i)
        p.vertices[i] = keys[i].original;
    order<3>(p.triangles, keys, grid, xyz, faces, nt, components);
    order<2>(p.edges, keys, grid, xyz, edges, ne, components);
    p.triOrigToMat.assign(nt, none);
    for (Index i = 0; i < nt; ++i)
        p.triOrigToMat[p.triangles[i].id] = i;
    p.edgeOrigToMat.assign(ne, none);
    for (Index i = 0; i < ne; ++i)
        p.edgeOrigToMat[p.edges[i].id] = i;
    Incidence ring(nv, p.edges, 2, true);
    const Incidence faceIndex(nv, p.triangles, 3, false);
    const Incidence edgeIndex(nv, p.edges, 2, false);
    // The expanded stencil has a linear storage cap. If it overflows,
    // retain the exact vertex CSR for incidence and one-ring tests.
    if (!compile(p, ring, faceIndex, edgeIndex)) {
        std::vector<Block>().swap(p.blocks);
        std::vector<Directory>().swap(p.rows);
        p.rings = std::move(ring.range);
        p.neighbors = std::move(ring.entries);
    }
}

// A single allocation phase prepares all three levels of endpoint columns.
struct Point {
    float x, y, z;
};
struct Feature {
    Point a, b, c;
};
struct Box {
    Point lo, hi;
    Index last;
};

// A material stencil covers two 16-label leaves. The upper levels keep
// all 32 bits per word. These are storage dimensions, independent of SIMD.
constexpr Index leafWidth = width / 2;
constexpr Index leaves(Index n) {
    return (n + leafWidth - 1) / leafWidth;
}
template <Index Size> struct alignas(32) Columns {
    float lx[Size], ly[Size], lz[Size], hx[Size], hy[Size], hz[Size];
    Index last[Size];
};

Index words(Index n) {
    return (n + width - 1) / width;
}

// Each axis holds two cumulative sets of 32 labels. For a monotone
// address function f, lower <= b implies f(lower) <= f(b). Retain
// equal addresses at both ends: rounding can only add labels.
// This bounds storage and controls false positives. It sets no limit
// on the number of primitives or on the number of overlapping layers.
constexpr Index bins = 256;
struct Axis {
    float origin, scale;
    Word starts[bins], ends[bins];

    Index address(float value) const {
        const float x = (value - origin) * scale;
        const float i = std::fmin(static_cast<float>(bins - 1), std::fmax(0.f, x));
        return static_cast<Index>(i);
    }

    void fill(float a, float b, const float* lower, const float* upper, Index count) {
        origin = a;
        scale = static_cast<float>(bins) / std::fmax(1.e-18f, b - a);
        std::fill_n(starts, bins, 0U);
        std::fill_n(ends, bins, 0U);
        for (Index i = 0; i < count; ++i) {
            starts[address(lower[i])] |= 1U << i;
            ends[address(upper[i])] |= 1U << i;
        }
        Word up = 0, down = 0;
        for (Index i = 0; i < bins; ++i) {
            up |= starts[i];
            down |= ends[bins - i - 1];
            starts[i] = up;
            ends[bins - i - 1] = down;
        }
    }

    Word overlap(float a, float b) const { return starts[address(b)] & ends[address(a)]; }
};

// The same upper set acts on edge labels. It is fixed by topology.
// Coalescing IDs is safe here because each leaf tests the strict order.
struct Support {
    Axis x, y, z;
    Word after[bins];

    void order(const std::vector<Primitive>& items, Index first, Index step, Index shift) {
        const Index end = std::min(static_cast<Index>(items.size()), first + width * step);
        std::fill_n(after, bins, 0U);
        for (Index i = first; i < end; ++i) {
            const Index lane = (i - first) / step;
            after[items[i].id >> shift] |= 1U << lane;
        }
        for (Index i = bins - 1; i > 0; --i)
            after[i - 1] |= after[i];
    }

    void fill(const Columns<width>& c, Box b, Index count) {
        x.fill(b.lo.x, b.hi.x, c.lx, c.hx, count);
        y.fill(b.lo.y, b.hi.y, c.ly, c.hy, count);
        z.fill(b.lo.z, b.hi.z, c.lz, c.hz, count);
    }

    template <bool Faces> Word read(Box q, float r, Index owner) const {
        const Word a = x.overlap(q.lo.x - r, q.hi.x + r);
        const Word b = y.overlap(q.lo.y - r, q.hi.y + r);
        const Word c = z.overlap(q.lo.z - r, q.hi.z + r);
        const Word axes = a & b & c;
        return Faces ? axes : axes & after[owner];
    }
};

struct Channel {
    std::vector<Feature> geometry;
    std::vector<Columns<leafWidth>> fine;
    std::vector<Support> coarse, outer;
    Index shift = 0;

    explicit Channel(Index n)
        : geometry(n), fine(leaves(n)), coarse(words(leaves(n))), outer(words(words(leaves(n)))) {}

    void orderEdges(const std::vector<Primitive>& items) {
        const Index n = static_cast<Index>(items.size());
        for (Index x = n / bins; x; x >>= 1)
            ++shift;
        for (Index i = 0; i < coarse.size(); ++i)
            coarse[i].order(items, i * width * leafWidth, leafWidth, shift);
        for (Index i = 0; i < outer.size(); ++i)
            outer[i].order(items, i * width * width * leafWidth, width * leafWidth, shift);
    }
};
struct Disposition {
    Word reject, crease;
};
struct Scratch {
    // One exclusion mask and one crease mask per 32 targets. Each row
    // resets only the words it touched, including prior labels.
    std::vector<Disposition> filter;
    Channel triangles, edges;
    explicit Scratch(const Topology& p)
        : filter(words(static_cast<Index>(std::max(p.triangles.size(), p.edges.size())))),
          triangles(static_cast<Index>(p.triangles.size())), edges(static_cast<Index>(p.edges.size())) {
        edges.orderEdges(p.edges);
    }
};

Point point(const float* xyz, Index i) {
    return Point{xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
}
Point low(Point a, Point b) {
    return Point{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
Point high(Point a, Point b) {
    return Point{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
bool finite(Point p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
}
bool finite(const Feature& f) {
    return finite(f.a) && finite(f.b) && finite(f.c);
}
Box bounds(const Feature& f, Index id) {
    // An invalid primitive is unspecified, but its finite neighbours are not.
    // An empty box is the identity of join(), unlike a NaN or infinite bound.
    if (!finite(f)) {
        const float inf = std::numeric_limits<float>::infinity();
        return Box{{inf, inf, inf}, {-inf, -inf, -inf}, 0};
    }
    return Box{low(low(f.a, f.b), f.c), high(high(f.a, f.b), f.c), id};
}
Box join(Box a, Box b) {
    return Box{low(a.lo, b.lo), high(a.hi, b.hi), std::max(a.last, b.last)};
}
template <Index Size> void deposit(Columns<Size>& c, Index k, Box b) {
    c.lx[k] = b.lo.x;
    c.ly[k] = b.lo.y;
    c.lz[k] = b.lo.z;
    c.hx[k] = b.hi.x;
    c.hy[k] = b.hi.y;
    c.hz[k] = b.hi.z;
    c.last[k] = b.last;
}

Box fillLeaf(Channel& c, const std::vector<Primitive>& items, const float* xyz, Index k) {
    const Index first = k * leafWidth;
    const Index end = std::min(static_cast<Index>(items.size()), first + leafWidth);
    Box packet{};
    for (Index j = first; j < end; ++j) {
        const Primitive p = items[j];
        const Feature f{point(xyz, p.a), point(xyz, p.b), point(xyz, p.c)};
        c.geometry[j] = f;
        const Box b = bounds(f, p.id);
        deposit(c.fine[k], j - first, b);
        packet = j == first ? b : join(packet, b);
    }
    return packet;
}

void acquire(Channel& c, const std::vector<Primitive>& items, const float* xyz) {
    // Only the populated prefix of either temporary is read.
    Columns<width> packets, groups;
    for (Index h = 0; h < c.outer.size(); ++h) {
        const Index stop = std::min(static_cast<Index>(c.coarse.size()), (h + 1) * width);
        Box extent{};
        for (Index g = h * width; g < stop; ++g) {
            const Index end = std::min(static_cast<Index>(c.fine.size()), (g + 1) * width);
            Box group{};
            for (Index k = g * width; k < end; ++k) {
                const Box packet = fillLeaf(c, items, xyz, k);
                deposit(packets, k % width, packet);
                group = k == g * width ? packet : join(group, packet);
            }
            c.coarse[g].fill(packets, group, end - g * width);
            deposit(groups, g % width, group);
            extent = g == h * width ? group : join(extent, group);
        }
        c.outer[h].fill(groups, extent, stop - h * width);
    }
}

// Widen the float broad phase only. Projection and ranking use the
// unexpanded radius. This margin is deliberately conservative at zero.
float expanded(float squared) {
    return squared * 1.00004f + 1.e-19f;
}

Index take(Word& mask) {
    // Consume the least set bit of a nonempty label word.
#if defined(__GNUC__)
    const Index index = static_cast<Index>(__builtin_ctz(mask));
#else
    const Index index = pop((mask & (0U - mask)) - 1U);
#endif
    mask &= mask - 1;
    return index;
}

// Each coordinate has two signed gaps, at most one positive. Their
// squared norm gives both the query and the shorter one-ring mask.
struct Masks {
    Word possible, near;
};

template <bool Faces>
#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline Masks readWord(const Columns<leafWidth>& c, Box q, float limit, Index live) {
    const float radius2 = expanded(limit);
    const float crease2 = expanded(FCD_LOCAL_CREASE_R2);
    Word all = 0, close = 0;
    for (Index i = 0; i < leafWidth; ++i) {
        const float x = std::fmax(0.f, std::fmax(c.lx[i] - q.hi.x, q.lo.x - c.hx[i]));
        const float y = std::fmax(0.f, std::fmax(c.ly[i] - q.hi.y, q.lo.y - c.hy[i]));
        const float z = std::fmax(0.f, std::fmax(c.lz[i] - q.hi.z, q.lo.z - c.hz[i]));
        const float d = x * x + y * y + z * z;
        const bool legal = c.lx[i] <= c.hx[i] && (Faces || c.last[i] > q.last);
        all |= (static_cast<Word>(legal) & static_cast<Word>(d <= radius2)) << i;
        close |= static_cast<Word>(d <= crease2) << i;
    }
    return Masks{all & (none >> (width - live)), close};
}

bool contains(Primitive p, Index i) {
    return p.a == i || p.b == i || p.c == i;
}
bool nearby(const Topology& p, Index v, Primitive target) {
    const IndexRange span = p.rings[v];
    for (Index j = span.start; j < span.stop; ++j) {
        if (contains(target, p.neighbors[j]))
            return true;
    }
    return false;
}
inline bool acceptBody(const Topology& p, Index a, Index b) {
    if (p.bodyFilter == 0 || p.bodyIds.empty())
        return true;
    const bool same = p.bodyIds[a] == p.bodyIds[b];
    return p.bodyFilter == 1 ? same : !same;
}

template <Index K> struct Best {
    Index id[K];
    Index orig[K];
    float d[K];
    float radius2;
    float limit;
    Index worstOrig;
    Index worstSlot;

    explicit Best(float r2) : radius2(r2), limit(r2), worstOrig(none), worstSlot(0) {
        for (Index i = 0; i < K; ++i) {
            id[i] = none;
            orig[i] = none;
            d[i] = r2;
        }
    }

    bool qualifies(float value, Index origId) const {
        if (!(value < radius2))
            return false;
        return value < limit || (value == limit && origId < worstOrig);
    }

    void add(Index j, Index origId, float value) {
        if (!qualifies(value, origId))
            return;
        id[worstSlot] = j;
        orig[worstSlot] = origId;
        d[worstSlot] = value;
        Index ws = 0;
        float wd = d[0];
        Index wo = orig[0];
        for (Index i = 1; i < K; ++i) {
            if (d[i] > wd || (d[i] == wd && orig[i] > wo)) {
                ws = i;
                wd = d[i];
                wo = orig[i];
            }
        }
        worstSlot = ws;
        limit = wd;
        worstOrig = wo;
    }
};

Vec wide(Point p) {
    return Vec{p.x, p.y, p.z};
}

template <bool Faces>
#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
inline float distance(const Feature& a, const Feature& b) {
    using namespace fcd::projection;
    const double d2 = Faces ? vertexTriangle(wide(a.a), wide(b.a), wide(b.b), wide(b.c))
                            : edgeEdge(wide(a.a), wide(a.b), wide(b.a), wide(b.b));
    return static_cast<float>(d2);
}

#if (defined(__clang__) || defined(__GNUC__)) && !defined(FCD_SIGNED_SCALAR)
using fcd::projection::Pair;
using fcd::projection::TwoPoints;

TwoPoints pack(Point p, Point q) {
    return TwoPoints{Pair{p.x, q.x}, Pair{p.y, q.y}, Pair{p.z, q.z}};
}

template <bool Faces> inline Pair distances(const Feature& q, const Feature& b, const Feature& c) {
    const TwoPoints start = pack(q.a, q.a);
    const TwoPoints x = pack(b.a, c.a), y = pack(b.b, c.b);
    if constexpr (Faces)
        return fcd::projection::vertexTriangle(start, x, y, pack(b.c, c.c));
    else
        return fcd::projection::edgeEdge(start, pack(q.b, q.b), x, y);
}
#endif

// The top bit records immutable crease membership. Geometry is never
// cached here. A new query recomputes every distance and rank.
constexpr Index creaseTag = 1U << 31;
constexpr Index maxRank = 8;
struct Previous {
    Index id[maxRank] = {none, none, none, none, none, none, none, none};
};
struct Batch {
    Index slot[4];
    Index size = 0;
};

// The active rank bounds later words, even though four tests may be in
// flight before it changes. A delayed update only widens the aperture.
template <bool Faces, bool Complete, Index K>
void reduce(const Channel& c, const std::vector<Primitive>& items, const Feature& q, Batch& batch, Best<K>& best) {
    const Index n = Complete ? 4U : batch.size;
    float d[4];
    Index first = 0;
#if (defined(__clang__) || defined(__GNUC__)) && !defined(FCD_SIGNED_SCALAR)
    // Full groups contain two pairs. A partial group has at most one scalar tail.
    for (; first + 1 < n; first += 2) {
        const Feature& a = c.geometry[batch.slot[first] & ~creaseTag];
        const Feature& b = c.geometry[batch.slot[first + 1] & ~creaseTag];
        const Pair values = distances<Faces>(q, a, b);
        d[first] = static_cast<float>(values[0]);
        d[first + 1] = static_cast<float>(values[1]);
    }
#endif
    for (Index j = first; j < n; ++j) {
        d[j] = distance<Faces>(q, c.geometry[batch.slot[j] & ~creaseTag]);
    }
    for (Index j = 0; j < n; ++j) {
        const Index mat = batch.slot[j] & ~creaseTag;
        if (!(batch.slot[j] & creaseTag) || d[j] < FCD_LOCAL_CREASE_R2)
            best.add(batch.slot[j], items[mat].id, d[j]);
    }
    batch.size = 0;
}

template <bool Faces, Index K>
void recheck(const Channel& c, const std::vector<Primitive>& items, const Feature& q, const Previous& old,
             Disposition* seen, Best<K>& best) {
    // The old set is removed from the fresh stream exactly once.
    // Rejected labels cannot qualify later as the Kth distance shrinks.
    Batch batch{};
    for (Index s = 0; s < K; ++s) {
        const Index entry = old.id[s];
        if (entry == none)
            continue;
        const Index j = entry & ~creaseTag;
        const Word bit = 1U << (j % width);
        if (seen[j / width].reject & bit)
            continue;
        seen[j / width].reject |= bit;
        if (!finite(c.geometry[j]))
            continue;
        batch.slot[batch.size++] = entry;
        if (batch.size == 4U)
            reduce<Faces, true, K>(c, items, q, batch, best);
    }
    if (batch.size != 0)
        reduce<Faces, false, K>(c, items, q, batch, best);
}

template <bool Faces, bool Direct, Index K>
void ingestExternalSeeds(const Topology& p, const Channel& c, const std::vector<Primitive>& items,
                         const Primitive& key, const Feature& q, const Index* seeds, Index stride,
                         Disposition* seen, Best<K>& best, std::vector<Index>& touchedPackets) {
    if (!seeds || stride == 0)
        return;
    const std::vector<Index>& origToMat = Faces ? p.triOrigToMat : p.edgeOrigToMat;
    const Index n = static_cast<Index>(items.size());
    const Index* row = seeds + static_cast<std::size_t>(key.id) * stride;
    Batch batch{};
    for (Index s = 0; s < stride; ++s) {
        const Index origTarget = row[s];
        if (origTarget >= n)
            continue;
        const Index j = origToMat[origTarget];
        if (j >= n || !finite(c.geometry[j]))
            continue;
        if (!Faces && origTarget <= key.id)
            continue;
        const Primitive target = items[j];
        if (!acceptBody(p, key.a, target.a))
            continue;
        const Index pkt = j / width;
        const Word bit = 1U << (j % width);
        if (seen[pkt].reject & bit)
            continue;
        if (Direct && (contains(target, key.a) || contains(target, key.b)))
            continue;
        const bool local = Direct ? (nearby(p, key.a, target) || (!Faces && nearby(p, key.b, target)))
                                  : ((seen[pkt].crease & bit) != 0);
        seen[pkt].reject |= bit;
        touchedPackets.push_back(pkt);
        batch.slot[batch.size++] = j | (local ? creaseTag : 0U);
        if (batch.size == 4U)
            reduce<Faces, true, K>(c, items, q, batch, best);
    }
    if (batch.size != 0)
        reduce<Faces, false, K>(c, items, q, batch, best);
}

// Select topology storage and the reuse mode outside both primitive loops.
template <bool Faces, bool Reuse, bool Direct, Index K>
void rowQuery(const Topology& p, const Channel& c, const float* xyz, float r2, fcd::SignedPairs& out,
              Previous* prior, Disposition* seen, const Index* extSeeds = nullptr, Index extStride = 0) {
    const std::vector<Primitive>& items = Faces ? p.triangles : p.edges;
    const Index n = static_cast<Index>(items.size());
    const Index nv = static_cast<Index>(p.vertices.size());
    const Index queries = Faces ? nv : n;
    const float radius = std::sqrt(expanded(r2));
    std::vector<Index> touchedPackets;
    if (extSeeds && extStride > 0)
        touchedPackets.reserve(extStride);
    for (Index i = 0; i < queries; ++i) {
        const Index v = Faces ? p.vertices[i] : 0;
        const Primitive key = Faces ? Primitive{v, v, v, v} : items[i];
        const Point a = point(xyz, key.a);
        const Feature q = Faces ? Feature{a, a, a} : c.geometry[i];
        const Box b = bounds(q, key.id);
        if (b.lo.x > b.hi.x) {
            if constexpr (Reuse)
                prior[i] = Previous{};
            continue;
        }
        const Directory row = Direct ? Directory{} : p.rows[Faces ? i : nv + i];
        const Index ownerBin = Faces ? 0 : key.id >> c.shift;
        for (Index t = row.begin; t < row.begin + row.count; ++t) {
            const Block mask = p.blocks[t];
            seen[mask.packet] = Disposition{mask.exclude, mask.crease};
        }
        Best<K> best(r2);
        if constexpr (Reuse)
            recheck<Faces, K>(c, items, q, prior[i], seen, best);
        if (extSeeds && extStride > 0) {
            touchedPackets.clear();
            ingestExternalSeeds<Faces, Direct, K>(p, c, items, key, q, extSeeds, extStride, seen, best,
                                                  touchedPackets);
        }
        const float aperture = (Reuse || (extSeeds && extStride > 0)) ? std::sqrt(expanded(best.limit)) : radius;
        Batch batch{};
        for (Index h = 0; h < c.outer.size(); ++h) {
            Word group = c.outer[h].read<Faces>(b, aperture, ownerBin);
            while (group) {
                const Index g = h * width + take(group);
                const float current = std::sqrt(expanded(best.limit));
                Word cells = c.coarse[g].read<Faces>(b, current, ownerBin);
                while (cells) {
                    const Index k = g * width + take(cells);
                    const Masks hits =
                        readWord<Faces>(c.fine[k], b, best.limit, std::min(leafWidth, n - k * leafWidth));
                    if (!hits.possible)
                        continue;
                    const Index first = k * leafWidth;
                    const Index shift = first % width;
                    const Disposition mask = seen[first / width];
                    const Word crease = mask.crease >> shift;
                    Word members = hits.possible & ~(mask.reject >> shift) & (~crease | hits.near);
                    while (members) {
                        const Index lane = take(members);
                        const Index j = k * leafWidth + lane;
                        const Primitive target = items[j];
                        if (Direct && (contains(target, key.a) || contains(target, key.b)))
                            continue;
                        if (!acceptBody(p, key.a, target.a))
                            continue;
                        const bool local =
                            Direct ? nearby(p, key.a, target) || (!Faces && nearby(p, key.b, target))
                                   : (crease & (1U << lane)) != 0;
                        batch.slot[batch.size] = j | (local ? creaseTag : 0U);
                        ++batch.size;
                        if (batch.size == 4U)
                            reduce<Faces, true, K>(c, items, q, batch, best);
                    }
                }
            }
        }
        if (batch.size)
            reduce<Faces, false, K>(c, items, q, batch, best);
        if constexpr (Reuse) {
            for (Index s = 0; s < K; ++s) {
                const Index entry = prior[i].id[s];
                if (entry == none)
                    continue;
                seen[(entry & ~creaseTag) / width] = {};
            }
            for (Index s = 0; s < K; ++s)
                prior[i].id[s] = best.id[s];
            for (Index s = K; s < maxRank; ++s)
                prior[i].id[s] = none;
        }
        if (extSeeds && extStride > 0) {
            for (Index pkt : touchedPackets)
                seen[pkt] = {};
        }
        for (Index t = row.begin; t < row.begin + row.count; ++t)
            seen[p.blocks[t].packet] = {};
        for (Index s = 0; s < K; ++s) {
            const Index j = best.id[s];
            if (j == none)
                continue;
            if (out.count < out.capacity) {
                if (out.first)
                    out.first[out.count] = key.id;
                if (out.second)
                    out.second[out.count] = items[j & ~creaseTag].id;
            }
            ++out.count;
        }
    }
}

template <bool Faces, bool Reuse, Index K>
void query(const Topology& p, const Channel& c, const float* xyz, float r2, fcd::SignedPairs& out,
           Previous* prior, Disposition* seen, const Index* extSeeds = nullptr, Index extStride = 0) {
    if (p.rows.empty())
        rowQuery<Faces, Reuse, true, K>(p, c, xyz, r2, out, prior, seen, extSeeds, extStride);
    else
        rowQuery<Faces, Reuse, false, K>(p, c, xyz, r2, out, prior, seen, extSeeds, extStride);
}

} // namespace

struct FcdSignedTransport {
    Topology plan;
};

extern "C" FcdSignedTransport* fcd_core_signed_build(const float* rest, Index nv, const Index* faces,
                                                     Index nt, const Index* edges, Index ne,
                                                     const Index* components) {
    // Original IDs occupy one float channel during the device transform.
    constexpr Index maxCount = (1U << 24) - 1;
    if (!rest || !nv || nv > maxCount || nt > maxCount || ne > maxCount ||
        !fcd::CollisionMesh::positionsAreFinite(rest, nv) || !validIds(faces, 3 * nt, nv) ||
        !validIds(edges, 2 * ne, nv))
        return nullptr;
    try {
        std::unique_ptr<FcdSignedTransport> handle = std::make_unique<FcdSignedTransport>();
        prepare((*handle).plan, rest, nv, faces, nt, edges, ne, components);
        return handle.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" FcdSignedView fcd_core_signed_view(const FcdSignedTransport* handle) {
    if (!handle)
        return FcdSignedView{};
    const Topology& p = (*handle).plan;
    return FcdSignedView{p.vertices.data(), p.triangles.data(),
                         p.edges.data(),    p.rows.empty() ? nullptr : p.rows.data(),
                         p.blocks.data(),   static_cast<Index>(p.blocks.size()),
                         p.rings.data(),    p.neighbors.data()};
}

extern "C" void fcd_core_signed_destroy(FcdSignedTransport* handle) {
    delete handle;
}

struct fcd::SignedTransport::Data {
    Topology plan;
    Scratch scratch;
    Index topK = 4;
    // One register per query in material order, first vertices then edges.
    std::vector<Previous> history;

    static Topology build(const CollisionMesh& mesh, Index k, const uint32_t* bodyIds, int bodyFilter) {
        if (k != 4 && k != 8)
            throw std::invalid_argument("Signed Transport topK must be 4 or 8");
        if (bodyFilter < 0 || bodyFilter > 2)
            throw std::invalid_argument("Invalid body filter");
        if (bodyFilter != 0 && !bodyIds)
            throw std::invalid_argument("Body filter requires bodyIds");
        // One 32-bit label per original ID. Room for up to 8 emitted slots
        // per owner and the two incidence entries of each edge.
        if (!mesh.vertexCount || mesh.vertexCount > none / maxRank || mesh.faceCount > none / maxRank ||
            mesh.edgeCount > none / maxRank) {
            throw std::length_error("Signed Transport mesh size");
        }
        Topology plan;
        prepare(plan, mesh.restPositions.data(), mesh.vertexCount, mesh.faces.data(), mesh.faceCount,
                mesh.edges.data(), mesh.edgeCount, mesh.compIds.data());
        plan.bodyFilter = bodyFilter;
        if (bodyFilter != 0 && bodyIds)
            plan.bodyIds.assign(bodyIds, bodyIds + mesh.vertexCount);
        return plan;
    }
    Data(const CollisionMesh& mesh, Index k, const uint32_t* bodyIds, int bodyFilter)
        : plan(build(mesh, k, bodyIds, bodyFilter)), scratch(plan), topK(k) {}
};

fcd::SignedTransport::SignedTransport(const CollisionMesh& mesh, uint32_t topK, const uint32_t* bodyIds,
                                      int bodyFilter)
    : data(std::make_unique<Data>(mesh, topK, bodyIds, bodyFilter)) {
}
fcd::SignedTransport::~SignedTransport() = default;

uint32_t fcd::SignedTransport::topK() const noexcept {
    return (*data).topK;
}

bool fcd::SignedTransport::setTopK(uint32_t k) noexcept {
    if (k != 4 && k != 8)
        return false;
    if ((*data).topK != k) {
        (*data).topK = k;
        reset();
    }
    return true;
}

bool fcd::SignedTransport::setReuse(bool enabled) noexcept {
    Data& state = *data;
    if (!enabled) {
        std::vector<Previous>().swap(state.history);
        return true;
    }
    if (state.history.empty()) {
        try {
            state.history.resize(state.plan.vertices.size() + state.plan.edges.size());
        } catch (...) {
            return false;
        }
    }
    return true;
}

void fcd::SignedTransport::reset() noexcept {
    std::vector<Previous>& history = (*data).history;
    std::fill(history.begin(), history.end(), Previous{});
}

bool fcd::SignedTransport::detect(const float* xyz, float radius, SignedPairs& vt, SignedPairs& ee) noexcept {
    const float r2 = radius * radius;
    if (!xyz || !(radius > 0.f && std::isnormal(r2)))
        return false;
    const Topology& p = (*data).plan;
    Scratch& s = (*data).scratch;
    vt.count = 0;
    ee.count = 0;
    acquire(s.triangles, p.triangles, xyz);
    acquire(s.edges, p.edges, xyz);
    const bool reuse = !(*data).history.empty();
    Previous* prior = reuse ? (*data).history.data() : nullptr;
    if ((*data).topK == 8) {
        if (reuse) {
            query<true, true, 8>(p, s.triangles, xyz, r2, vt, prior, s.filter.data());
            query<false, true, 8>(p, s.edges, xyz, r2, ee, prior + p.vertices.size(), s.filter.data());
        } else {
            query<true, false, 8>(p, s.triangles, xyz, r2, vt, nullptr, s.filter.data());
            query<false, false, 8>(p, s.edges, xyz, r2, ee, nullptr, s.filter.data());
        }
    } else {
        if (reuse) {
            query<true, true, 4>(p, s.triangles, xyz, r2, vt, prior, s.filter.data());
            query<false, true, 4>(p, s.edges, xyz, r2, ee, prior + p.vertices.size(), s.filter.data());
        } else {
            query<true, false, 4>(p, s.triangles, xyz, r2, vt, nullptr, s.filter.data());
            query<false, false, 4>(p, s.edges, xyz, r2, ee, nullptr, s.filter.data());
        }
    }
    return true;
}

bool fcd::SignedTransport::detectWithSeeds(const float* xyz, float radius, SignedPairs& vt, SignedPairs& ee,
                                           const uint32_t* vtSeeds, uint32_t vtSeedStride, const uint32_t* eeSeeds,
                                           uint32_t eeSeedStride) noexcept {
    const float r2 = radius * radius;
    if (!xyz || !(radius > 0.f && std::isnormal(r2)))
        return false;
    const Topology& p = (*data).plan;
    Scratch& s = (*data).scratch;
    vt.count = 0;
    ee.count = 0;
    acquire(s.triangles, p.triangles, xyz);
    acquire(s.edges, p.edges, xyz);
    if ((*data).topK == 8) {
        query<true, false, 8>(p, s.triangles, xyz, r2, vt, nullptr, s.filter.data(), vtSeeds, vtSeedStride);
        query<false, false, 8>(p, s.edges, xyz, r2, ee, nullptr, s.filter.data(), eeSeeds, eeSeedStride);
    } else {
        query<true, false, 4>(p, s.triangles, xyz, r2, vt, nullptr, s.filter.data(), vtSeeds, vtSeedStride);
        query<false, false, 4>(p, s.edges, xyz, r2, ee, nullptr, s.filter.data(), eeSeeds, eeSeedStride);
    }
    return true;
}
