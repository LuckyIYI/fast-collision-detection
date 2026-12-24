#pragma once
// Shared exhaustive K4/K8 oracle and edge-case fixture suite for Signed Transport
// (Issue #280). Usable by CPU, CUDA, and host-side verification tests with no
// device dependencies.

#include "fcd_mesh.hpp"
#include "fcd_params.h"
#include "signed_distance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fcd_signed_fixtures {

using Index = uint32_t;

struct Contact {
    Index owner;
    Index target;
    double dist2;
};

struct OracleResult {
    // Per-owner sorted list of up to K winners, ordered by (dist2, target).
    std::vector<std::vector<Contact>> vt;
    std::vector<std::vector<Contact>> ee;
    // Also retain all eligible contacts within radius for tie-tolerance checks.
    std::vector<std::vector<Contact>> vtAll;
    std::vector<std::vector<Contact>> eeAll;
};

inline bool isFinite3(const float* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

inline fcd::projection::Vec readVec(const float* xyz, Index i) {
    const std::size_t o = 3U * i;
    return fcd::projection::Vec{xyz[o], xyz[o + 1], xyz[o + 2]};
}

// Body filter modes matching CollisionBodyFilter: 0 = all, 1 = selfOnly, 2 = externalOnly.
inline bool acceptBody(Index a, Index b, const std::vector<Index>& bodyIds, int bodyFilter) {
    if (bodyFilter == 0 || bodyIds.empty())
        return true;
    const bool same = bodyIds[a] == bodyIds[b];
    return bodyFilter == 1 ? same : !same;
}

// Exhaustive double-precision current-pose Top-K oracle for VT and EE.
// Exact same topology, canonical EE (e0 < e1), crease (FCD_LOCAL_CREASE_R2),
// body filter, and strict outer radius (< r^2) semantics as Signed Transport.
inline OracleResult evaluateExhaustive(const std::vector<float>& xyz, const std::vector<Index>& faces,
                                       const std::vector<Index>& edges, float radius, Index topK,
                                       const std::vector<Index>& bodyIds = {}, int bodyFilter = 0) {
    const Index nv = static_cast<Index>(xyz.size() / 3);
    const Index nt = static_cast<Index>(faces.size() / 3);
    const Index ne = static_cast<Index>(edges.size() / 2);
    const double r2 = static_cast<double>(radius) * static_cast<double>(radius);
    const double crease2 = static_cast<double>(FCD_LOCAL_CREASE_R2);

    // Build exact 1-ring vertex adjacency from edges.
    std::vector<std::vector<Index>> ring(nv);
    for (Index e = 0; e < ne; ++e) {
        const Index u = edges[2 * e], v = edges[2 * e + 1];
        ring[u].push_back(v);
        ring[v].push_back(u);
    }
    for (auto& adj : ring) {
        std::sort(adj.begin(), adj.end());
        adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
    }
    auto inRing = [&](Index u, Index v) {
        const auto& adj = ring[u];
        return std::binary_search(adj.begin(), adj.end(), v);
    };

    OracleResult out;
    out.vt.resize(nv);
    out.vtAll.resize(nv);
    out.ee.resize(ne);
    out.eeAll.resize(ne);

    auto byDistThenId = [](const Contact& a, const Contact& b) {
        if (a.dist2 != b.dist2)
            return a.dist2 < b.dist2;
        return a.target < b.target;
    };

    // VT: vertex v against every triangle f
    for (Index v = 0; v < nv; ++v) {
        if (!isFinite3(&xyz[3 * v]))
            continue;
        const auto p = readVec(xyz.data(), v);
        auto& all = out.vtAll[v];
        for (Index f = 0; f < nt; ++f) {
            const Index a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
            if (a == v || b == v || c == v)
                continue;
            if (!acceptBody(v, a, bodyIds, bodyFilter))
                continue;
            if (!isFinite3(&xyz[3 * a]) || !isFinite3(&xyz[3 * b]) || !isFinite3(&xyz[3 * c]))
                continue;
            const double d2 = fcd::projection::vertexTriangle(p, readVec(xyz.data(), a), readVec(xyz.data(), b),
                                                              readVec(xyz.data(), c));
            const float d2f = static_cast<float>(d2);
            if (!(d2f < radius * radius))
                continue;
            const bool local = inRing(v, a) || inRing(v, b) || inRing(v, c);
            if (local && !(d2f < FCD_LOCAL_CREASE_R2))
                continue;
            all.push_back(Contact{v, f, static_cast<double>(d2f)});
        }
        std::sort(all.begin(), all.end(), byDistThenId);
        const std::size_t keep = std::min<std::size_t>(all.size(), topK);
        out.vt[v].assign(all.begin(), all.begin() + keep);
    }

    // EE: edge e0 against edge e1 > e0
    for (Index e0 = 0; e0 < ne; ++e0) {
        const Index a = edges[2 * e0], b = edges[2 * e0 + 1];
        if (!isFinite3(&xyz[3 * a]) || !isFinite3(&xyz[3 * b]))
            continue;
        const auto pa = readVec(xyz.data(), a), pb = readVec(xyz.data(), b);
        auto& all = out.eeAll[e0];
        for (Index e1 = e0 + 1; e1 < ne; ++e1) {
            const Index c = edges[2 * e1], d = edges[2 * e1 + 1];
            if (a == c || a == d || b == c || b == d)
                continue;
            if (!acceptBody(a, c, bodyIds, bodyFilter))
                continue;
            if (!isFinite3(&xyz[3 * c]) || !isFinite3(&xyz[3 * d]))
                continue;
            const double d2 =
                fcd::projection::edgeEdge(pa, pb, readVec(xyz.data(), c), readVec(xyz.data(), d));
            const float d2f = static_cast<float>(d2);
            if (!(d2f < radius * radius))
                continue;
            const bool local = inRing(a, c) || inRing(a, d) || inRing(b, c) || inRing(b, d);
            if (local && !(d2f < FCD_LOCAL_CREASE_R2))
                continue;
            all.push_back(Contact{e0, e1, static_cast<double>(d2f)});
        }
        std::sort(all.begin(), all.end(), byDistThenId);
        const std::size_t keep = std::min<std::size_t>(all.size(), topK);
        out.ee[e0].assign(all.begin(), all.begin() + keep);
    }
    (void)r2;
    (void)crease2;
    return out;
}

// Verify emitted pairs against the exhaustive oracle.
// When exactTieBreak is true (CPU double/float matched), requires exact target ID
// set equality per owner. When false (allowing FP32 rounding ties across devices),
// verifies that every owner has the exact count, zero duplicates/invalids, and
// every emitted target's distance is within relTol of the Kth oracle distance.
inline void verifyChannel(const std::vector<Index>& owners, const std::vector<Index>& targets, Index count,
                          const std::vector<std::vector<Contact>>& expectedTopK,
                          const std::vector<std::vector<Contact>>& allEligible, Index targetLimit, bool isEdge,
                          bool exactTieBreak = true, double absTol = 1e-12, double relTol = 1e-5,
                          const std::string& label = "") {
    const Index nOwners = static_cast<Index>(expectedTopK.size());
    std::vector<std::vector<Index>> got(nOwners);
    for (Index i = 0; i < count; ++i) {
        const Index o = owners[i], t = targets[i];
        if (o >= nOwners || t >= targetLimit || (isEdge && !(o < t))) {
            throw std::runtime_error(label + ": invalid pair (" + std::to_string(o) + ", " + std::to_string(t) +
                                     ")");
        }
        auto& row = got[o];
        if (std::find(row.begin(), row.end(), t) != row.end()) {
            throw std::runtime_error(label + ": duplicate target " + std::to_string(t) + " for owner " +
                                     std::to_string(o));
        }
        row.push_back(t);
    }

    for (Index o = 0; o < nOwners; ++o) {
        const auto& exp = expectedTopK[o];
        auto& act = got[o];
        if (act.size() != exp.size()) {
            throw std::runtime_error(label + ": owner " + std::to_string(o) + " count mismatch: got " +
                                     std::to_string(act.size()) + " expected " + std::to_string(exp.size()));
        }
        if (exp.empty())
            continue;
        if (exactTieBreak) {
            std::vector<Index> expIds, actIds = act;
            expIds.reserve(exp.size());
            for (const auto& c : exp)
                expIds.push_back(c.target);
            std::sort(expIds.begin(), expIds.end());
            std::sort(actIds.begin(), actIds.end());
            if (expIds != actIds) {
                throw std::runtime_error(label + ": owner " + std::to_string(o) + " exact Top-K ID mismatch");
            }
        } else {
            const double kthDist2 = exp.back().dist2;
            const double tol = std::max(absTol, relTol * kthDist2);
            for (Index t : act) {
                auto it = std::find_if(allEligible[o].begin(), allEligible[o].end(),
                                       [t](const Contact& c) { return c.target == t; });
                if (it == allEligible[o].end()) {
                    throw std::runtime_error(label + ": owner " + std::to_string(o) + " emitted ineligible target " +
                                             std::to_string(t));
                }
                if (it->dist2 > kthDist2 + tol) {
                    throw std::runtime_error(label + ": owner " + std::to_string(o) + " target " +
                                             std::to_string(t) + " exceeds Kth distance");
                }
            }
        }
    }
}

struct Fixture {
    std::string name;
    std::vector<float> restPos;
    std::vector<Index> faces;
    std::vector<Index> edges; // if empty and faces non-empty, derived from faces
    std::vector<Index> bodyIds;
    int bodyFilter = 0;
    float radius = 0.01f;
    std::vector<std::vector<float>> poses;
    std::vector<float> poseRadii; // optional per-pose radius override
};

// Build a stack of `nSheets` disconnected horizontal triangles above a single
// query triangle (or probe vertex), at specified z-heights.
inline Fixture makeStackedSheets(const std::string& name, const std::vector<float>& heights, float radius,
                                 bool permute = false) {
    Fixture fx;
    fx.name = name;
    fx.radius = radius;
    // Query triangle 0 at z = 0: vertices 0, 1, 2
    fx.restPos = {0.0f, 0.0f, 0.0f, 0.02f, 0.0f, 0.0f, 0.0f, 0.02f, 0.0f};
    fx.faces = {0, 1, 2};
    fx.bodyIds = {0, 0, 0};
    for (std::size_t s = 0; s < heights.size(); ++s) {
        const float z = heights[s];
        const Index base = static_cast<Index>(fx.restPos.size() / 3);
        const float dx = 0.0001f * static_cast<float>(s % 3);
        fx.restPos.insert(fx.restPos.end(),
                          {-0.005f + dx, -0.005f, z, 0.025f + dx, -0.005f, z, -0.005f + dx, 0.025f, z});
        fx.faces.insert(fx.faces.end(), {base, base + 1, base + 2});
        const Index body = static_cast<Index>((s % 2) + 1);
        fx.bodyIds.insert(fx.bodyIds.end(), {body, body, body});
    }
    if (permute) {
        // Deterministic permutation of vertices and faces.
        const Index nv = static_cast<Index>(fx.restPos.size() / 3);
        const Index nt = static_cast<Index>(fx.faces.size() / 3);
        std::vector<Index> vPerm(nv), vInv(nv);
        for (Index i = 0; i < nv; ++i)
            vPerm[i] = (i * 7 + 3) % nv;
        for (Index i = 0; i < nv; ++i)
            vInv[vPerm[i]] = i;
        std::vector<float> newPos(fx.restPos.size());
        std::vector<Index> newBodies(nv);
        for (Index i = 0; i < nv; ++i) {
            for (int c = 0; c < 3; ++c)
                newPos[3 * vInv[i] + c] = fx.restPos[3 * i + c];
            newBodies[vInv[i]] = fx.bodyIds[i];
        }
        std::vector<Index> newFaces(fx.faces.size());
        for (Index f = 0; f < nt; ++f) {
            const Index dst = (f * 5 + 1) % nt;
            for (int c = 0; c < 3; ++c)
                newFaces[3 * dst + c] = vInv[fx.faces[3 * f + c]];
        }
        fx.restPos = std::move(newPos);
        fx.faces = std::move(newFaces);
        fx.bodyIds = std::move(newBodies);
    }
    fx.poses.push_back(fx.restPos);
    return fx;
}

// Near-parallel separated edges regression from PR #278.
inline Fixture makeNearParallelEE() {
    Fixture fx;
    fx.name = "near_parallel_ee_278";
    fx.restPos = {0.0013f, -0.026041936f, 0.f, 0.f,      -0.02377742f, 0.f, 0.0018f,  -0.026141936f, 0.f,
                  -0.0026f, -0.019248387f, 0.f, -0.0039f, -0.01698387f, 0.f, -0.0011f, -0.019348387f, 0.f};
    fx.faces = {0, 1, 2, 3, 4, 5};
    fx.radius = 0.005f;
    fx.poses = {fx.restPos, fx.restPos, fx.restPos};
    fx.poseRadii = {0.005f, 0.0053f, 0.005f};
    return fx;
}

// Edge-only mesh (zero faces, 12 edges within radius for K4 and K8).
inline Fixture makeEdgeOnlyMesh() {
    Fixture fx;
    fx.name = "edge_only_12";
    fx.radius = 0.015f;
    // Edge 0 at z = 0 along x
    fx.restPos = {0.f, 0.f, 0.f, 0.02f, 0.f, 0.f};
    fx.edges = {0, 1};
    // 11 crossing edges at distinct and tied heights
    const float zs[11] = {0.001f, 0.002f, 0.003f, 0.004f, 0.004f, 0.005f,
                          0.006f, 0.007f, 0.008f, 0.008f, 0.009f};
    for (int i = 0; i < 11; ++i) {
        const Index base = static_cast<Index>(fx.restPos.size() / 3);
        fx.restPos.insert(fx.restPos.end(), {0.01f, -0.01f, zs[i], 0.01f, 0.01f, zs[i]});
        fx.edges.insert(fx.edges.end(), {base, base + 1});
    }
    fx.poses.push_back(fx.restPos);
    return fx;
}

// Radius boundary and 32-bin boundary fixture.
inline Fixture makeBoundaryFixture() {
    Fixture fx;
    fx.name = "radius_and_bin_boundaries";
    fx.radius = 0.008f;
    // Heights right around 0.008 (strictly inside, exact boundary, outside)
    // plus targets spanning 32 bins.
    return makeStackedSheets(
        "radius_and_bin_boundaries",
        {0.001f, 0.002f, 0.004f, 0.007999f, 0.008f, 0.008001f, 0.003f, 0.005f, 0.006f, 0.007f, 0.016f, 0.032f},
        0.008f, false);
}

inline std::vector<Fixture> buildCoreFixtures() {
    std::vector<Fixture> all;
    // 1. Fewer than K (2 sheets)
    all.push_back(makeStackedSheets("fewer_than_k", {0.002f, 0.004f}, 0.01f));
    // 2. Exact K=4 (4 sheets)
    all.push_back(makeStackedSheets("exact_k4", {0.001f, 0.002f, 0.003f, 0.004f}, 0.01f));
    // 3. Exact K=8 (8 sheets — isolated owner with 8 valid targets)
    all.push_back(makeStackedSheets(
        "exact_k8", {0.001f, 0.002f, 0.003f, 0.004f, 0.005f, 0.006f, 0.007f, 0.008f}, 0.01f));
    // 4. More than K=8 (12 sheets at distinct heights)
    all.push_back(makeStackedSheets("more_than_k8",
                                    {0.001f, 0.0015f, 0.002f, 0.0025f, 0.003f, 0.0035f, 0.004f, 0.0045f,
                                     0.005f, 0.0055f, 0.006f, 0.0065f},
                                    0.01f));
    // 5. Ties across ranks 4/5 and 8/9 (12 sheets all at exact height 0.003)
    all.push_back(makeStackedSheets("ties_rank_4_5_and_8_9", std::vector<float>(12, 0.003f), 0.01f));
    // 6. Permuted IDs with ties and >K targets
    all.push_back(makeStackedSheets("permuted_ids",
                                    {0.001f, 0.002f, 0.003f, 0.003f, 0.003f, 0.004f, 0.005f, 0.005f, 0.005f,
                                     0.006f},
                                    0.01f, true));
    // 7. Radius & bin boundaries
    all.push_back(makeBoundaryFixture());
    // 8. Near-parallel EE (#278)
    all.push_back(makeNearParallelEE());
    // 9. Edge-only mesh
    all.push_back(makeEdgeOnlyMesh());
    return all;
}

} // namespace fcd_signed_fixtures
