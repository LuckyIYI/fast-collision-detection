// Keep float dot/score tie-breaks symmetric across arm64 and x86_64 (no FMA contraction).
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "fcd_core.h"
#include "fcd_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

struct FcdCoreMeshletData {
    uint32_t vertexCount = 0u;
    uint32_t faceCount = 0u;
    uint32_t edgeCount = 0u;
    uint32_t meshletCount = 0u;
    uint32_t slotCount = 32u;
    uint32_t queryClusterCount = 0u;
    uint32_t virtSampleCount = 0u;
    uint32_t totalQueryCount = 0u;
    uint32_t highRecall = 0u;
    uint32_t anchorRv = 0u;

    std::vector<uint32_t> reordToOrigV;
    std::vector<uint32_t> meshletReordVerts;
    std::vector<uint32_t> meshletFaceCount;
    std::vector<uint32_t> meshletFacesLocal;
    std::vector<uint32_t> meshletFaceReordVerts;
    std::vector<uint32_t> meshletFaceReordEdges;
    std::vector<uint32_t> clusterSpans;
    // Regular high appends an equally sized crease table after the adjacency rows.
    std::vector<uint32_t> reordVertAdj8;
    std::vector<uint32_t> faceAdj4;
    std::vector<uint32_t> reordEdgeInfo;
    std::vector<uint32_t> reordEdgeAdj4;
    std::vector<uint32_t> reordEdgeAdjExtra4;
    std::vector<uint32_t> reordEdgeHop4;
    std::vector<uint32_t> reordEdgeCrease4;
    std::vector<uint32_t> vertLocalMask;
    std::vector<uint32_t> virtSampleInfo;

    size_t vertexTableWords() const { return static_cast<size_t>(std::max(1u, vertexCount)) * 8u; }
};

namespace {

using fcd::CollisionMesh;
using fcd::Vec3f;

static constexpr uint32_t MS_MAX_FACES_PER_MESHLET = 32u;
static constexpr uint32_t MS_MAX_VERTS_PER_MESHLET = 32u;
static constexpr uint32_t MS_MAX_CLUSTER_VERTS     = 32u;
static constexpr float    MS_CLUSTER_DIAG_MULT     = 14.0f;
static constexpr float    MS_VIRT_THRESH_MULT      = 2.0f;
static constexpr float    MS_VIRT_SPACE_MULT       = 2.0f;
static constexpr uint32_t MS_INVALID_ID            = 0xFFFFFFFFu;
static constexpr uint32_t MS_LOCAL_BIT             = 0x80000000u;

static inline const uint32_t* vecDataOrNull(const std::vector<uint32_t>& v) {
    return v.empty() ? nullptr : v.data();
}

// The vertex nearest the centre of the rest-pose bounds (lowest index on ties). Its current position
// anchors the FP16 box frame far from the world origin (#79), keeping box coordinates small.
static uint32_t centralVertex(const std::vector<Vec3f>& restP) {
    if (restP.empty()) return 0u;
    Vec3f lo = restP[0], hi = restP[0];
    for (const Vec3f& p : restP) {
        lo = { std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z) };
        hi = { std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z) };
    }
    const Vec3f centre{ (lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f, (lo.z + hi.z) * 0.5f };
    uint32_t best = 0u;
    float bestD = std::numeric_limits<float>::max();
    for (uint32_t i = 0u; i < static_cast<uint32_t>(restP.size()); ++i) {
        const float dx = restP[i].x - centre.x, dy = restP[i].y - centre.y, dz = restP[i].z - centre.z;
        const float d = dx * dx + dy * dy + dz * dz;
        if (d < bestD) { bestD = d; best = i; }
    }
    return best;
}

static int bvh8LevelsFor(uint32_t count) {
    uint32_t cur = std::max<uint32_t>(1u, (count + 7u) / 8u);
    int lvl = 0;
    while (true) {
        ++lvl;
        if (cur == 1u || lvl >= 8) return lvl;
        cur = (cur + 7u) / 8u;
    }
}

static void pushUnique4(uint32_t* out, int& cnt, uint32_t val) {
    if (cnt >= 4) return;
    for (int j = 0; j < cnt; ++j) {
        if (out[j] == val) return;
    }
    out[cnt++] = val;
}

static inline float vec3DistSq(const Vec3f& a, const Vec3f& b) {
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

template <typename PosFn, typename CompFn>
static void appendClusters(
    std::vector<uint32_t>& spans,
    uint32_t baseOffset,
    uint32_t n,
    float maxDiag,
    PosFn&& posAt,
    CompFn&& compAt
) {
    uint32_t off = 0u;
    const float maxDiagSq = maxDiag * maxDiag;
    while (off < n) {
        const uint32_t comp0 = compAt(off);
        uint32_t cnt = 0u;
        Vec3f cLo{ std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max() };
        Vec3f cHi{ -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max() };
        while (off + cnt < n && cnt < MS_MAX_CLUSTER_VERTS) {
            if (compAt(off + cnt) != comp0) break;
            const Vec3f p = posAt(off + cnt);
            const Vec3f nLo{ std::min(cLo.x, p.x), std::min(cLo.y, p.y), std::min(cLo.z, p.z) };
            const Vec3f nHi{ std::max(cHi.x, p.x), std::max(cHi.y, p.y), std::max(cHi.z, p.z) };
            if (maxDiag > 0.0f && cnt >= 4u && vec3DistSq(nHi, nLo) > maxDiagSq) break;
            cLo = nLo; cHi = nHi;
            ++cnt;
        }
        spans.push_back(baseOffset + off);
        spans.push_back(cnt);
        off += cnt;
    }
}

static inline uint32_t popcount32(uint32_t x) {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    return (((x + (x >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
}

static inline uint32_t ctz32(uint32_t x) {
    if (x == 0u) return 32u;
    uint32_t n = 0u;
    while ((x & 1u) == 0u) { x >>= 1u; ++n; }
    return n;
}

using VertexIncidentFaces = std::vector<std::vector<std::pair<uint32_t, uint32_t>>>;

static void buildVertCrease8(
    FcdCoreMeshletData& data, const uint32_t* edges, const uint32_t* compIds,
    const std::vector<uint32_t>& origToReordV, const std::vector<uint32_t>& origToSlot,
    const std::vector<std::vector<uint32_t>>& edgeOrigFaces,
    const std::vector<std::vector<uint32_t>>& origVertEdges,
    const VertexIncidentFaces& rvIncidentFaces
) {
    uint32_t* table = data.reordVertAdj8.data() + data.vertexTableWords();
    auto face = [&](uint32_t slot) -> const uint32_t* {
        return &data.meshletFaceReordVerts[static_cast<size_t>(slot) * 4u];
    };
    auto contains = [](const uint32_t* fv, uint32_t rv) {
        return fv[0] == rv || fv[1] == rv || fv[2] == rv;
    };
    auto full = [&](uint32_t rv) { return table[static_cast<size_t>(rv) * 8u + 7u] != MS_INVALID_ID; };
    auto append = [&](uint32_t rv, uint32_t slot) {
        const uint32_t* fv = face(slot);
        if (fv[3] >= data.faceCount || contains(fv, rv)) return;
        // Partial explicit edge lists can disconnect a corner. Match faceComp's first-vertex rule.
        if (compIds[data.reordToOrigV[rv]] != compIds[data.reordToOrigV[fv[0]]]) return;
        uint32_t* row = table + static_cast<size_t>(rv) * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (row[j] == slot) return;
            if (row[j] == MS_INVALID_ID) { row[j] = slot; return; }
        }
    };

    // Opposite-edge wings take priority. Within each original edge use slot order,
    // including all other incident faces on a non-manifold edge.
    std::vector<uint32_t> slots;
    for (uint32_t oe = 0u; oe < data.edgeCount; ++oe) {
        const auto& incident = edgeOrigFaces[oe];
        if (incident.size() < 2u) continue;
        const size_t base = static_cast<size_t>(oe) * 2u;
        const uint32_t p = origToReordV[edges[base]], q = origToReordV[edges[base + 1u]];
        if (p == q) continue;
        slots.clear();
        for (uint32_t of : incident) {
            const uint32_t slot = origToSlot[of];
            if (slot >= data.slotCount) continue;
            const uint32_t* fv = face(slot);
            if (fv[3] < data.faceCount && contains(fv, p) && contains(fv, q)) slots.push_back(slot);
        }
        std::sort(slots.begin(), slots.end());
        for (uint32_t src : slots) {
            const uint32_t* fv = face(src);
            const auto corner = std::find_if(fv, fv + 3, [p, q](uint32_t rv) { return rv != p && rv != q; });
            if (corner == fv + 3) continue;
            for (uint32_t dst : slots) {
                if (full(*corner)) break;
                if (dst != src) append(*corner, dst);
            }
        }
    }

    // Fill spare slots through the complete ring in original edge order. Each
    // neighbor's incident list is already in slot order, even past neighbor eight.
    for (uint32_t rv = 0u; rv < data.vertexCount; ++rv) {
        const uint32_t ov = data.reordToOrigV[rv];
        for (uint32_t oe : origVertEdges[ov]) {
            if (full(rv)) break;
            const size_t base = static_cast<size_t>(oe) * 2u;
            const uint32_t nb = origToReordV[edges[base] == ov ? edges[base + 1u] : edges[base]];
            if (nb == rv) continue;
            for (const auto& [m, bit] : rvIncidentFaces[nb]) {
                append(rv, MS_MAX_FACES_PER_MESHLET * m + ctz32(bit));
                if (full(rv)) break;
            }
        }
    }
}

static void packTop2Mask(
    const std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>>& mMap,
    uint32_t* out6
) {
    std::vector<uint32_t> keys;
    keys.reserve(mMap.size());
    for (const auto& kv : mMap) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    uint32_t m0 = MS_INVALID_ID, m1 = MS_INVALID_ID;
    uint32_t inc0 = 0u, ring0 = 0u, inc1 = 0u, ring1 = 0u;
    uint32_t c0 = 0u, c1 = 0u;
    for (uint32_t m : keys) {
        const auto& pr = mMap.at(m);
        const uint32_t inc = pr.first;
        const uint32_t ring = pr.second & ~inc;
        const uint32_t cnt = popcount32(inc | ring);
        if (cnt > c0) {
            m1 = m0; c1 = c0; inc1 = inc0; ring1 = ring0;
            m0 = m; c0 = cnt; inc0 = inc; ring0 = ring;
        } else if (cnt > c1) {
            m1 = m; c1 = cnt; inc1 = inc; ring1 = ring;
        }
    }
    if (mMap.size() <= 2u && m0 != MS_INVALID_ID) {
        m0 |= MS_LOCAL_BIT;
    }
    out6[0] = m0;
    out6[1] = m1;
    out6[2] = inc0;
    out6[3] = ring0;
    out6[4] = inc1;
    out6[5] = ring1;
}

} // namespace

extern "C" {

FcdCoreMeshletData* fcd_core_meshlet_build(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const uint32_t* edges,
    uint32_t edge_count,
    const uint32_t* face_edges,
    const uint32_t* vert_adj8,
    const uint32_t* edge_adj8,
    const uint32_t* comp_ids,
    float avg_edge_len,
    float query_radius,
    int32_t high_recall,
    int32_t ee_both_sides
) {
    if (!std::isfinite(query_radius) || !(query_radius > 0.0f)) return nullptr;
    if (vertex_count > 0u && (!rest_positions || !vert_adj8 || !comp_ids)) return nullptr;
    if (face_count > 0u && (!faces || !face_edges)) return nullptr;
    if (edge_count > 0u && (!edges || !edge_adj8)) return nullptr;

    for (size_t i = 0u; i < static_cast<size_t>(face_count) * 3u; ++i) {
        if (faces[i] >= vertex_count) return nullptr;
    }
    for (size_t i = 0u; i < static_cast<size_t>(edge_count) * 2u; ++i) {
        if (edges[i] >= vertex_count) return nullptr;
    }
    for (size_t i = 0u; i < static_cast<size_t>(vertex_count) * 8u; ++i) {
        if (vert_adj8[i] != MS_INVALID_ID && vert_adj8[i] >= vertex_count) return nullptr;
    }

    try {
        const uint32_t v = vertex_count;
        const uint32_t f = face_count;
        const uint32_t e = edge_count;
        const bool highRecall = (high_recall != 0);
        const bool regularHigh = (high_recall == 1);
        const bool eeBothSides = (ee_both_sides != 0);
        const float maxClusterDiag = MS_CLUSTER_DIAG_MULT * query_radius;

        auto out = std::make_unique<FcdCoreMeshletData>();
        out->vertexCount = v;
        out->faceCount = f;
        out->edgeCount = e;
        out->highRecall = highRecall ? 1u : 0u;

        // 1) Rest positions, face centroids/components, and incidence
        std::vector<Vec3f> restP(v);
        for (uint32_t i = 0u; i < v; ++i) {
            restP[i] = {
                rest_positions[static_cast<size_t>(i) * 3u + 0u],
                rest_positions[static_cast<size_t>(i) * 3u + 1u],
                rest_positions[static_cast<size_t>(i) * 3u + 2u]
            };
        }
        std::vector<Vec3f> faceCent(f);
        std::vector<uint32_t> faceComp(f);
        std::vector<std::vector<uint32_t>> vertFaces(v);
        std::vector<std::vector<uint32_t>> edgeOrigFaces(e);
        for (uint32_t fi = 0u; fi < f; ++fi) {
            const uint32_t a = faces[static_cast<size_t>(fi) * 3u + 0u];
            const uint32_t b = faces[static_cast<size_t>(fi) * 3u + 1u];
            const uint32_t c = faces[static_cast<size_t>(fi) * 3u + 2u];
            faceCent[fi] = {
                (restP[a].x + restP[b].x + restP[c].x) * (1.0f / 3.0f),
                (restP[a].y + restP[b].y + restP[c].y) * (1.0f / 3.0f),
                (restP[a].z + restP[b].z + restP[c].z) * (1.0f / 3.0f)
            };
            faceComp[fi] = comp_ids[a];
            vertFaces[a].push_back(fi);
            if (b != a) vertFaces[b].push_back(fi);
            if (c != a && c != b) vertFaces[c].push_back(fi);
            for (uint32_t k = 0u; k < 3u; ++k) {
                const uint32_t eid = face_edges[static_cast<size_t>(fi) * 3u + k];
                if (eid != MS_INVALID_ID && eid < e && (edgeOrigFaces[eid].empty() || edgeOrigFaces[eid].back() != fi)) {
                    edgeOrigFaces[eid].push_back(fi);
                }
            }
        }
        std::vector<std::vector<uint32_t>> faceEdgeNbrs(f);
        for (const auto& fs : edgeOrigFaces) {
            if (fs.size() < 2u) continue;
            for (size_t i = 0u; i < fs.size(); ++i) {
                for (size_t j = i + 1u; j < fs.size(); ++j) {
                    if (fs[i] == fs[j]) continue;
                    faceEdgeNbrs[fs[i]].push_back(fs[j]);
                    faceEdgeNbrs[fs[j]].push_back(fs[i]);
                }
            }
        }

        // 2) Greedy component-aware meshlet growth (<= 32 faces, <= 32 vertices)
        const auto faceSeedOrder = CollisionMesh::buildBvh8Order(faceCent, faceComp, bvh8LevelsFor(f));
        struct RawMeshlet {
            std::vector<uint32_t> verts;
            std::vector<uint32_t> faces;
            std::vector<uint32_t> localFaces;
            Vec3f centroid;
            uint32_t comp;
        };
        std::vector<RawMeshlet> rawMeshlets;
        rawMeshlets.reserve((f + MS_MAX_FACES_PER_MESHLET - 1u) / MS_MAX_FACES_PER_MESHLET + 16u);
        std::vector<uint8_t> faceDone(f, 0u);
        std::vector<int32_t> vertStamp(v, -1);
        std::vector<uint8_t> vertLocal(v, 0u);
        std::vector<int32_t> candStamp(f, -1);
        std::vector<int> faceUnassignedDeg(f);
        for (uint32_t fi = 0u; fi < f; ++fi) faceUnassignedDeg[fi] = static_cast<int>(faceEdgeNbrs[fi].size());
        std::vector<uint32_t> cands; cands.reserve(128u);
        std::vector<uint32_t> nextSeeds; nextSeeds.reserve(64u);

        const float invAvgEdge2 = 1.0f / std::max(avg_edge_len * avg_edge_len, 1e-8f);
        uint32_t seedCursor = 0u;
        int32_t meshletId = 0;

        auto addFace = [&](uint32_t fi, int32_t stamp, std::vector<uint32_t>& mVerts,
                           std::vector<uint32_t>& mFaces, std::vector<uint32_t>& mLocal, Vec3f& centSum) {
            faceDone[fi] = 1u;
            for (uint32_t nf : faceEdgeNbrs[fi]) faceUnassignedDeg[nf] -= 1;
            auto localVert = [&](uint32_t vi) -> uint32_t {
                if (vertStamp[vi] != stamp) {
                    vertStamp[vi] = stamp;
                    vertLocal[vi] = static_cast<uint8_t>(mVerts.size());
                    mVerts.push_back(vi);
                }
                return static_cast<uint32_t>(vertLocal[vi]);
            };
            const uint32_t l0 = localVert(faces[static_cast<size_t>(fi) * 3u + 0u]);
            const uint32_t l1 = localVert(faces[static_cast<size_t>(fi) * 3u + 1u]);
            const uint32_t l2 = localVert(faces[static_cast<size_t>(fi) * 3u + 2u]);
            mFaces.push_back(fi);
            mLocal.push_back(l0 | (l1 << 8u) | (l2 << 16u));
            centSum.x += faceCent[fi].x; centSum.y += faceCent[fi].y; centSum.z += faceCent[fi].z;
            for (uint32_t nf : faceEdgeNbrs[fi]) {
                if (!faceDone[nf] && candStamp[nf] != stamp) {
                    candStamp[nf] = stamp;
                    cands.push_back(nf);
                }
            }
        };

        auto pickBestCandidate = [&](uint32_t comp, int32_t stamp, size_t mVertCount, const Vec3f& curCent,
                                     float addW, float distW, float degW) -> int {
            int bestIdx = -1;
            float bestScore = std::numeric_limits<float>::max();
            for (size_t ci = 0u; ci < cands.size(); ++ci) {
                const uint32_t cf = cands[ci];
                if (faceDone[cf] || faceComp[cf] != comp) continue;
                const uint32_t va = faces[static_cast<size_t>(cf) * 3u + 0u];
                const uint32_t vb = faces[static_cast<size_t>(cf) * 3u + 1u];
                const uint32_t vc = faces[static_cast<size_t>(cf) * 3u + 2u];
                size_t added = 0u;
                if (vertStamp[va] != stamp) ++added;
                if (vertStamp[vb] != stamp && vb != va) ++added;
                if (vertStamp[vc] != stamp && vc != va && vc != vb) ++added;
                if (mVertCount + added > MS_MAX_VERTS_PER_MESHLET) continue;
                const float d2 = vec3DistSq(faceCent[cf], curCent) * invAvgEdge2;
                const float score = static_cast<float>(added) * addW + d2 * distW + static_cast<float>(faceUnassignedDeg[cf]) * degW;
                if (score < bestScore) { bestScore = score; bestIdx = static_cast<int>(ci); }
            }
            return bestIdx;
        };

        while (true) {
            int seed = -1, bestDeg = std::numeric_limits<int>::max(), bestSeedIdx = -1;
            for (size_t i = 0u; i < nextSeeds.size(); ++i) {
                const uint32_t s = nextSeeds[i];
                if (!faceDone[s] && faceUnassignedDeg[s] < bestDeg) {
                    bestDeg = faceUnassignedDeg[s];
                    seed = static_cast<int>(s);
                    bestSeedIdx = static_cast<int>(i);
                }
            }
            if (bestSeedIdx >= 0) {
                nextSeeds[static_cast<size_t>(bestSeedIdx)] = nextSeeds.back();
                nextSeeds.pop_back();
            } else {
                while (seedCursor < f) {
                    const uint32_t cand = faceSeedOrder[seedCursor++];
                    if (!faceDone[cand]) { seed = static_cast<int>(cand); break; }
                }
            }
            if (seed < 0) break;

            const int32_t stamp = meshletId++;
            const uint32_t comp = faceComp[static_cast<size_t>(seed)];
            RawMeshlet rm{};
            rm.verts.reserve(MS_MAX_VERTS_PER_MESHLET);
            rm.faces.reserve(MS_MAX_FACES_PER_MESHLET);
            rm.localFaces.reserve(MS_MAX_FACES_PER_MESHLET);
            Vec3f centSum{ 0.0f, 0.0f, 0.0f };
            cands.clear();

            addFace(static_cast<uint32_t>(seed), stamp, rm.verts, rm.faces, rm.localFaces, centSum);
            while (rm.faces.size() < MS_MAX_FACES_PER_MESHLET) {
                const float invN = 1.0f / static_cast<float>(rm.faces.size());
                const Vec3f curCent{ centSum.x * invN, centSum.y * invN, centSum.z * invN };
                int bestIdx = pickBestCandidate(comp, stamp, rm.verts.size(), curCent, 3.0f, 0.25f, 0.15f);
                if (bestIdx < 0) {
                    for (uint32_t mv : rm.verts) {
                        for (uint32_t cf : vertFaces[mv]) {
                            if (!faceDone[cf] && candStamp[cf] != stamp && faceComp[cf] == comp) {
                                candStamp[cf] = stamp;
                                cands.push_back(cf);
                            }
                        }
                    }
                    bestIdx = pickBestCandidate(comp, stamp, rm.verts.size(), curCent, 1.5f, 0.35f, 0.0f);
                }
                if (bestIdx < 0) break;
                const uint32_t chosen = cands[static_cast<size_t>(bestIdx)];
                cands[static_cast<size_t>(bestIdx)] = cands.back();
                cands.pop_back();
                addFace(chosen, stamp, rm.verts, rm.faces, rm.localFaces, centSum);
            }
            nextSeeds.clear();
            for (uint32_t cf : cands) { if (!faceDone[cf]) nextSeeds.push_back(cf); }
            const float invN = 1.0f / static_cast<float>(rm.faces.size());
            rm.centroid = { centSum.x * invN, centSum.y * invN, centSum.z * invN };
            rm.comp = comp;
            rawMeshlets.push_back(std::move(rm));
        }

        const uint32_t mCount = static_cast<uint32_t>(rawMeshlets.size());
        std::vector<Vec3f> mCents(mCount);
        std::vector<uint32_t> mComps(mCount);
        for (uint32_t i = 0u; i < mCount; ++i) {
            mCents[i] = rawMeshlets[i].centroid;
            mComps[i] = rawMeshlets[i].comp;
        }
        const auto mOrder = CollisionMesh::buildBvh8Order(mCents, mComps, bvh8LevelsFor(mCount));

        // 3) Reorder vertices per component into extent-capped clusters
        uint32_t maxComp = 0u;
        for (uint32_t vi = 0u; vi < v; ++vi) maxComp = std::max(maxComp, comp_ids[vi]);
        if (v > 0u && maxComp >= v) return nullptr;
        std::vector<std::vector<uint32_t>> compVerts(static_cast<size_t>(maxComp) + 1u);
        for (uint32_t vi = 0u; vi < v; ++vi) compVerts[comp_ids[vi]].push_back(vi);

        auto& reordToOrigV = out->reordToOrigV;
        reordToOrigV.reserve(v);
        std::vector<uint32_t> origToReordV(v, MS_INVALID_ID);
        auto& clusterSpans = out->clusterSpans;

        for (const auto& list : compVerts) {
            if (list.empty()) continue;
            const uint32_t n = static_cast<uint32_t>(list.size());
            std::vector<Vec3f> pts(n);
            std::vector<uint32_t> zComp(n, 0u);
            for (uint32_t i = 0u; i < n; ++i) pts[i] = restP[list[i]];
            const auto localOrder = CollisionMesh::buildBvh8Order(pts, zComp, bvh8LevelsFor(n));
            const uint32_t baseStart = static_cast<uint32_t>(reordToOrigV.size());
            for (uint32_t idx : localOrder) {
                const uint32_t ov = list[idx];
                origToReordV[ov] = static_cast<uint32_t>(reordToOrigV.size());
                reordToOrigV.push_back(ov);
            }
            appendClusters(clusterSpans, baseStart, n, maxClusterDiag,
                           [&](uint32_t k) { return restP[reordToOrigV[baseStart + k]]; },
                           [](uint32_t) { return 0u; });
        }
        if (v > 0u) {
            const uint32_t anchor = origToReordV[centralVertex(restP)];
            out->anchorRv = (anchor < v) ? anchor : 0u;
        }

        auto& reordVertAdj8 = out->reordVertAdj8;
        const size_t words = out->vertexTableWords();
        reordVertAdj8.assign(regularHigh ? 2u * words : words, MS_INVALID_ID);
        for (uint32_t rv = 0u; rv < v; ++rv) {
            const uint32_t ov = reordToOrigV[rv];
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t nb = vert_adj8[static_cast<size_t>(ov) * 8u + k];
                if (nb != MS_INVALID_ID) {
                    reordVertAdj8[static_cast<size_t>(rv) * 8u + k] = origToReordV[nb];
                }
            }
        }

        // 4) Reorder edges spatially + identify long edges (> 2r)
        std::vector<uint32_t> edgeOrder;
        if (high_recall == FCD_MESHLET_HIGH_RECALL_SPATIAL) {
            // Keep both the queries and consecutive groups of 16 targets coherent.
            // Edge IDs in the outputs and ownership tests stay in original order.
            std::vector<Vec3f> centers(e);
            std::vector<uint32_t> components(e);
            for (uint32_t i = 0; i < e; ++i) {
                const auto base = static_cast<size_t>(i) * 2u;
                const auto& a = restP[edges[base]];
                const auto& b = restP[edges[base + 1u]];
                centers[i] = {0.5f * a.x + 0.5f * b.x, 0.5f * a.y + 0.5f * b.y, 0.5f * a.z + 0.5f * b.z};
                components[i] = comp_ids[edges[base]];
            }
            edgeOrder = CollisionMesh::buildBvh8Order(centers, components, bvh8LevelsFor(e));
        } else {
            std::vector<std::pair<uint64_t, uint32_t>> edgeSortKeys;
            edgeSortKeys.reserve(e);
            for (uint32_t oe = 0u; oe < e; ++oe) {
                const uint32_t r0 = origToReordV[edges[static_cast<size_t>(oe) * 2u + 0u]];
                const uint32_t r1 = origToReordV[edges[static_cast<size_t>(oe) * 2u + 1u]];
                edgeSortKeys.push_back({ (static_cast<uint64_t>(std::min(r0, r1)) << 32) | static_cast<uint64_t>(std::max(r0, r1)), oe });
            }
            std::sort(edgeSortKeys.begin(), edgeSortKeys.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first < b.first : a.second < b.second; });
            edgeOrder.reserve(e);
            for (const auto& entry : edgeSortKeys) edgeOrder.push_back(entry.second);
        }

        std::vector<uint32_t> origToReordE(e, MS_INVALID_ID);
        auto& reordEdgeInfo = out->reordEdgeInfo;
        reordEdgeInfo.assign(static_cast<size_t>(std::max<uint32_t>(1u, e)) * 4u, 0u);
        const float vThreshLen = MS_VIRT_THRESH_MULT * query_radius;
        const float vSpaceLen = MS_VIRT_SPACE_MULT * query_radius;

        struct LongEdgeRec {
            uint32_t re, rv0, rv1, count, comp;
            Vec3f midpoint, p0, p1;
        };
        std::vector<LongEdgeRec> longRecs;
        for (uint32_t re = 0u; re < e; ++re) {
            const uint32_t origE = edgeOrder[re];
            origToReordE[origE] = re;
            const uint32_t ov0 = edges[static_cast<size_t>(origE) * 2u + 0u];
            const uint32_t ov1 = edges[static_cast<size_t>(origE) * 2u + 1u];
            const uint32_t rv0 = origToReordV[ov0], rv1 = origToReordV[ov1];
            const size_t base = static_cast<size_t>(re) * 4u;
            reordEdgeInfo[base + 0u] = rv0;
            reordEdgeInfo[base + 1u] = rv1;
            reordEdgeInfo[base + 2u] = origE;
            reordEdgeInfo[base + 3u] = 0u;
            const Vec3f& p0 = restP[ov0];
            const Vec3f& p1 = restP[ov1];
            const float len = std::sqrt(vec3DistSq(p0, p1));
            if (len > vThreshLen) {
                // Capped before the conversion: a ratio past uint32_t is undefined to convert.
                const uint32_t k = std::min<uint32_t>(
                    32u,
                    std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(std::min(len / vSpaceLen, 64.0f))) - 1u)
                );
                longRecs.push_back({ re, rv0, rv1, k, comp_ids[ov0],
                                     { (p0.x + p1.x) * 0.5f, (p0.y + p1.y) * 0.5f, (p0.z + p1.z) * 0.5f }, p0, p1 });
            }
        }

        // 5) Reordered edge-wing adjacency (high-recall mode also fills cold SoA second 4-entry array)
        const size_t edgeAlloc = static_cast<size_t>(std::max<uint32_t>(1u, e)) * 4u;
        auto& reordEdgeAdj4 = out->reordEdgeAdj4;
        auto& reordEdgeAdjExtra4 = out->reordEdgeAdjExtra4;
        reordEdgeAdj4.assign(edgeAlloc, MS_INVALID_ID);
        if (highRecall) reordEdgeAdjExtra4.assign(edgeAlloc, MS_INVALID_ID);
        for (uint32_t re = 0u; re < e; ++re) {
            const uint32_t origE = reordEdgeInfo[static_cast<size_t>(re) * 4u + 2u];
            uint32_t arr[8] = { MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID,
                                MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID, MS_INVALID_ID };
            int cnt = 0;
            const int cap = highRecall ? 8 : 4;
            auto pushUnique = [&](uint32_t val) {
                if (cnt >= cap || val == re) return;
                for (int j = 0; j < cnt; ++j) if (arr[j] == val) return;
                arr[cnt++] = val;
            };
            for (uint32_t origF : edgeOrigFaces[origE]) {
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t fe = face_edges[static_cast<size_t>(origF) * 3u + k];
                    if (fe != MS_INVALID_ID && fe < e && fe != origE) pushUnique(origToReordE[fe]);
                }
            }
            if (cnt < cap) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t ne = edge_adj8[static_cast<size_t>(origE) * 8u + k];
                    if (ne == MS_INVALID_ID || ne >= e) break;
                    pushUnique(origToReordE[ne]);
                    if (cnt >= cap) break;
                }
            }
            const size_t base = static_cast<size_t>(re) * 4u;
            std::memcpy(&reordEdgeAdj4[base], arr, 4u * sizeof(uint32_t));
            if (highRecall) std::memcpy(&reordEdgeAdjExtra4[base], arr + 4, 4u * sizeof(uint32_t));
        }

        // 6) Virtual interior query samples on long edges
        auto& virtSampleInfo = out->virtSampleInfo;
        if (!longRecs.empty()) {
            std::vector<Vec3f> lCents(longRecs.size());
            std::vector<uint32_t> lComps(longRecs.size());
            for (size_t i = 0u; i < longRecs.size(); ++i) {
                lCents[i] = longRecs[i].midpoint;
                lComps[i] = longRecs[i].comp;
            }
            const auto lOrder = CollisionMesh::buildBvh8Order(
                lCents, lComps, bvh8LevelsFor(static_cast<uint32_t>(longRecs.size()))
            );
            std::vector<Vec3f> virtRestPos;
            std::vector<uint32_t> virtComp;
            std::vector<uint32_t> virtParentRe;

            for (uint32_t ordIdx : lOrder) {
                const auto& rec = longRecs[ordIdx];
                const size_t virtOff64 = virtSampleInfo.size() / 4u;
                if (virtOff64 >= (1u << 24) || rec.count > 32u) return nullptr;
                const uint32_t virtOff = static_cast<uint32_t>(virtOff64);
                reordEdgeInfo[static_cast<size_t>(rec.re) * 4u + 3u] = (virtOff << 8u) | rec.count;
                for (uint32_t j = 1u; j <= rec.count; ++j) {
                    const float t = static_cast<float>(j) / static_cast<float>(rec.count + 1u);
                    uint32_t tBits = 0u;
                    std::memcpy(&tBits, &t, sizeof(uint32_t));
                    virtSampleInfo.push_back(rec.rv0);
                    virtSampleInfo.push_back(rec.rv1);
                    virtSampleInfo.push_back(tBits);
                    virtSampleInfo.push_back(MS_INVALID_ID);
                    virtRestPos.push_back({
                        rec.p0.x + (rec.p1.x - rec.p0.x) * t,
                        rec.p0.y + (rec.p1.y - rec.p0.y) * t,
                        rec.p0.z + (rec.p1.z - rec.p0.z) * t
                    });
                    virtComp.push_back(rec.comp);
                    virtParentRe.push_back(rec.re);
                }
            }
            const size_t vVirtCount = virtSampleInfo.size() / 4u;
            for (size_t vi = 0u; vi < vVirtCount; ++vi) {
                const uint32_t* adj = &reordEdgeAdj4[static_cast<size_t>(virtParentRe[vi]) * 4u];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t we = adj[k];
                    if (we == MS_INVALID_ID || we >= e) continue;
                    const uint32_t wSpan = reordEdgeInfo[static_cast<size_t>(we) * 4u + 3u];
                    const uint32_t wCnt = wSpan & 0xFFu;
                    if (wCnt > 0u) {
                        virtSampleInfo[vi * 4u + 3u] = v + (wSpan >> 8u) + (wCnt >> 1u);
                        break;
                    }
                }
            }
            appendClusters(clusterSpans, v, static_cast<uint32_t>(vVirtCount), maxClusterDiag,
                           [&](uint32_t k) { return virtRestPos[k]; },
                           [&](uint32_t k) { return virtComp[k]; });
        }

        const size_t vVirt64 = virtSampleInfo.size() / 4u;
        if (vVirt64 > static_cast<size_t>(std::numeric_limits<uint32_t>::max() - v)) return nullptr;
        const uint32_t vVirt = static_cast<uint32_t>(vVirt64);
        const uint32_t totalQ = v + vVirt;
        out->meshletCount = mCount;
        out->queryClusterCount = static_cast<uint32_t>(clusterSpans.size() / 2u);
        out->virtSampleCount = vVirt;
        out->totalQueryCount = totalQ;

        // 7) Pack meshlets at stride 32 + build edge-adjacent face slots
        const uint32_t slotCount = std::max<uint32_t>(1u, mCount) * 32u;
        out->slotCount = slotCount;
        auto& meshletReordVerts = out->meshletReordVerts;
        auto& meshletFaceCount = out->meshletFaceCount;
        auto& meshletFacesLocal = out->meshletFacesLocal;
        auto& meshletFaceReordVerts = out->meshletFaceReordVerts;
        auto& meshletFaceReordEdges = out->meshletFaceReordEdges;
        meshletReordVerts.assign(slotCount, 0u);
        meshletFaceCount.assign(std::max<uint32_t>(1u, mCount), 0u);
        meshletFacesLocal.assign(slotCount, 0u);
        meshletFaceReordVerts.assign(static_cast<size_t>(slotCount) * 4u, 0u);
        meshletFaceReordEdges.assign(static_cast<size_t>(slotCount) * 4u, MS_INVALID_ID);
        for (uint32_t s = 0u; s < slotCount; ++s) {
            meshletFaceReordVerts[static_cast<size_t>(s) * 4u + 3u] = MS_INVALID_ID;
            meshletFaceReordEdges[static_cast<size_t>(s) * 4u + 3u] = 0u;
        }
        std::vector<uint32_t> origToSlot(f, MS_INVALID_ID);

        for (uint32_t m = 0u; m < mCount; ++m) {
            const auto& rm = rawMeshlets[mOrder[m]];
            meshletFaceCount[m] = static_cast<uint32_t>(rm.faces.size());
            const uint32_t base = m * 32u;
            const uint32_t padRv = rm.verts.empty() ? 0u : origToReordV[rm.verts[0]];
            for (uint32_t i = 0u; i < 32u; ++i) {
                meshletReordVerts[base + i] = (i < rm.verts.size()) ? origToReordV[rm.verts[i]] : padRv;
            }
            for (size_t fi = 0u; fi < rm.faces.size(); ++fi) {
                const uint32_t slot = base + static_cast<uint32_t>(fi);
                const uint32_t origF = rm.faces[fi];
                const uint32_t packed = rm.localFaces[fi];
                origToSlot[origF] = slot;
                meshletFacesLocal[slot] = packed;
                const size_t s4 = static_cast<size_t>(slot) * 4u;
                meshletFaceReordVerts[s4 + 0u] = origToReordV[rm.verts[packed & 31u]];
                meshletFaceReordVerts[s4 + 1u] = origToReordV[rm.verts[(packed >> 8u) & 31u]];
                meshletFaceReordVerts[s4 + 2u] = origToReordV[rm.verts[(packed >> 16u) & 31u]];
                meshletFaceReordVerts[s4 + 3u] = origF;
                uint32_t maxOrig = 0u;
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t oe = face_edges[static_cast<size_t>(origF) * 3u + k];
                    if (oe != MS_INVALID_ID && oe < e) {
                        meshletFaceReordEdges[s4 + k] = origToReordE[oe];
                        if (oe > maxOrig) maxOrig = oe;
                    }
                }
                meshletFaceReordEdges[s4 + 3u] = maxOrig;
            }
        }

        auto& faceAdj4 = out->faceAdj4;
        faceAdj4.assign(static_cast<size_t>(slotCount) * 4u, MS_INVALID_ID);
        for (uint32_t m = 0u; m < mCount; ++m) {
            for (uint32_t fi = 0u; fi < meshletFaceCount[m]; ++fi) {
                const uint32_t slot = m * 32u + fi;
                const uint32_t origF = meshletFaceReordVerts[static_cast<size_t>(slot) * 4u + 3u];
                uint32_t* out4 = &faceAdj4[static_cast<size_t>(slot) * 4u];
                int cnt = 0;
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t oe = face_edges[static_cast<size_t>(origF) * 3u + k];
                    if (oe == MS_INVALID_ID || oe >= e) continue;
                    for (uint32_t nf : edgeOrigFaces[oe]) {
                        if (nf == origF) continue;
                        const uint32_t nSlot = origToSlot[nf];
                        if (nSlot != MS_INVALID_ID) pushUnique4(out4, cnt, nSlot);
                    }
                }
                if (cnt < 4) {
                    const int directCnt = cnt;
                    for (int d = 0; d < directCnt && cnt < 4; ++d) {
                        const uint32_t dOrigF = meshletFaceReordVerts[static_cast<size_t>(out4[d]) * 4u + 3u];
                        for (uint32_t nf2 : faceEdgeNbrs[dOrigF]) {
                            if (nf2 == origF) continue;
                            const uint32_t nSlot = origToSlot[nf2];
                            if (nSlot != MS_INVALID_ID) {
                                pushUnique4(out4, cnt, nSlot);
                                if (cnt >= 4) break;
                            }
                        }
                    }
                }
            }
        }

        // 8) Topological 2-ring non-1-ring edges (& 1-ring opposite-crease edges in high-recall mode)
        std::vector<std::vector<uint32_t>> origVertEdges(v);
        for (uint32_t oe = 0u; oe < e; ++oe) {
            origVertEdges[edges[static_cast<size_t>(oe) * 2u + 0u]].push_back(oe);
            origVertEdges[edges[static_cast<size_t>(oe) * 2u + 1u]].push_back(oe);
        }
        auto& reordEdgeHop4 = out->reordEdgeHop4;
        auto& reordEdgeCrease4 = out->reordEdgeCrease4;
        reordEdgeHop4.assign(edgeAlloc, MS_INVALID_ID);
        if (highRecall) reordEdgeCrease4.assign(edgeAlloc, MS_INVALID_ID);
        std::vector<int32_t> vMark1(v, -1), vMark2(v, -1);
        std::vector<uint32_t> ring1, ring2;
        ring1.reserve(20u); ring2.reserve(48u);
        std::vector<std::pair<float, uint32_t>> creaseCands;
        creaseCands.reserve(12u);

        for (uint32_t re = 0u; re < e; ++re) {
            const uint32_t origE = reordEdgeInfo[static_cast<size_t>(re) * 4u + 2u];
            const int32_t stamp = static_cast<int32_t>(re);
            const uint32_t a = edges[static_cast<size_t>(origE) * 2u + 0u];
            const uint32_t b = edges[static_cast<size_t>(origE) * 2u + 1u];
            ring1.clear(); ring2.clear();
            vMark1[a] = stamp; ring1.push_back(a);
            if (b != a) { vMark1[b] = stamp; ring1.push_back(b); }
            const uint32_t ends[2] = { a, b };
            for (uint32_t u : ends) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t nb = vert_adj8[static_cast<size_t>(u) * 8u + k];
                    if (nb == MS_INVALID_ID) break;
                    if (vMark1[nb] != stamp) { vMark1[nb] = stamp; ring1.push_back(nb); }
                }
            }
            if (highRecall) {
                const Vec3f eMid{ (restP[a].x + restP[b].x) * 0.5f, (restP[a].y + restP[b].y) * 0.5f, (restP[a].z + restP[b].z) * 0.5f };
                creaseCands.clear();
                for (uint32_t r1v : ring1) {
                    if (r1v == a || r1v == b) continue;
                    for (uint32_t candOrigE : origVertEdges[r1v]) {
                        if (candOrigE == origE || (!eeBothSides && candOrigE < origE)) continue;
                        const uint32_t ea = edges[static_cast<size_t>(candOrigE) * 2u + 0u];
                        const uint32_t eb = edges[static_cast<size_t>(candOrigE) * 2u + 1u];
                        if (ea == a || ea == b || eb == a || eb == b) continue;
                        if (vMark1[ea] == stamp && vMark1[eb] == stamp) {
                            const uint32_t reC = origToReordE[candOrigE];
                            bool seen = false;
                            for (const auto& item : creaseCands) if (item.second == reC) { seen = true; break; }
                            if (!seen) {
                                const Vec3f cMid{
                                    (restP[ea].x + restP[eb].x) * 0.5f,
                                    (restP[ea].y + restP[eb].y) * 0.5f,
                                    (restP[ea].z + restP[eb].z) * 0.5f
                                };
                                creaseCands.push_back({ vec3DistSq(cMid, eMid), reC });
                            }
                        }
                    }
                }
                std::sort(creaseCands.begin(), creaseCands.end(), [](const auto& lhs, const auto& rhs) {
                    return lhs.first != rhs.first ? lhs.first < rhs.first : lhs.second < rhs.second;
                });
                uint32_t* crease = &reordEdgeCrease4[static_cast<size_t>(re) * 4u];
                int cCnt = 0;
                for (const auto& item : creaseCands) {
                    pushUnique4(crease, cCnt, item.second);
                    if (cCnt == 4) break;
                }
            }
            for (uint32_t r1v : ring1) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t r2v = vert_adj8[static_cast<size_t>(r1v) * 8u + k];
                    if (r2v == MS_INVALID_ID) break;
                    if (vMark1[r2v] != stamp && vMark2[r2v] != stamp) { vMark2[r2v] = stamp; ring2.push_back(r2v); }
                }
            }
            uint32_t* hop = &reordEdgeHop4[static_cast<size_t>(re) * 4u];
            int hCnt = 0;
            auto scanRing2 = [&](bool bothInRing2) {
                for (uint32_t r2i : ring2) {
                    for (uint32_t candOrigE : origVertEdges[r2i]) {
                        if (candOrigE == origE || (!eeBothSides && candOrigE < origE)) continue;
                        const uint32_t ea = edges[static_cast<size_t>(candOrigE) * 2u + 0u];
                        const uint32_t eb = edges[static_cast<size_t>(candOrigE) * 2u + 1u];
                        if (bothInRing2 ? (vMark2[ea] != stamp || vMark2[eb] != stamp)
                                        : (vMark1[ea] == stamp || vMark1[eb] == stamp)) continue;
                        pushUnique4(hop, hCnt, origToReordE[candOrigE]);
                        if (hCnt == 4) return;
                    }
                }
            };
            scanRing2(true);
            if (hCnt < 4) scanRing2(false);
        }

        // 9) Top-2 local meshlets per query point with exact incident & 1-ring masks
        const uint32_t maskAlloc = std::max<uint32_t>(1u, totalQ);
        auto& vertLocalMask = out->vertLocalMask;
        vertLocalMask.assign(static_cast<size_t>(maskAlloc) * 6u, 0u);
        for (uint32_t i = 0u; i < maskAlloc; ++i) {
            vertLocalMask[static_cast<size_t>(i) * 6u + 0u] = MS_INVALID_ID;
            vertLocalMask[static_cast<size_t>(i) * 6u + 1u] = MS_INVALID_ID;
        }
        VertexIncidentFaces rvIncidentFaces(v);
        for (uint32_t m = 0u; m < mCount; ++m) {
            for (uint32_t fi = 0u; fi < meshletFaceCount[m]; ++fi) {
                const size_t s4 = static_cast<size_t>(m * 32u + fi) * 4u;
                const uint32_t fvx = meshletFaceReordVerts[s4 + 0u];
                const uint32_t fvy = meshletFaceReordVerts[s4 + 1u];
                const uint32_t fvz = meshletFaceReordVerts[s4 + 2u];
                const uint32_t bit = 1u << fi;
                rvIncidentFaces[fvx].push_back({ m, bit });
                if (fvy != fvx) rvIncidentFaces[fvy].push_back({ m, bit });
                if (fvz != fvx && fvz != fvy) rvIncidentFaces[fvz].push_back({ m, bit });
            }
        }
        if (regularHigh) {
            buildVertCrease8(*out, edges, comp_ids, origToReordV, origToSlot,
                             edgeOrigFaces, origVertEdges, rvIncidentFaces);
        }
        for (uint32_t rv = 0u; rv < v; ++rv) {
            std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> mMap;
            for (const auto& pr : rvIncidentFaces[rv]) mMap[pr.first].first |= pr.second;
            const uint32_t* adj = &reordVertAdj8[static_cast<size_t>(rv) * 8u];
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t nb = adj[k];
                if (nb == MS_INVALID_ID || nb >= v) break;
                for (const auto& pr : rvIncidentFaces[nb]) mMap[pr.first].second |= pr.second;
            }
            packTop2Mask(mMap, &vertLocalMask[static_cast<size_t>(rv) * 6u]);
        }
        if (vVirt > 0u) {
            std::vector<int32_t> r1Mark(v, -1);
            std::vector<uint32_t> r1List; r1List.reserve(16u);
            for (uint32_t vi = 0u; vi < vVirt; ++vi) {
                const uint32_t u0 = virtSampleInfo[static_cast<size_t>(vi) * 4u + 0u];
                const uint32_t u1 = virtSampleInfo[static_cast<size_t>(vi) * 4u + 1u];
                const int32_t stamp = static_cast<int32_t>(vi);
                r1List.clear();
                const uint32_t ends[2] = { u0, u1 };
                for (uint32_t u : ends) {
                    const uint32_t* adj = &reordVertAdj8[static_cast<size_t>(u) * 8u];
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const uint32_t nb = adj[k];
                        if (nb == MS_INVALID_ID || nb >= v) break;
                        if (nb != u0 && nb != u1 && r1Mark[nb] != stamp) { r1Mark[nb] = stamp; r1List.push_back(nb); }
                    }
                }
                std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> mMap;
                for (uint32_t u : ends) {
                    for (const auto& pr : rvIncidentFaces[u]) mMap[pr.first].first |= pr.second;
                }
                for (uint32_t nbi : r1List) {
                    for (const auto& pr : rvIncidentFaces[nbi]) {
                        const size_t s4 = static_cast<size_t>(pr.first * 32u + ctz32(pr.second)) * 4u;
                        const uint32_t fvx = meshletFaceReordVerts[s4 + 0u];
                        const uint32_t fvy = meshletFaceReordVerts[s4 + 1u];
                        const uint32_t fvz = meshletFaceReordVerts[s4 + 2u];
                        if (fvx == u0 || fvx == u1 || fvy == u0 || fvy == u1 || fvz == u0 || fvz == u1) continue;
                        const int c = (fvx < v && r1Mark[fvx] == stamp ? 1 : 0)
                                    + (fvy < v && r1Mark[fvy] == stamp ? 1 : 0)
                                    + (fvz < v && r1Mark[fvz] == stamp ? 1 : 0);
                        if (c >= 2) mMap[pr.first].second |= pr.second;
                    }
                }
                packTop2Mask(mMap, &vertLocalMask[static_cast<size_t>(v + vi) * 6u]);
            }
        }

        return out.release();
    } catch (...) {
        return nullptr;
    }
}

FcdCoreMeshletView fcd_core_meshlet_view(const FcdCoreMeshletData* data) {
    FcdCoreMeshletView view{};
    if (!data) return view;
    view.vertex_count             = data->vertexCount;
    view.face_count               = data->faceCount;
    view.edge_count               = data->edgeCount;
    view.meshlet_count            = data->meshletCount;
    view.slot_count               = data->slotCount;
    view.query_cluster_count      = data->queryClusterCount;
    view.virt_sample_count        = data->virtSampleCount;
    view.total_query_count        = data->totalQueryCount;
    view.high_recall              = data->highRecall;
    view.anchor_rv                = data->anchorRv;
    view.reord_to_orig_v          = vecDataOrNull(data->reordToOrigV);
    view.meshlet_reord_verts      = vecDataOrNull(data->meshletReordVerts);
    view.meshlet_face_count       = vecDataOrNull(data->meshletFaceCount);
    view.meshlet_faces_local      = vecDataOrNull(data->meshletFacesLocal);
    view.meshlet_face_reord_verts = vecDataOrNull(data->meshletFaceReordVerts);
    view.meshlet_face_reord_edges = vecDataOrNull(data->meshletFaceReordEdges);
    view.cluster_spans            = vecDataOrNull(data->clusterSpans);
    view.reord_vert_adj8          = vecDataOrNull(data->reordVertAdj8);
    view.face_adj4                = vecDataOrNull(data->faceAdj4);
    view.reord_edge_info          = vecDataOrNull(data->reordEdgeInfo);
    view.reord_edge_adj4          = vecDataOrNull(data->reordEdgeAdj4);
    view.reord_edge_adj_extra4    = vecDataOrNull(data->reordEdgeAdjExtra4);
    view.reord_edge_hop4          = vecDataOrNull(data->reordEdgeHop4);
    view.reord_edge_crease4       = vecDataOrNull(data->reordEdgeCrease4);
    view.vert_local_mask          = vecDataOrNull(data->vertLocalMask);
    view.virt_sample_info         = vecDataOrNull(data->virtSampleInfo);
    const size_t words = data->vertexTableWords();
    view.reord_vert_crease8       = data->reordVertAdj8.size() == 2u * words
                                    ? data->reordVertAdj8.data() + words : nullptr;
    return view;
}

void fcd_core_meshlet_destroy(FcdCoreMeshletData* data) {
    delete data;
}

} // extern "C"
