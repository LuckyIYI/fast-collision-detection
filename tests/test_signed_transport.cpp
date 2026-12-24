// Standalone C++17 test. The shared scene generators and tie oracle
// have no device dependencies. Run with --suite for every pose.
#include "fast_collision.h"
#include "signed_distance.hpp"
#include "signed_transport.hpp"
#include "signed_transport_fixtures.hpp"
#include "../bench/scenes.hpp"
#include "../cuda/bench/oracle.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
using Index = uint32_t;
using Handle = std::unique_ptr<FcdDetector, decltype(&fcd_destroy)>;

void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

#if (defined(__clang__) || defined(__GNUC__)) && !defined(FCD_SIGNED_SCALAR)
fcd::projection::TwoPoints lanes(fcd::projection::Vec a, fcd::projection::Vec b) {
    using fcd::projection::Pair;
    return {Pair{a.x, b.x}, Pair{a.y, b.y}, Pair{a.z, b.z}};
}
#endif

// Repeat inputs to cover collapsed triangles, points and parallel segments.
void projections() {
    namespace reference = fcd_bench::oracle;
    const reference::V3 nodes[] = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0},         {0, 1, 0},
                                   {1, 1, 0}, {0, 0, 1}, {.5f, .5f, 1.e-6f}};
    for (reference::V3 a : nodes) {
        for (reference::V3 b : nodes) {
            for (reference::V3 c : nodes) {
                for (reference::V3 p : nodes) {
                    const fcd::projection::Vec x{a.x, a.y, a.z}, y{b.x, b.y, b.z};
                    const fcd::projection::Vec z{c.x, c.y, c.z}, w{p.x, p.y, p.z};
                    const double vt = fcd::projection::vertexTriangle(w, x, y, z);
                    const double ee = fcd::projection::edgeEdge(x, y, z, w);
#if (defined(__clang__) || defined(__GNUC__)) && !defined(FCD_SIGNED_SCALAR)
                    // Same query, independent targets in the two lanes.
                    const fcd::projection::Vec other{.25, -.125, .375};
                    const fcd::projection::Pair triangles = fcd::projection::vertexTriangle(
                        lanes(w, w), lanes(x, y), lanes(y, z), lanes(z, other));
                    const fcd::projection::Pair segments =
                        fcd::projection::edgeEdge(lanes(x, x), lanes(y, y), lanes(z, w), lanes(w, other));
                    check(triangles[0] == vt &&
                              triangles[1] == fcd::projection::vertexTriangle(w, y, z, other),
                          "triangle lane mismatch");
                    check(segments[0] == ee && segments[1] == fcd::projection::edgeEdge(x, y, w, other),
                          "edge lane mismatch");
#endif
                    check(std::abs(vt - static_cast<double>(reference::triDistSq(a, b, c, p))) < 3.e-7,
                          "triangle projection");
                    check(std::abs(ee - static_cast<double>(reference::edgeDistSq(a, b, c, p))) < 3.e-7,
                          "edge projection");
                }
            }
        }
    }
}

void basics() {
    const float xyz[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, .1f, .1f, .001f, .5f, 0, .001f, .5f, 1, .001f};
    const Index faces[] = {0, 1, 2, 3, 4, 5};
    FcdConfig config{};
    fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, .01f, &config);
    config.max_vt_pairs = 1;
    config.max_ee_pairs = 1;
    Handle handle(fcd_create(xyz, 6, faces, 2, &config), fcd_destroy);
    FcdDetector* det = handle.get();
    check(det && fcd_edge_count(det) == 6, "mesh creation");
    check(fcd_set_signed_transport_reuse(nullptr, 1) != 0, "null reuse handle");
    check(fcd_set_signed_transport_reuse(det, 1) == 0, "enable reuse");
    Index vt = 0, ee = 0;
    fcd_get_pair_capacity(det, &vt, &ee);
    check(vt == 1 && ee == 1, "explicit capacities");
    Index first[2] = {0, 17}, second[2] = {0, 19};
    FcdDetectStats stats{};
    check(fcd_detect(det, xyz, 0.f, first, second, nullptr, nullptr, &stats) == 0, "detect");
    check(first[1] == 17 && second[1] == 19, "write past allocation");
    check(stats.vt_count == 1 && stats.ee_count == 1 && stats.gpu_ms == 0., "clamped counts");
    fcd_get_found_counts(det, &vt, &ee);
    check(vt > 1 && ee > 1, "found counts");
    check(fcd_detect(det, xyz, .0001f, nullptr, nullptr, nullptr, nullptr, &stats) == 0, "radius");
    check(stats.vt_count == 0 && stats.ee_count == 0, "radius override");
    check(fcd_detect(det, xyz, .01f, nullptr, nullptr, nullptr, nullptr, &stats) == 0, "repeat");
    check(stats.vt_count == 1 && stats.ee_count == 1, "independent pose");
    first[0] = 29;
    check(fcd_detect_sized(det, xyz, .01f, first, second, nullptr, nullptr, 0, 0, &stats) == 0, "sized");
    check(first[0] == 29 && !stats.vt_count && !stats.ee_count, "zero output capacity");
    fcd_get_found_counts(det, &vt, &ee);
    check(vt > 1 && ee > 1, "counts before sized clamp");
    stats.vt_count = 71;
    const float invalidRadius = std::numeric_limits<float>::infinity();
    check(fcd_detect(det, xyz, invalidRadius, first, second, nullptr, nullptr, &stats) != 0,
          "invalid query radius");
    Index lastVT = 0, lastEE = 0;
    fcd_get_found_counts(det, &lastVT, &lastEE);
    check(vt == lastVT && ee == lastEE && stats.vt_count == 71 && first[0] == 29,
          "failed query modified previous counts or output");
    fcd_reset(det);
    fcd_get_found_counts(det, &vt, &ee);
    check(vt == 0 && ee == 0, "reset");
    check(fcd_set_signed_transport_reuse(det, 0) == 0, "disable reuse");
    check(fcd_set_signed_transport_reuse(det, 1) == 0, "restart reuse");
    check(fcd_detect(det, xyz, .01f, nullptr, nullptr, nullptr, nullptr, &stats) == 0, "restart");
    check(stats.vt_count == 1 && stats.ee_count == 1, "restart counts");
    const Index bad[] = {0, 1, 6};
    check(!fcd_create(xyz, 6, bad, 1, &config), "invalid index");
    float invalid[18]{};
    invalid[5] = std::numeric_limits<float>::quiet_NaN();
    check(!fcd_create(invalid, 6, faces, 2, &config), "invalid rest pose");
    config.backend = FCD_BACKEND_BVH8;
    check(!fcd_create(xyz, 6, faces, 2, &config), "wrong library must reject unsupported backend");
}

using Labels = std::array<Index, 4>;

struct Results {
    std::vector<Index> owner, target;
    std::vector<Labels> labels;
    explicit Results(Index n) : owner(4ull * n), target(4ull * n), labels(n) {}

    int coverage(const fcd_bench::TieGroup& group) const {
        int filled = 0;
        for (uint64_t key : group.members) {
            const Labels& row = labels[key >> 32];
            filled += std::find(row.begin(), row.end(), static_cast<Index>(key)) != row.end();
        }
        return filled;
    }

    void verify(Index count, const std::vector<fcd_bench::TieGroup>& groups,
                const std::vector<fcd_bench::TieGroup>& critical, Index limit, bool edges) {
        for (Labels& row : labels)
            row.fill(UINT32_MAX);
        check(count <= owner.size(), "unexpected truncation");
        for (Index j = 0; j < count; ++j) {
            const Index i = owner[j], k = target[j];
            check(i < labels.size() && k < limit && (!edges || i < k), "invalid label");
            Labels& row = labels[i];
            check(std::find(row.begin(), row.end(), k) == row.end(), "duplicate");
            Labels::iterator slot = std::find(row.begin(), row.end(), UINT32_MAX);
            check(slot != row.end(), "rank exceeded");
            *slot = k;
        }
        Index expected = 0;
        for (const fcd_bench::TieGroup& group : groups) {
            check(coverage(group) == group.slots, "wrong top-four group");
            expected += static_cast<Index>(group.slots);
        }
        check(expected == count, "unexpected labels");
        for (const fcd_bench::TieGroup& group : critical)
            check(coverage(group) >= group.slots, "missing critical contact");
    }
};

void verify(const Scenario& scene) {
    const Index n = static_cast<Index>(scene.restPos.size() / 3);
    const Index f = static_cast<Index>(scene.faces.size() / 3);
    const fcd::CollisionMesh mesh(scene.restPos.data(), n, scene.faces.data(), f);
    FcdConfig config{};
    fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, scene.queryRadius, &config);
    Handle plan(fcd_create(scene.restPos.data(), n, scene.faces.data(), f, &config), fcd_destroy);
    check(plan != nullptr, "topology failed");
    std::vector<Index> original(mesh.edges.size());
    check(fcd_edge_count(plan.get()) == mesh.edgeCount, "edge count");
    fcd_get_edges(plan.get(), original.data());
    check(original == mesh.edges, "edge order");
    Handle warm(fcd_create(scene.restPos.data(), n, scene.faces.data(), f, &config), fcd_destroy);
    check(warm && fcd_set_signed_transport_reuse(warm.get(), 1) == 0, "prepare reuse");
    Results vertices(n), edges(mesh.edgeCount);
    unsigned long long vt = 0, ee = 0, vtCritical = 0, eeCritical = 0;
    double maxBloat = 0.;
    for (int i = 0; i < scene.steps; ++i) {
        const std::vector<float> x = scene.makeFrame(i);
        FcdDetectStats stats{};
        check(fcd_detect(plan.get(), x.data(), scene.queryRadius, vertices.owner.data(),
                         vertices.target.data(), edges.owner.data(), edges.target.data(), &stats) == 0,
              "detection");
        const fcd_bench::ExactOracleResult oracle =
            fcd_bench::oracle::evaluate(mesh, x, scene.queryRadius, 4);
        vertices.verify(stats.vt_count, oracle.vtTopKGroups, oracle.vtCritGroups, f, false);
        edges.verify(stats.ee_count, oracle.eeTopKGroups, oracle.eeCritGroups, mesh.edgeCount, true);
        check(stats.gpu_ms == 0., "CPU run must not report device time");
        FcdDetectStats reused{};
        check(fcd_detect(warm.get(), x.data(), scene.queryRadius, vertices.owner.data(),
                         vertices.target.data(), edges.owner.data(), edges.target.data(), &reused) == 0,
              "detection with reuse");
        vertices.verify(reused.vt_count, oracle.vtTopKGroups, oracle.vtCritGroups, f, false);
        edges.verify(reused.ee_count, oracle.eeTopKGroups, oracle.eeCritGroups, mesh.edgeCount, true);
        vt += stats.vt_count;
        ee += stats.ee_count;
        vtCritical += oracle.vtCrit.size();
        eeCritical += oracle.eeCrit.size();
        const double emitted = static_cast<double>(stats.vt_count) + static_cast<double>(stats.ee_count);
        const double inRange =
            static_cast<double>(oracle.vtAllCount) + static_cast<double>(oracle.eeAllCount);
        maxBloat = std::max(maxBloat, emitted / std::max(1., inRange));
    }
    check(maxBloat <= 1., "more pairs than admissible contacts");
    std::printf("%s: %d poses, VT %llu, EE %llu, critical VT %llu, critical EE %llu, max bloat %.6f\n",
                scene.name.c_str(), scene.steps, vt, ee, vtCritical, eeCritical, maxBloat);
    std::fflush(stdout);
}

struct CutStrip {
    // Multiplication by a unit modulo 119 scrambles the vertex IDs.
    static Index id(Index x, Index y) { return (19 * (x + 17 * y) + 31) % 119; }

    std::vector<float> operator()(int frame) const {
        std::vector<float> x(119 * 3);
        for (Index y = 0; y < 7; ++y) {
            for (Index i = 0; i < 17; ++i) {
                const Index k = id(i, y) * 3;
                const bool folded = (frame % 2) != 0;
                const Index wave = i % 4 < 2 ? i % 4 : 4 - i % 4;
                x[k] = static_cast<float>(folded ? wave : i) * .017f + static_cast<float>(i * y) * .00002f;
                x[k + 1] = static_cast<float>(y) * .013f + static_cast<float>(i) * .00043f;
                x[k + 2] = folded ? static_cast<float>(i) * .00167f : 0.f;
            }
        }
        return x;
    }
};

// One failed vertex must not hide nearby, entirely finite features in the
// same broad-phase packet. Test both cold and history-reuse paths.
void invalidFramePrimitiveIsolation() {
    Scenario scene{};
    scene.name = "separated triangle pairs";
    scene.steps = 1;
    scene.queryRadius = .0075f;
    constexpr Index triangles = 64;
    constexpr Index vertices = 3 * triangles;
    for (Index face = 0; face < triangles; ++face) {
        const float x = static_cast<float>(face / 2), z = .001f * (face % 2);
        scene.restPos.insert(scene.restPos.end(), {x, 0, z, x + .01f, 0, z, x, .01f, z});
        scene.faces.insert(scene.faces.end(), {3 * face, 3 * face + 1, 3 * face + 2});
    }
    scene.makeFrame = [&scene](int) { return scene.restPos; };
    verify(scene); // The finite baseline also matches the unchanged oracle.
    using Contact = std::pair<Index, Index>;
    using ContactSet = std::set<Contact>;
    FcdConfig config{};
    fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, scene.queryRadius, &config);
    for (bool reuse : {false, true}) {
        Handle plan(fcd_create(scene.restPos.data(), vertices, scene.faces.data(), triangles, &config), fcd_destroy);
        check(plan != nullptr, "invalid-frame fixture build");
        check(fcd_set_signed_transport_reuse(plan.get(), reuse) == 0, "invalid-frame reuse");
        const Index ne = fcd_edge_count(plan.get());
        std::vector<Index> endpoints(2 * ne), vv(4 * vertices), vf(4 * vertices), ea(4 * ne), eb(4 * ne);
        fcd_get_edges(plan.get(), endpoints.data());
        auto frame = scene.restPos;
        auto detect = [&]() {
            FcdDetectStats stats{};
            check(fcd_detect(plan.get(), frame.data(), 0.f, vv.data(), vf.data(), ea.data(), eb.data(), &stats) == 0,
                  "invalid frame must return successfully");
            ContactSet vt, ee;
            for (Index j = 0; j < stats.vt_count; ++j) {
                check(vv[j] < vertices && vf[j] < triangles && vt.emplace(vv[j], vf[j]).second,
                      "invalid or duplicate vertex/face label");
            }
            for (Index j = 0; j < stats.ee_count; ++j) {
                check(ea[j] < eb[j] && eb[j] < ne && ee.emplace(ea[j], eb[j]).second,
                      "invalid or duplicate edge label");
            }
            return std::make_pair(vt, ee);
        };
        const auto baseline = detect();
        check(baseline.first.size() == vertices && !baseline.second.empty(), "invalid-frame baseline contact count");
        // Hit the first primitive of a non-first leaf plus nearby and boundary
        // labels. Exercise all components, both signs of infinity and NaN.
        for (Index bad : {0u, 47u, 48u, 49u, 95u, 96u, 143u, 144u, 191u}) {
            for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity()}) {
                for (Index axis = 0; axis < 3; ++axis) {
                    frame[3 * bad + axis] = invalid;
                    auto expected = baseline;
                    for (auto i = expected.first.begin(); i != expected.first.end();) {
                        if (i->first == bad || i->second == bad / 3)
                            i = expected.first.erase(i);
                        else
                            ++i;
                    }
                    auto damaged = [&](Index edge) {
                        return endpoints[2 * edge] == bad || endpoints[2 * edge + 1] == bad;
                    };
                    for (auto i = expected.second.begin(); i != expected.second.end();) {
                        if (damaged(i->first) || damaged(i->second))
                            i = expected.second.erase(i);
                        else
                            ++i;
                    }
                    const auto actual = detect();
                    check(actual.first == expected.first, "nonfinite vertex must not hide unrelated VT contacts");
                    check(actual.second == expected.second, "nonfinite vertex must not hide unrelated EE contacts");
                    check(detect() == expected, "repeated invalid-frame isolation");
                    frame[3 * bad + axis] = scene.restPos[3 * bad + axis];
                    check(detect() == baseline, "valid frame must recover exactly");
                }
            }
        }
    }
}

void irregular() {
    Scenario s{};
    s.name = "permuted cut strip";
    s.steps = 4;
    s.makeFrame = CutStrip{};
    s.restPos = s.makeFrame(0);
    for (Index y = 0; y < 6; ++y) {
        for (Index i = 0; i < 16; ++i) {
            if ((i == 8 && y >= 2) || (i == 5 && y == 2))
                continue;
            const Index a = CutStrip::id(i, y), b = CutStrip::id(i + 1, y);
            const Index c = CutStrip::id(i, y + 1), d = CutStrip::id(i + 1, y + 1);
            if ((i + y) % 2)
                s.faces.insert(s.faces.end(), {a, b, c, c, b, d});
            else
                s.faces.insert(s.faces.end(), {a, b, d, a, d, c});
        }
    }
    std::reverse(s.faces.begin(), s.faces.end());
    verify(s);
}

void fan() {
    // The probe is adjacent to the hub through a spoke past the first eight.
    std::vector<float> x{0, 0, 0};
    std::vector<Index> faces;
    for (Index j = 0; j < 256; ++j) {
        const float v = .00004f * static_cast<float>(j);
        const Index k = static_cast<Index>(x.size() / 3);
        x.insert(x.end(), {v, .009f, 0, v + .00001f, .009f, .00004f});
        faces.insert(faces.end(), {0, k, k + 1});
    }
    const Index first = static_cast<Index>(x.size() / 3);
    x.insert(x.end(), {0, 0, .004f, .001f, 0, .004f, 0, .001f, .004f, -.01f, 0, .005f});
    faces.insert(faces.end(), {0, first, first + 3, first, first + 1, first + 2});
    const Index n = static_cast<Index>(x.size() / 3);
    FcdConfig config{};
    fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, .0075f, &config);
    Handle det(fcd_create(x.data(), n, faces.data(), static_cast<Index>(faces.size() / 3), &config),
               fcd_destroy);
    check(det != nullptr, "fan build");
    check(fcd_set_signed_transport_reuse(det.get(), 1) == 0, "fan reuse");
    Results vt(n);
    for (float z : {.004f, .001f, .004f}) {
        for (Index i = first; i < first + 3; ++i)
            x[3 * i + 2] = z;
        FcdDetectStats stats{};
        check(fcd_detect(det.get(), x.data(), 0, vt.owner.data(), vt.target.data(), nullptr, nullptr,
                         &stats) == 0,
              "fan detection");
        bool found = false;
        for (Index j = 0; j < stats.vt_count; ++j) {
            if (vt.owner[j] == 0 && vt.target[j] == 257)
                found = true;
        }
        check(found == (z < .0024f), "full one-ring crease");
    }
}
void fixturesAndSeeds() {
    using namespace fcd_signed_fixtures;
    auto fixtures = buildCoreFixtures();
    for (const Fixture& fx : fixtures) {
        const Index nv = static_cast<Index>(fx.restPos.size() / 3);
        const Index nt = static_cast<Index>(fx.faces.size() / 3);
        fcd::CollisionMesh mesh =
            nt > 0 ? fcd::CollisionMesh(fx.restPos.data(), nv, fx.faces.data(), nt)
                   : fcd::CollisionMesh{};
        if (nt == 0) {
            mesh.restPositions = fx.restPos;
            mesh.vertexCount = nv;
            mesh.faceCount = 0;
            mesh.edges = fx.edges;
            mesh.edgeCount = static_cast<Index>(fx.edges.size() / 2);
            mesh.compIds.assign(nv, 0);
        }
        const Index ne = mesh.edgeCount;
        std::vector<int> filters = fx.bodyIds.empty() ? std::vector<int>{0} : std::vector<int>{0, 1, 2};
        for (int bf : filters) {
            for (Index k : {4U, 8U}) {
                fcd::SignedTransport cold(mesh, k, fx.bodyIds.empty() ? nullptr : fx.bodyIds.data(), bf);
                fcd::SignedTransport warm(mesh, k, fx.bodyIds.empty() ? nullptr : fx.bodyIds.data(), bf);
                check(warm.setReuse(true), "enable reuse");
                std::vector<Index> vtV(nv * k), vtF(nv * k), ee0(ne * k), ee1(ne * k);
                for (std::size_t p = 0; p < fx.poses.size(); ++p) {
                    const auto& pose = fx.poses[p];
                    const float r = p < fx.poseRadii.size() ? fx.poseRadii[p] : fx.radius;
                    const OracleResult oracle = evaluateExhaustive(pose, mesh.faces, mesh.edges, r, k,
                                                                   fx.bodyIds, bf);
                    // 1. Cold standalone
                    fcd::SignedPairs vtP{vtV.data(), vtF.data(), static_cast<Index>(vtV.size()), 0};
                    fcd::SignedPairs eeP{ee0.data(), ee1.data(), static_cast<Index>(ee0.size()), 0};
                    check(cold.detect(pose.data(), r, vtP, eeP), "cold detect");
                    verifyChannel(vtV, vtF, vtP.count, oracle.vt, oracle.vtAll, nt, false, true, 1e-12, 1e-5,
                                  fx.name + " cold VT K=" + std::to_string(k));
                    verifyChannel(ee0, ee1, eeP.count, oracle.ee, oracle.eeAll, ne, true, true, 1e-12, 1e-5,
                                  fx.name + " cold EE K=" + std::to_string(k));
                    // 2. Reuse standalone
                    vtP.count = 0;
                    eeP.count = 0;
                    check(warm.detect(pose.data(), r, vtP, eeP), "warm detect");
                    verifyChannel(vtV, vtF, vtP.count, oracle.vt, oracle.vtAll, nt, false, true, 1e-12, 1e-5,
                                  fx.name + " warm VT K=" + std::to_string(k));
                    verifyChannel(ee0, ee1, eeP.count, oracle.ee, oracle.eeAll, ne, true, true, 1e-12, 1e-5,
                                  fx.name + " warm EE K=" + std::to_string(k));
                    // 3. Adversarial seeds: duplicates, invalid IDs, incident/self, farthest targets
                    std::vector<Index> badVtSeeds(nv * k, FCD_INVALID_ID);
                    std::vector<Index> badEeSeeds(ne * k, FCD_INVALID_ID);
                    for (Index v = 0; v < nv; ++v) {
                        for (Index s = 0; s < k; ++s) {
                            if (s == 0 && nt > 0)
                                badVtSeeds[v * k + s] = nt - 1; // farthest / misleading
                            else if (s == 1 && nt > 0)
                                badVtSeeds[v * k + s] = nt - 1; // duplicate!
                            else if (s == 2)
                                badVtSeeds[v * k + s] = nt + 99; // out of range!
                            else if (s == 3 && nt > 0)
                                badVtSeeds[v * k + s] = 0; // possibly incident!
                        }
                    }
                    for (Index e = 0; e < ne; ++e) {
                        for (Index s = 0; s < k; ++s) {
                            if (s == 0 && ne > 0)
                                badEeSeeds[e * k + s] = ne - 1;
                            else if (s == 1 && ne > 0)
                                badEeSeeds[e * k + s] = ne - 1; // duplicate!
                            else if (s == 2)
                                badEeSeeds[e * k + s] = 0; // e1 <= e0 violation!
                            else if (s == 3)
                                badEeSeeds[e * k + s] = ne + 77; // out of range!
                        }
                    }
                    vtP.count = 0;
                    eeP.count = 0;
                    check(cold.detectWithSeeds(pose.data(), r, vtP, eeP, badVtSeeds.data(), k,
                                               badEeSeeds.data(), k),
                          "seeded detect");
                    verifyChannel(vtV, vtF, vtP.count, oracle.vt, oracle.vtAll, nt, false, true, 1e-12, 1e-5,
                                  fx.name + " adversarial-seeds VT K=" + std::to_string(k));
                    verifyChannel(ee0, ee1, eeP.count, oracle.ee, oracle.eeAll, ne, true, true, 1e-12, 1e-5,
                                  fx.name + " adversarial-seeds EE K=" + std::to_string(k));
                }
            }
        }
    }

    // C API K=8 capacity & unsupported K rejection check.
    const Fixture fx8 = makeStackedSheets("c_api_k8", {0.001f, 0.002f, 0.003f, 0.004f, 0.005f, 0.006f, 0.007f, 0.008f}, 0.01f);
    const Index nv = static_cast<Index>(fx8.restPos.size() / 3);
    const Index nt = static_cast<Index>(fx8.faces.size() / 3);
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_SIGNED_TRANSPORT, 0.01f, &cfg);
    Handle det(fcd_create(fx8.restPos.data(), nv, fx8.faces.data(), nt, &cfg), fcd_destroy);
    check(det != nullptr, "c_api_k8 create");
    check(fcd_set_top_k(det.get(), 6) != 0, "reject unsupported K=6");
    check(fcd_set_st_signed_discovery(det.get(), 1) != 0, "CPU library rejects ST discovery");
    check(fcd_set_top_k(det.get(), 8) == 0, "set K=8");
    Index capVt = 0, capEe = 0;
    fcd_get_pair_capacity(det.get(), &capVt, &capEe);
    check(capVt == nv * 8 && capEe == fcd_edge_count(det.get()) * 8, "K=8 auto capacity");
    std::vector<Index> v(capVt), f(capVt), e0(capEe), e1(capEe);
    FcdDetectStats stats{};
    check(fcd_detect(det.get(), fx8.restPos.data(), 0.01f, v.data(), f.data(), e0.data(), e1.data(), &stats) == 0,
          "c_api_k8 detect");
    // Vertex 0 must have all 8 sheets.
    Index v0Hits = 0;
    for (Index i = 0; i < stats.vt_count; ++i)
        if (v[i] == 0)
            ++v0Hits;
    check(v0Hits == 8, "vertex 0 has 8 hits at K=8");
}

} // namespace

int main(int argc, char** argv) {
    try {
        projections();
        basics();
        irregular();
        fan();
        fixturesAndSeeds();
        invalidFramePrimitiveIsolation();
        if (argc == 2 && std::strcmp(argv[1], "--suite") == 0) {
            for (const Scenario& scene : makeScenarios())
                verify(scene);
        } else if (argc != 1)
            throw std::runtime_error("expected --suite");
        std::puts("Signed Transport passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Signed Transport failed: %s\n", error.what());
        return 1;
    }
}
