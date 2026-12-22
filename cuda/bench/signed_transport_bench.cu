// Current-pose Top-8 measurements for CUDA Signed Transport (issue #280).
//
// The Suite v3 scoreboard checks Top-4 on a few poses over a 3-step window. This bench replays the
// same trajectories (bench/scenes.hpp) and compares every pose with the exhaustive current-pose
// Top-8. It writes one JSON object per line:
//
//   accuracy  missed / extra / invalid / duplicate pairs over all poses, VT and EE separately
//   streak    for how many consecutive steps a reference pair stays missed
//   refresh   which steps ran spatial discovery, read from the detector's motion-guard state
//   recovery  missed pairs on each step after a sudden motion, with the new pose held still
//   timing    per-step GPU time (CUDA events), p50 and p95 over steps 5..end
//   setup     creation time, first-step time and the device memory the detector holds
//
// That state is private to the engine, so this file includes the engine source instead of
// linking the library. Kernels, defaults, Suite scenes and the frozen oracle are unchanged.
//
// Build and run: scripts/run_signed_transport_bench.sh (needs FCD_ST_KNN_SLOTS=8, set there).

#include "../src/fast_collision_engine.cu"

#include "../../bench/scenes.hpp"
#include "../../tests/signed_transport_fixtures.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if FCD_ST_KNN_SLOTS != 8
#error "build with -DFCD_ST_KNN_SLOTS=8"
#endif
#ifdef FCD_EE_BOTH_SIDES
#error "the reference keeps one owner per edge pair: build without FCD_CUDA_NEDO"
#endif

// The linker routes every cudaMalloc / cudaFree here (-Xlinker --wrap), so the memory column is the
// sum of the bytes requested, not a rounded difference in free memory.
static std::unordered_map<void*, size_t> gLive;
static size_t gBytes = 0;
extern "C" cudaError_t __real_cudaMalloc(void** ptr, size_t size);
extern "C" cudaError_t __real_cudaFree(void* ptr);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, size_t size) {
    const cudaError_t err = __real_cudaMalloc(ptr, size);
    if (err == cudaSuccess && *ptr) {
        gLive[*ptr] = size;
        gBytes += size;
    }
    return err;
}
extern "C" cudaError_t __wrap_cudaFree(void* ptr) {
    auto it = gLive.find(ptr);
    if (it != gLive.end()) {
        gBytes -= it->second;
        gLive.erase(it);
    }
    return __real_cudaFree(ptr);
}

namespace {

using Index = uint32_t;
using fcd_signed_fixtures::Contact;
using fcd_signed_fixtures::readVec;
constexpr Index kTop = 8;
constexpr int kHold = 12;       // steps the new pose is held after a sudden motion
constexpr int kPhases = 6;      // one per refresh phase of the longest stride
constexpr double kRel = 1e-4;   // relative d^2 band treated as an FP32 rounding tie

void require(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "ERROR: %s\n", what);
    std::exit(3);
}

struct Mode {
    const char* name;
    FcdBackend backend;
    Index stride;
    bool fast;
    bool reuse;
    int discovery;
};
const Mode kModes[] = {
    {"bvh8 (exact, s=1)", FCD_BACKEND_BVH8, 1, false, false, 0},
    {"signed (cold)", FCD_BACKEND_SIGNED_TRANSPORT, 1, false, false, 0},
    {"signed (reuse)", FCD_BACKEND_SIGNED_TRANSPORT, 1, false, true, 0},
    {"st-knn (signed exact)", FCD_BACKEND_ST_KNN, 1, false, false, 2},
    {"st-knn (signed s=2)", FCD_BACKEND_ST_KNN, 2, false, false, 1},
    {"st-knn (signed fast s=6)", FCD_BACKEND_ST_KNN, 6, true, false, 1},
    {"st-knn (hash s=2)", FCD_BACKEND_ST_KNN, 2, false, false, 0},
    {"st-knn (fast, s=6)", FCD_BACKEND_ST_KNN, 6, true, false, 0},
};

// ---- Exhaustive reference -------------------------------------------------------------------
// Same rules and double-precision distances as evaluateExhaustive in the shared fixtures. A uniform
// grid only skips primitives whose boxes are farther apart than the radius, and owners run in
// parallel. --check-reference compares the two on every pose of the smallest scene.
struct Reference {
    std::vector<std::vector<Contact>> all[2]; // per owner, sorted by (distance, id)
    std::vector<std::vector<Index>> ring;     // vertices one edge away
    bool near(Index u, Index v) const { return std::find(ring[u].begin(), ring[u].end(), v) != ring[u].end(); }
    // Whether some vertex of the owner is one edge away from some vertex of the target.
    bool local(const fcd::CollisionMesh& mesh, bool edge, Index o, Index t) const {
        const Index own[2] = {edge ? mesh.edges[2 * o] : o, edge ? mesh.edges[2 * o + 1] : o};
        const Index* tgt = edge ? &mesh.edges[2 * t] : &mesh.faces[3 * t];
        for (Index u : own)
            for (int k = 0; k < (edge ? 2 : 3); ++k)
                if (near(u, tgt[k])) return true;
        return false;
    }
};

class Grid {
  public:
    Grid(const std::vector<float>& xyz, const std::vector<Index>& items, int arity, float radius)
        : arity_(arity), items_(items), xyz_(xyz) {
        const Index n = Index(items.size() / arity);
        double extent = 0;
        for (Index i = 0; i < n; ++i) {
            float lo[3], hi[3];
            box(i, lo, hi);
            for (int c = 0; c < 3; ++c) extent = std::max(extent, double(hi[c]) - lo[c]);
        }
        // Capped so a mesh with a few long edges does not collapse into one cell.
        cell_ = std::max(double(radius) * 1.01, std::min(extent, 4.0 * radius));
        for (Index i = 0; i < n; ++i) {
            float lo[3], hi[3];
            box(i, lo, hi);
            visit(lo, hi, 0.f, [&](uint64_t key) { cells_[key].push_back(i); });
        }
    }
    void box(Index i, float* lo, float* hi) const {
        for (int c = 0; c < 3; ++c) {
            lo[c] = INFINITY;
            hi[c] = -INFINITY;
            for (int k = 0; k < arity_; ++k) {
                const float x = xyz_[3 * items_[arity_ * i + k] + c];
                lo[c] = std::min(lo[c], x);
                hi[c] = std::max(hi[c], x);
            }
        }
    }
    void query(const float* lo, const float* hi, float pad, std::vector<Index>& out) const {
        out.clear();
        visit(lo, hi, pad, [&](uint64_t key) {
            auto it = cells_.find(key);
            if (it != cells_.end()) out.insert(out.end(), it->second.begin(), it->second.end());
        });
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

  private:
    template <class F> void visit(const float* lo, const float* hi, float pad, F&& f) const {
        int64_t a[3], b[3];
        for (int c = 0; c < 3; ++c) {
            a[c] = int64_t(std::floor((double(lo[c]) - pad) / cell_)) + (1 << 20);
            b[c] = int64_t(std::floor((double(hi[c]) + pad) / cell_)) + (1 << 20);
        }
        for (int64_t z = a[2]; z <= b[2]; ++z)
            for (int64_t y = a[1]; y <= b[1]; ++y)
                for (int64_t x = a[0]; x <= b[0]; ++x) f(uint64_t(x) | uint64_t(y) << 21 | uint64_t(z) << 42);
    }
    int arity_;
    const std::vector<Index>& items_;
    const std::vector<float>& xyz_;
    double cell_ = 1;
    std::unordered_map<uint64_t, std::vector<Index>> cells_;
};

template <class F> void parallelFor(Index n, int threads, F&& body) {
    std::atomic<Index> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            std::vector<Index> scratch;
            for (Index first; (first = next.fetch_add(256)) < n;)
                for (Index i = first; i < std::min(n, first + 256); ++i) body(i, scratch);
        });
    for (auto& t : pool) t.join();
}

Reference makeReference(const fcd::CollisionMesh& mesh, const std::vector<float>& xyz, float radius, int threads) {
    const Index nv = mesh.vertexCount, ne = mesh.edgeCount;
    const auto &faces = mesh.faces, &edges = mesh.edges;
    Reference ref;
    auto& ring = ref.ring;
    ring.resize(nv);
    for (Index e = 0; e < ne; ++e) {
        ring[edges[2 * e]].push_back(edges[2 * e + 1]);
        ring[edges[2 * e + 1]].push_back(edges[2 * e]);
    }
    auto near = [&](Index u, Index v) { return ref.near(u, v); };
    auto order = [](const Contact& a, const Contact& b) {
        return a.dist2 != b.dist2 ? a.dist2 < b.dist2 : a.target < b.target;
    };
    const float r2 = radius * radius, pad = radius * 1.001f;
    ref.all[0].resize(nv);
    ref.all[1].resize(ne);
    const Grid faceGrid(xyz, faces, 3, radius), edgeGrid(xyz, edges, 2, radius);
    parallelFor(nv, threads, [&](Index v, std::vector<Index>& hits) {
        faceGrid.query(&xyz[3 * v], &xyz[3 * v], pad, hits);
        auto& row = ref.all[0][v];
        for (Index f : hits) {
            const Index a = faces[3 * f], b = faces[3 * f + 1], c = faces[3 * f + 2];
            if (a == v || b == v || c == v) continue;
            const float d2 = float(fcd::projection::vertexTriangle(readVec(xyz.data(), v), readVec(xyz.data(), a),
                                                                   readVec(xyz.data(), b), readVec(xyz.data(), c)));
            if (!(d2 < r2)) continue;
            if (!(d2 < FCD_LOCAL_CREASE_R2) && (near(v, a) || near(v, b) || near(v, c))) continue;
            row.push_back(Contact{v, f, d2});
        }
        std::sort(row.begin(), row.end(), order);
    });
    parallelFor(ne, threads, [&](Index e, std::vector<Index>& hits) {
        const Index a = edges[2 * e], b = edges[2 * e + 1];
        float lo[3], hi[3];
        edgeGrid.box(e, lo, hi);
        edgeGrid.query(lo, hi, pad, hits);
        auto& row = ref.all[1][e];
        for (Index o : hits) {
            if (o <= e) continue;
            const Index c = edges[2 * o], d = edges[2 * o + 1];
            if (a == c || a == d || b == c || b == d) continue;
            const float d2 = float(fcd::projection::edgeEdge(readVec(xyz.data(), a), readVec(xyz.data(), b),
                                                             readVec(xyz.data(), c), readVec(xyz.data(), d)));
            if (!(d2 < r2)) continue;
            if (!(d2 < FCD_LOCAL_CREASE_R2) && (near(a, c) || near(a, d) || near(b, c) || near(b, d))) continue;
            row.push_back(Contact{e, o, d2});
        }
        std::sort(row.begin(), row.end(), order);
    });
    return ref;
}

// ---- Comparison -----------------------------------------------------------------------------
struct Tally {
    long expected = 0, missed = 0, critical = 0, criticalMissed = 0, tied = 0, extra = 0, invalid = 0, dup = 0;
};

// Missed reference pairs go to `lost` when given. A pair inside the rounding band of the radius counts as
// tied, and so does one level with the owner's farthest returned pair when all 8 returned pairs are valid.
// Pairs in the one-ring count only below the crease limit, so they are also tied in the band just under it.
void compare(const std::vector<Index>& own, const std::vector<Index>& tgt, Index count,
             const Reference& ref, const fcd::CollisionMesh& mesh, bool edge, float radius, Tally& t,
             std::vector<uint64_t>* lost) {
    const auto& all = ref.all[edge];
    const Index limit = edge ? mesh.edgeCount : mesh.faceCount;
    const double r2 = double(radius) * radius;
    std::vector<Index> found(all.size() * kTop, FCD_INVALID_ID);
    std::vector<Index> used(all.size(), 0);
    for (Index i = 0; i < count; ++i) {
        const Index o = own[i], x = tgt[i];
        if (o >= all.size() || x >= limit || (edge && o >= x)) { ++t.invalid; continue; }
        Index* row = &found[o * kTop];
        if (std::find(row, row + used[o], x) != row + used[o]) { ++t.dup; continue; }
        if (used[o] == kTop) { ++t.invalid; continue; }
        row[used[o]++] = x;
    }
    for (std::size_t o = 0; o < all.size(); ++o) {
        const Index *row = &found[o * kTop], *end = row + used[o];
        double worst = 0;
        bool valid = true;
        for (const Index* x = row; x != end; ++x) {
            auto it = std::find_if(all[o].begin(), all[o].end(), [&](const Contact& c) { return c.target == *x; });
            if (it != all[o].end()) worst = std::max(worst, it->dist2);
            else { ++t.extra; valid = false; }
        }
        const std::size_t keep = std::min<std::size_t>(kTop, all[o].size());
        for (std::size_t i = 0; i < keep; ++i) {
            const Contact& c = all[o][i];
            const bool critical = c.dist2 < 0.25 * r2;
            ++t.expected;
            t.critical += critical;
            if (std::find(row, end, c.target) != end) continue;
            const bool level = valid && end - row == kTop && c.dist2 >= worst * (1 - kRel) - 1e-12;
            const bool crease = c.dist2 < FCD_LOCAL_CREASE_R2 && c.dist2 > FCD_LOCAL_CREASE_R2 * (1 - kRel) &&
                                ref.local(mesh, edge, Index(o), c.target);
            if (level || crease || c.dist2 > r2 * (1 - kRel)) { ++t.tied; continue; }
            ++t.missed;
            t.criticalMissed += critical;
            if (lost) lost->push_back(uint64_t(o) << 32 | c.target);
        }
    }
}

// ---- Detector -------------------------------------------------------------------------------
struct Detector {
    FcdDetector* det = nullptr;
    Index maxVt = 0, maxEe = 0;
    std::vector<Index> a, b, e0, e1;
    FcdDetectStats stats{};

    Detector(const Mode& m, const Scenario& sc) {
        FcdConfig cfg{};
        fcd_default_config(m.backend, sc.queryRadius, &cfg);
        cfg.hash_stride = m.stride;
        cfg.bvh_stride = 1;
        det = fcd_create(sc.restPos.data(), Index(sc.restPos.size() / 3), sc.faces.data(), Index(sc.faces.size() / 3), &cfg);
        require(det, "fcd_create failed");
        if (m.backend == FCD_BACKEND_BVH8) require(FCD_BVH_TOP_K == 8, "bvh8 is not built with K=8");
        else require(fcd_set_top_k(det, 8) == 0, "K=8 is not supported by this build");
        if (m.fast) fcd_set_fast_budget(det, 1);
        if (m.reuse) require(fcd_set_signed_transport_reuse(det, 1) == 0, "reuse failed");
        if (m.discovery) require(fcd_set_st_signed_discovery(det, m.discovery) == 0, "signed discovery failed");
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
    }
    ~Detector() { fcd_destroy(det); }
    Detector(const Detector&) = delete;

    void step(const std::vector<float>& xyz, float radius) {
        a.resize(maxVt); b.resize(maxVt); e0.resize(maxEe); e1.resize(maxEe);
        require(fcd_detect(det, xyz.data(), radius, a.data(), b.data(), e0.data(), e1.data(), &stats) == 0, "detect failed");
        Index vt = 0, ee = 0;
        fcd_get_found_counts(det, &vt, &ee);
        require(vt <= maxVt && ee <= maxEe, "pair capacity exceeded");
    }
    void score(const Reference& ref, const fcd::CollisionMesh& mesh, float radius, Tally* t, std::vector<uint64_t>* lost) {
        compare(a, b, stats.vt_count, ref, mesh, false, radius, t[0], lost ? lost : nullptr);
        compare(e0, e1, stats.ee_count, ref, mesh, true, radius, t[1], lost ? lost + 1 : nullptr);
    }
    std::vector<float4> guardPositions() const {
        std::vector<float4> p(det->engine->mesh.vertexCount);
        require(cudaMemcpy(p.data(), det->engine->d_stPrevPos4, p.size() * sizeof(float4), cudaMemcpyDeviceToHost) == cudaSuccess,
                "guard state read failed");
        return p;
    }
    // Runs one step. Returns 's' on a scheduled refresh, 'm' when the motion guard fired, '.' on a quiet step.
    // A refresh stores the pose it ran on, and the guard fires only if some vertex has left the stored
    // pose, so on an unscheduled step the stored positions change exactly when it fires. The engine's flag
    // says the same under hash discovery. Under signed discovery it is cleared within the step.
    char observedStep(const std::vector<float>& xyz, float radius, const Mode& m) {
        const auto before = guardPositions();
        step(xyz, radius);
        const auto after = guardPositions();
        auto& e = *det->engine;
        const Index done = e.stDetectCount - 1u;
        if (done % m.stride == 0u) return 's';
        const bool fired = std::memcmp(before.data(), after.data(), before.size() * sizeof(float4)) != 0;
        if (m.discovery == 0) {
            Index flags[6] = {};
            require(cudaMemcpy(flags, e.d_stDoHashFlag, sizeof flags, cudaMemcpyDeviceToHost) == cudaSuccess, "flag read failed");
            require(fired == (flags[done & 1u] != 0u), "motion guard: flag and stored positions disagree");
        }
        return fired ? 'm' : '.';
    }
};

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double at = q * double(v.size() - 1);
    const std::size_t i = std::size_t(at);
    return i + 1 < v.size() ? v[i] + (at - double(i)) * (v[i + 1] - v[i]) : v[i];
}

double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

FILE* gOut = nullptr;
const char* kChannel[2] = {"VT", "EE"};

void head(const char* kind, const Scenario& sc, const Mode& m) {
    std::fprintf(gOut, "{\"kind\":\"%s\",\"scene\":\"%s\",\"mode\":\"%s\"", kind, sc.name.c_str(), m.name);
}
template <class T> void list(const char* key, const std::vector<T>& v, const char* fmt) {
    std::fprintf(gOut, ",\"%s\":[", key);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) std::fputc(',', gOut);
        std::fprintf(gOut, fmt, v[i]);
    }
    std::fputc(']', gOut);
}

// ---- Measurements ---------------------------------------------------------------------------
std::string discoveryPattern(const Mode& m, const Scenario& sc, const std::vector<std::vector<float>>& frames) {
    std::string pattern;
    Detector d(m, sc);
    for (const auto& f : frames) pattern += d.observedStep(f, sc.queryRadius, m);
    return pattern;
}

void accuracy(const Mode& m, const Scenario& sc, const fcd::CollisionMesh& mesh,
              const std::vector<std::vector<float>>& frames, const std::vector<Reference>& refs) {
    Detector d(m, sc);
    Tally t[2];
    std::vector<long> ended[2], open[2];
    std::unordered_map<uint64_t, int> run[2];
    for (std::size_t s = 0; s < frames.size(); ++s) {
        std::vector<uint64_t> lost[2];
        d.step(frames[s], sc.queryRadius);
        d.score(refs[s], mesh, sc.queryRadius, t, lost);
        for (int c = 0; c < 2; ++c) {
            ended[c].resize(frames.size() + 1);
            open[c].resize(frames.size() + 1);
            std::unordered_map<uint64_t, int> next;
            for (uint64_t key : lost[c]) {
                auto it = run[c].find(key);
                next[key] = it == run[c].end() ? 1 : it->second + 1;
            }
            for (auto& [key, len] : run[c])
                if (!next.count(key)) ++ended[c][len];
            run[c].swap(next);
        }
    }
    for (int c = 0; c < 2; ++c) {
        for (auto& [key, len] : run[c]) ++open[c][len];
        head("accuracy", sc, m);
        std::fprintf(gOut,
                     ",\"channel\":\"%s\",\"poses\":%zu,\"expected\":%ld,\"missed\":%ld,\"critical\":%ld,"
                     "\"critical_missed\":%ld,\"tied\":%ld,\"extra\":%ld,\"invalid\":%ld,\"duplicate\":%ld}\n",
                     kChannel[c], frames.size(), t[c].expected, t[c].missed, t[c].critical, t[c].criticalMissed,
                     t[c].tied, t[c].extra, t[c].invalid, t[c].dup);
        head("streak", sc, m);
        std::fprintf(gOut, ",\"channel\":\"%s\"", kChannel[c]);
        list("ended", ended[c], "%ld");
        list("open_at_end", open[c], "%ld");
        std::fputs("}\n", gOut);
    }
}

// jump:  play the first 10 to 15 frames, then switch to the last frame. The motion guard sees it.
// shift: hold the last frame, then move every vertex by 0.45 radius in a random direction. The guard
//        compares with 0.5 radius, so only a scheduled refresh or propagation can recover.
void recovery(const Mode& m, const Scenario& sc, const fcd::CollisionMesh& mesh,
              const std::vector<std::vector<float>>& frames, const Reference& last,
              const std::vector<float>& shifted, const Reference& shiftedRef) {
    for (int shift = 0; shift < 2; ++shift)
        for (int phase = 0; phase < kPhases; ++phase) {
            Detector d(m, sc);
            if (shift)
                for (int i = 0; i < kHold + phase; ++i) d.step(frames.back(), sc.queryRadius);
            else
                for (int i = 0; i < 10 + phase; ++i) d.step(frames[i], sc.queryRadius);
            std::vector<long> missed[2];
            std::string pattern;
            long expected[2] = {};
            for (int i = 0; i < kHold; ++i) {
                Tally t[2];
                const auto& pose = shift ? shifted : frames.back();
                if (m.backend == FCD_BACKEND_ST_KNN && m.discovery != 2) pattern += d.observedStep(pose, sc.queryRadius, m);
                else d.step(pose, sc.queryRadius);
                d.score(shift ? shiftedRef : last, mesh, sc.queryRadius, t, nullptr);
                for (int c = 0; c < 2; ++c) {
                    missed[c].push_back(t[c].missed);
                    expected[c] = t[c].expected;
                }
            }
            for (int c = 0; c < 2; ++c) {
                head("recovery", sc, m);
                std::fprintf(gOut, ",\"event\":\"%s\",\"phase\":%d,\"channel\":\"%s\",\"expected\":%ld,\"steps\":\"%s\"",
                             shift ? "shift" : "jump", phase, kChannel[c], expected[c], pattern.c_str());
                list("missed", missed[c], "%ld");
                std::fputs("}\n", gOut);
            }
        }
}

struct Stream {
    std::vector<float*> frames;
    Index *vtV = nullptr, *vtF = nullptr, *ee0 = nullptr, *ee1 = nullptr, *counts = nullptr;
    cudaStream_t stream = nullptr;
    Index maxVt, maxEe;
    Stream(const std::vector<std::vector<float>>& host, Index vt, Index ee) : maxVt(vt), maxEe(ee) {
        for (const auto& f : host) {
            float* p = nullptr;
            require(cudaMalloc(&p, f.size() * sizeof(float)) == cudaSuccess, "out of device memory");
            cudaMemcpy(p, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice);
            frames.push_back(p);
        }
        for (auto [p, n] : {std::pair{&vtV, vt}, {&vtF, vt}, {&ee0, ee}, {&ee1, ee}, {&counts, 2u}})
            require(cudaMalloc(p, n * sizeof(Index)) == cudaSuccess, "out of device memory");
        require(cudaStreamCreate(&stream) == cudaSuccess, "stream failed");
    }
    ~Stream() {
        for (float* p : frames) cudaFree(p);
        for (Index* p : {vtV, vtF, ee0, ee1, counts}) cudaFree(p);
        cudaStreamDestroy(stream);
    }
    void encode(FcdDetector* det, std::size_t s, float radius) {
        require(fcd_cuda_encode_detect(det, frames[s], radius, vtV, vtF, ee0, ee1, counts, maxVt, maxEe, stream) >= 0,
                "encode failed");
    }
};

void timing(const Mode& m, const Scenario& sc, const std::vector<std::vector<float>>& frames,
            const std::string& pattern, int reps) {
    std::vector<double> create, first;
    size_t bytes = 0;
    for (int i = 0; i < 4; ++i) {
        const size_t before = gBytes;
        cudaDeviceSynchronize();
        const double t0 = now();
        Detector d(m, sc);
        cudaDeviceSynchronize();
        const double t1 = now();
        const size_t own = gBytes - before;
        Stream io({frames[0]}, d.maxVt, d.maxEe);
        const size_t caller = gBytes - before - own;
        const double t2 = now();
        io.encode(d.det, 0, sc.queryRadius);
        cudaStreamSynchronize(io.stream);
        const double t3 = now();
        bytes = gBytes - before - caller;
        if (i) { create.push_back(t1 - t0); first.push_back(t3 - t2); }
    }
    head("setup", sc, m);
    std::fprintf(gOut, ",\"create_ms\":%.3f,\"first_step_ms\":%.3f,\"device_bytes\":%zu}\n", percentile(create, .5),
                 percentile(first, .5), bytes);

    Detector d(m, sc);
    Stream io(frames, d.maxVt, d.maxEe);
    const std::size_t n = frames.size();
    std::vector<cudaEvent_t> ev(n + 1);
    for (auto& e : ev) cudaEventCreate(&e);
    for (int w = 0; w < 6; ++w) {
        fcd_reset(d.det);
        for (std::size_t s = 0; s < n; ++s) io.encode(d.det, s, sc.queryRadius);
    }
    std::vector<std::vector<double>> perStep(n);
    std::vector<double> all, refresh, quiet;
    for (int r = 0; r < reps; ++r) {
        fcd_reset(d.det);
        cudaEventRecord(ev[0], io.stream);
        for (std::size_t s = 0; s < n; ++s) {
            io.encode(d.det, s, sc.queryRadius);
            cudaEventRecord(ev[s + 1], io.stream);
        }
        require(cudaStreamSynchronize(io.stream) == cudaSuccess, "stream error");
        for (std::size_t s = 5; s < n; ++s) {
            float ms = 0;
            require(cudaEventElapsedTime(&ms, ev[s], ev[s + 1]) == cudaSuccess, "event error");
            perStep[s].push_back(ms);
            all.push_back(ms);
            if (!pattern.empty()) (pattern[s] == '.' ? quiet : refresh).push_back(ms);
        }
    }
    for (auto& e : ev) cudaEventDestroy(e);
    std::vector<double> stepMedian;
    for (std::size_t s = 5; s < n; ++s) stepMedian.push_back(percentile(perStep[s], .5));
    double mean = 0;
    for (double x : all) mean += x / double(all.size());
    head("timing", sc, m);
    std::fprintf(gOut, ",\"samples\":%zu,\"mean_ms\":%.5f,\"p50_ms\":%.5f,\"p95_ms\":%.5f", all.size(), mean,
                 percentile(all, .5), percentile(all, .95));
    if (!refresh.empty()) std::fprintf(gOut, ",\"refresh_p50_ms\":%.5f", percentile(refresh, .5));
    if (!quiet.empty()) std::fprintf(gOut, ",\"quiet_p50_ms\":%.5f", percentile(quiet, .5));
    list("step_median_ms", stepMedian, "%.5f");
    std::fputs("}\n", gOut);
}

long checkReference(const Scenario& sc, const fcd::CollisionMesh& mesh,
                    const std::vector<std::vector<float>>& frames, const std::vector<Reference>& refs) {
    long pairs = 0;
    for (std::size_t s = 0; s < frames.size(); ++s) {
        const auto slow = fcd_signed_fixtures::evaluateExhaustive(frames[s], mesh.faces, mesh.edges, sc.queryRadius, kTop);
        for (int c = 0; c < 2; ++c) {
            const auto& want = c ? slow.eeAll : slow.vtAll;
            require(want.size() == refs[s].all[c].size(), "reference owner count differs");
            for (std::size_t o = 0; o < want.size(); ++o) {
                const auto& got = refs[s].all[c][o];
                require(got.size() == want[o].size(), "reference pair count differs");
                for (std::size_t i = 0; i < got.size(); ++i)
                    require(got[i].target == want[o][i].target && got[i].dist2 == want[o][i].dist2, "reference pair differs");
                pairs += long(got.size());
            }
        }
    }
    return pairs;
}

} // namespace

int main(int argc, char** argv) {
    int device = 0, reps = 40, threads = int(std::max(1u, std::thread::hardware_concurrency()));
    bool doTiming = true, doAccuracy = true, doCheck = false;
    std::string path = "signed_transport.jsonl", only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--device" && more) device = std::atoi(argv[++i]);
        else if (a == "--out" && more) path = argv[++i];
        else if (a == "--reps" && more) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--threads" && more) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--scene" && more) only = argv[++i];
        else if (a == "--timing-only") doAccuracy = false;
        else if (a == "--accuracy-only") doTiming = false;
        else if (a == "--check-reference") doCheck = true;
        else {
            std::fprintf(stderr, "usage: %s [--device N] [--out FILE] [--reps N] [--threads N] [--scene NAME]\n"
                                 "          [--timing-only | --accuracy-only] [--check-reference]\n", argv[0]);
            return 2;
        }
    }
    require(cudaSetDevice(device) == cudaSuccess, "no such CUDA device");
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    int runtime = 0;
    cudaRuntimeGetVersion(&runtime);
    gOut = std::fopen(path.c_str(), "w");
    require(gOut, "cannot write the output file");
    std::fprintf(gOut, "{\"kind\":\"meta\",\"device\":\"%s\",\"cuda_runtime\":%d,\"top_k\":%u,\"reps\":%d}\n", prop.name, runtime,
                 kTop, reps);

    const auto scenes = makeScenarios();
    std::size_t smallest = 0;
    for (std::size_t i = 0; i < scenes.size(); ++i)
        if (scenes[i].restPos.size() < scenes[smallest].restPos.size()) smallest = i;
    int ran = 0;
    for (std::size_t i = 0; i < scenes.size(); ++i) {
        const Scenario& sc = scenes[i];
        if (!only.empty() && sc.name != only) continue;
        ++ran;
        const double t0 = now();
        const fcd::CollisionMesh mesh(sc.restPos.data(), Index(sc.restPos.size() / 3), sc.faces.data(), Index(sc.faces.size() / 3));
        std::vector<std::vector<float>> frames;
        for (int s = 0; s < sc.steps; ++s) frames.push_back(sc.makeFrame(s));

        if (doAccuracy || doCheck) {
            std::vector<Reference> refs;
            for (const auto& f : frames) refs.push_back(makeReference(mesh, f, sc.queryRadius, threads));
            if (doCheck && i == smallest) {
                const long pairs = checkReference(sc, mesh, frames, refs);
                std::printf("reference check on %s: %ld pairs identical over %zu poses\n", sc.name.c_str(), pairs, frames.size());
                std::fprintf(gOut, "{\"kind\":\"reference_check\",\"scene\":\"%s\",\"poses\":%zu,\"identical_pairs\":%ld}\n",
                             sc.name.c_str(), frames.size(), pairs);
            }
            if (doAccuracy) {
                std::mt19937 rng(280);
                std::normal_distribution<float> normal;
                std::vector<float> shifted = frames.back();
                for (std::size_t v = 0; v < shifted.size(); v += 3) {
                    float d[3] = {normal(rng), normal(rng), normal(rng)};
                    const float len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + 1e-12f;
                    for (int c = 0; c < 3; ++c) shifted[v + c] += 0.45f * sc.queryRadius * d[c] / len;
                }
                const Reference shiftedRef = makeReference(mesh, shifted, sc.queryRadius, threads);
                for (const Mode& m : kModes) {
                    accuracy(m, sc, mesh, frames, refs);
                    recovery(m, sc, mesh, frames, refs.back(), shifted, shiftedRef);
                }
            }
        }
        for (const Mode& m : kModes) {
            const bool scheduled = m.backend == FCD_BACKEND_ST_KNN && m.discovery != 2;
            const std::string pattern = scheduled ? discoveryPattern(m, sc, frames) : "";
            if (scheduled) {
                head("refresh", sc, m);
                std::fprintf(gOut, ",\"steps\":\"%s\"}\n", pattern.c_str());
            }
            if (doTiming) timing(m, sc, frames, pattern, reps);
        }
        std::fflush(gOut);
        std::printf("%-26s %6u V %7u F %7u E  %.1f s\n", sc.name.c_str(), mesh.vertexCount, mesh.faceCount, mesh.edgeCount,
                    (now() - t0) / 1000);
        std::fflush(stdout);
    }
    require(ran > 0, "no scene has that name");
    std::fclose(gOut);
    return 0;
}
