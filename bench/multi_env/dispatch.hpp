#pragma once

#include "../scenes.hpp"
#include "../../cuda/bench/oracle.hpp"
#include "fast_collision_cuda.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace fcd_bench;
using Clock = std::chrono::steady_clock;
using Keys = std::vector<uint64_t>;
using Detector = std::unique_ptr<FcdDetector, decltype(&fcd_destroy)>;
constexpr unsigned warm = 6, steps = 24;

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
};

template <class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
};

struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
    void instantiate() { check(cudaGraphInstantiate(&exec, graph, 0)); }
};

struct Pairs {
    Keys vt, ee;
    unsigned dupVT{}, dupEE{};
};

unsigned normalize(Keys& keys) {
    std::sort(keys.begin(), keys.end());
    const auto n = keys.size();
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return unsigned(n - keys.size());
}

struct IO {
    uint32_t vt{}, ee{};
    Buffer<float> pos;
    Buffer<uint32_t> v, f, a, b, counts;
    IO(const fcd::CollisionMesh& mesh, uint32_t maxVT, uint32_t maxEE)
        : vt(maxVT), ee(maxEE), pos(3 * mesh.vertexCount), v(vt), f(vt), a(ee), b(ee), counts(2) {}

    Pairs read(const fcd::CollisionMesh& mesh) const {
        uint32_t count[2]{};
        check(cudaMemcpy(count, counts.p, sizeof(count), cudaMemcpyDeviceToHost));
        require(count[0] < vt && count[1] < ee, "output at or over capacity");
        Pairs pairs;
        auto download = [](uint32_t* ptr, unsigned n) {
            std::vector<uint32_t> data(n);
            if (n) check(cudaMemcpy(data.data(), ptr, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            return data;
        };
        const auto vs = download(v.p, count[0]), fs = download(f.p, count[0]);
        for (unsigned i = 0; i < count[0]; ++i) {
            const auto x = vs[i], y = fs[i];
            require(x < mesh.vertexCount && y < mesh.faceCount, "invalid VT index");
            const auto* tri = &mesh.faces[y * 3u];
            require(x != tri[0] && x != tri[1] && x != tri[2], "incident VT");
            pairs.vt.push_back(oracle::packKey(x, y));
        }
        const auto as = download(a.p, count[1]), bs = download(b.p, count[1]);
        for (unsigned i = 0; i < count[1]; ++i) {
            const auto x = std::min(as[i], bs[i]), y = std::max(as[i], bs[i]);
            require(x < y && y < mesh.edgeCount, "invalid EE index");
            const auto *u = &mesh.edges[x * 2u], *w = &mesh.edges[y * 2u];
            require(u[0] != w[0] && u[0] != w[1] && u[1] != w[0] && u[1] != w[1], "incident EE");
            pairs.ee.push_back(oracle::packKey(x, y));
        }
        pairs.dupVT = normalize(pairs.vt);
        pairs.dupEE = normalize(pairs.ee);
        return pairs;
    }
};

struct Recall {
    size_t hit = 0, slots = 0;
};
Recall match(const std::vector<TieGroup>& groups, const Keys& pairs) {
    Recall r;
    for (const auto& group : groups) {
        int n = 0;
        for (uint64_t key : group.members) {
            n += std::binary_search(pairs.begin(), pairs.end(), key);
            if (n == group.slots) break;
        }
        r.slots += group.slots;
        r.hit += n;
    }
    return r;
}
constexpr float radius = 0.0075f;
using Frames = std::vector<std::vector<float>>;

struct Event {
    cudaEvent_t e{};
    explicit Event(unsigned flags = cudaEventDisableTiming) {
        check(cudaEventCreateWithFlags(&e, flags));
    }
    ~Event() { cudaEventDestroy(e); }
    Event(const Event&) = delete;
};

struct Batch {
    std::vector<Detector> detectors;
    std::vector<std::unique_ptr<IO>> io;
    std::vector<Stream> workers;
    Event start;
    std::vector<Event> done;
    std::vector<Graph> graphs;
    const unsigned worlds;
    std::vector<Event> fences;

    Batch(const fcd::CollisionMesh& mesh, unsigned count, unsigned streams, bool shared, bool markGroups)
        : workers(streams), done(streams), worlds(count), fences(markGroups ? count : 0) {
        FcdConfig config{};
        fcd_default_config(FCD_BACKEND_ST_KNN, radius, &config);
        config.hash_stride = 2;
        for (unsigned w = 0; w < worlds; ++w) {
            const bool clone = shared && w;
            Detector d(clone ? fcd_cuda_clone(detectors.front().get())
                             : fcd_create(mesh.restPositions.data(), mesh.vertexCount, mesh.faces.data(),
                                          mesh.faceCount, &config),
                       fcd_destroy);
            require(bool(d), "detector creation failed");
            if (!clone) fcd_set_fast_budget(d.get(), false);
            uint32_t vt{}, ee{};
            fcd_get_pair_capacity(d.get(), &vt, &ee);
            io.push_back(std::make_unique<IO>(mesh, vt, ee));
            detectors.push_back(std::move(d));
        }
        reset();
        check(cudaDeviceSynchronize());
    }
    void reset() const {
        // Every previous rollout has completed on the joined root stream.
        for (const auto& d : detectors)
            fcd_reset(d.get());
    }
    static unsigned phase(const Frames& frames, unsigned w, unsigned offset) {
        return (w + offset) % (frames.size() - warm - steps + 1);
    }
    cudaStream_t root() const { return workers.front().s; }
    void upload(const Frames& frames, unsigned t, unsigned offset = 0) const {
        for (unsigned w = 0; w < worlds; ++w) {
            const auto& p = frames[t + phase(frames, w, offset)];
            check(cudaMemcpyAsync(io[w]->pos.p, p.data(), p.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, root()));
        }
        check(cudaStreamSynchronize(root()));
    }
    // Exactly the same fork/join and per-world order during direct use and capture.
    void encode(bool mark = false, bool wait = false) const {
        if (workers.size() > 1) check(cudaEventRecord(start.e, root()));
        for (size_t i = 1; i < workers.size(); ++i)
            check(cudaStreamWaitEvent(workers[i].s, start.e, 0));
        for (unsigned w = 0; w < worlds; ++w) {
            // Before group g, wait for the end of g-2 on each worker.
            // Both controls use identical event placement. Only one waits.
            if (wait && w >= 32 && w % 16 == 0)
                for (unsigned j = 0; j < 8; ++j)
                    check(cudaEventSynchronize(fences[w - 32 + j].e));
            const auto& a = *io[w];
            require(fcd_cuda_encode_detect(detectors[w].get(), a.pos.p, radius, a.v.p, a.f.p, a.a.p,
                                           a.b.p, a.counts.p, 0, 0, workers[w % workers.size()].s) == 1,
                    "batch encode failed");
            if (mark && w % 16 == 15)
                for (unsigned j = 0; j < 8; ++j)
                    check(cudaEventRecord(fences[w - 15 + j].e, workers[j].s));
        }
        for (size_t i = 1; i < workers.size(); ++i) {
            check(cudaEventRecord(done[i].e, workers[i].s));
            check(cudaStreamWaitEvent(root(), done[i].e, 0));
        }
    }
    void prewarm(const Frames& frames, unsigned offset = 0) const {
        for (unsigned t = 0; t < warm; ++t) {
            upload(frames, t, offset);
            encode();
        }
        check(cudaStreamSynchronize(root()));
    }
    // Capturing advances the host step counter. Reuse these graphs only after
    // reset + the same direct warmup. Positions may change, addresses may not.
    void capture() {
        graphs = std::vector<Graph>(steps);
        for (auto& g : graphs) {
            check(cudaStreamBeginCapture(root(), cudaStreamCaptureModeThreadLocal));
            encode();
            check(cudaStreamEndCapture(root(), &g.graph));
            g.instantiate();
        }
    }
    void build() {
        require(graphs.empty(), "unexpected graph recapture");
        capture();
        for (const auto& g : graphs)
            check(cudaGraphUpload(g.exec, root()));
        check(cudaStreamSynchronize(root()));
    }
    // 0 direct, 1 ordered graphs, 2 record only, 3 record and wait.
    // Only scheduled hash steps get fences. Other steps can still rebuild on motion.
    void submit(unsigned i, int mode) const {
        if (mode == 1)
            check(cudaGraphLaunch(graphs[i].exec, root()));
        else if (mode >= 2 && (warm + i) % 2 == 0)
            encode(true, mode == 3);
        else
            encode();
    }
};
} // namespace
