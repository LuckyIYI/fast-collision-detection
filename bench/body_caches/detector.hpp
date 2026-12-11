#pragma once
#include "fast_collision_cuda.h"
#include "../rigid_deformable/scoring.hpp"
#include <map>
#include <dlfcn.h>
#include <memory>

namespace rd = rigid_deformable;
using Mesh = fcd::CollisionMesh;
using std::string;

inline void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

// Single host thread. Count exact requested bytes, including the caller's
// position and output buffers. Excludes driver internals, modules and graphs.
static std::map<void *, size_t> allocations;
extern "C" cudaError_t cudaMalloc(void **ptr, size_t bytes) {
    static auto fn = reinterpret_cast<cudaError_t (*)(void **, size_t)>(dlsym(RTLD_NEXT, "cudaMalloc"));
    if (!fn)
        return cudaErrorInitializationError;
    auto result = fn(ptr, bytes);
    if (result == cudaSuccess && *ptr)
        allocations[*ptr] = bytes;
    return result;
}
extern "C" cudaError_t cudaFree(void *ptr) {
    static auto fn = reinterpret_cast<decltype(&cudaFree)>(dlsym(RTLD_NEXT, "cudaFree"));
    if (!fn)
        return cudaErrorInitializationError;
    auto result = fn(ptr);
    if (result == cudaSuccess)
        allocations.erase(ptr);
    return result;
}
inline size_t liveBytes() {
    size_t total = 0;
    for (const auto &p : allocations)
        total += p.second;
    return total;
}

template <class T> struct Buffer {
    T *data = nullptr;
    Buffer(const Buffer &) = delete;
    explicit Buffer(size_t count) { check(cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
};

struct Library {
    void *lib;
    template <class T> T get(const char *name) {
        auto fn = dlsym(lib, name);
        if (!fn)
            throw std::runtime_error(name);
        return reinterpret_cast<T>(fn);
    }
    explicit Library(const string &variant) {
        // Keep modules resident across runs. Never share histories.
        static std::map<string, void *> loaded;
        auto &module = loaded[variant];
        if (!module)
            module = dlopen((".build/body-caches/" + variant + ".so").c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!module)
            throw std::runtime_error(dlerror());
        lib = module;
    }
};

struct Cache {
    Library lib;
    const string variant;
    const unsigned k, nv, ne;
    Buffer<uint32_t> out;
    uint32_t *v, *f, *a, *b, *counts;
    decltype(&fcd_cuda_encode_detect) encode;
    decltype(&fcd_reset) reset;
    std::unique_ptr<FcdDetector, decltype(&fcd_destroy)> handle;
    Cache(const rd::Scene &s, const Mesh &mesh, const string &backend, const string &name)
        : lib(name), variant(name), k(name == "global8" ? 8 : 4), nv(mesh.vertexCount * k),
          ne(mesh.edgeCount * k), out(2 * nv + 2 * ne + 2), v(out.data), f(v + nv), a(f + nv), b(a + ne),
          counts(b + ne), encode(lib.get<decltype(encode)>("fcd_cuda_encode_detect")),
          reset(lib.get<decltype(reset)>("fcd_reset")),
          handle(nullptr, lib.get<decltype(&fcd_destroy)>("fcd_destroy")) {
        bool hash = backend == "hash";
        if (name == "self4" || name == "cross4") {
            auto set =
                lib.get<int (*)(unsigned, const uint32_t *)>(hash ? "set_hash_bodies" : "set_meshlet_bodies");
            if (set(mesh.vertexCount, s.body.data()))
                throw std::runtime_error("label upload failed");
        }
        FcdConfig cfg{};
        lib.get<decltype(&fcd_default_config)>("fcd_default_config")(
            hash ? FCD_BACKEND_ST_KNN : FCD_BACKEND_MESHLET_KNN, s.radius, &cfg);
        cfg.max_vt_pairs = nv;
        cfg.max_ee_pairs = ne;
        cfg.meshlet_high_recall = backend == "high";
        handle.reset(lib.get<decltype(&fcd_create)>("fcd_create")(s.rest.data(), mesh.vertexCount,
                                                                  s.faces.data(), mesh.faceCount, &cfg));
        if (!handle)
            throw std::runtime_error("creation failed");
        unsigned capV, capE;
        lib.get<decltype(&fcd_get_pair_capacity)>("fcd_get_pair_capacity")(handle.get(), &capV, &capE);
        auto edges = mesh.edges;
        std::fill(edges.begin(), edges.end(), UINT32_MAX);
        lib.get<decltype(&fcd_get_edges)>("fcd_get_edges")(handle.get(), edges.data());
        if (capV != nv || capE != ne || edges != mesh.edges)
            throw std::runtime_error("capacity or edge mismatch");
    }
    void submit(float *positions, cudaStream_t stream) {
        if (encode(handle.get(), positions, 0, v, f, a, b, counts, 0, 0, stream) != 1)
            throw std::runtime_error("encode failed");
    }
};

struct Detector {
    const rd::Scene &s;
    const Mesh &m;
    const bool parallel;
    Buffer<float> input;
    Cache first;
    std::unique_ptr<Cache> second;
    cudaStream_t lane, other;
    cudaEvent_t ready, done;
    std::vector<uint32_t> v, f, a, b;
    FcdDetectStats counts{};
    Detector(const rd::Scene &sc, const Mesh &mesh, const string &backend, const string &mode)
        : s(sc), m(mesh), parallel(mode == "parallel"), input(s.rest.size()),
          first(s, m, backend, (parallel || mode == "serial") ? "self4" : mode) {
        if (first.variant == "self4")
            second = std::make_unique<Cache>(s, m, backend, "cross4");
        check(cudaStreamCreateWithFlags(&lane, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        check(cudaDeviceSynchronize());
    }
    ~Detector() {
        cudaStreamDestroy(lane);
        cudaStreamDestroy(other);
        cudaEventDestroy(ready);
        cudaEventDestroy(done);
    }
    void reset() {
        first.reset(first.handle.get());
        if (second)
            second->reset(second->handle.get());
        check(cudaDeviceSynchronize());
    }
    void submit() {
        if (parallel) {
            check(cudaEventRecord(ready, lane));
            check(cudaStreamWaitEvent(other, ready, 0));
        }
        first.submit(input.data, lane);
        if (second)
            second->submit(input.data, parallel ? other : lane);
        if (parallel) {
            check(cudaEventRecord(done, other));
            check(cudaStreamWaitEvent(lane, done, 0));
        }
    }
    void read(Cache &c, bool audit) {
        uint32_t n[2];
        check(cudaMemcpy(n, c.counts, sizeof(n), cudaMemcpyDeviceToHost));
        if (n[0] > c.nv || n[1] > c.ne)
            throw std::runtime_error("truncation");
        for (bool ee : {false, true}) {
            if (!audit && ee)
                continue; // Grasp uses only VT.
            auto &x = ee ? a : v;
            auto &y = ee ? b : f;
            auto begin = x.size();
            x.resize(begin + n[ee]);
            y.resize(x.size());
            if (!n[ee])
                continue;
            check(cudaMemcpy(x.data() + begin, ee ? c.a : c.v, n[ee] * sizeof(unsigned),
                             cudaMemcpyDeviceToHost));
            check(cudaMemcpy(y.data() + begin, ee ? c.b : c.f, n[ee] * sizeof(unsigned),
                             cudaMemcpyDeviceToHost));
            std::vector<unsigned> used(ee ? m.edgeCount : m.vertexCount);
            for (size_t i = begin; i < x.size(); ++i) {
                auto u = x[i], w = y[i];
                if (u >= used.size() || w >= (ee ? m.edgeCount : m.faceCount) || (ee && u >= w) ||
                    ++used[u] > c.k)
                    throw std::runtime_error("invalid ownership or capacity");
                bool cross = ee ? rd::crossEe(s, m, u, w) : rd::crossVt(s, m, u, w);
                if ((c.variant == "self4" && cross) || (c.variant == "cross4" && !cross))
                    throw std::runtime_error("wrong body class");
            }
        }
    }
    void step(const std::vector<float> &p, bool audit = false) {
        check(cudaMemcpyAsync(input.data, p.data(), p.size() * sizeof(float), cudaMemcpyHostToDevice, lane));
        submit();
        check(cudaStreamSynchronize(lane));
        v.clear();
        f.clear();
        a.clear();
        b.clear();
        read(first, audit);
        if (second)
            read(*second, audit);
        counts.vt_count = v.size();
        counts.ee_count = a.size();
    }
    rd::Set pairs(bool ee) const {
        const auto &x = ee ? a : v;
        const auto &y = ee ? b : f;
        rd::Set keys;
        keys.reserve(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            if (!keys.insert(rd::oracle::packKey(x[i], y[i])).second)
                throw std::runtime_error("duplicate pair");
        return keys;
    }
};
