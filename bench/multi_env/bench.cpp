// Independent CUDA detectors, one position buffer and one output slice per world.
// Run each configuration in a fresh process. See README.md for measurement boundaries.
#include "../scenes.hpp"
#include "fast_collision_cuda.h"
#include <cuda_runtime.h>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

int number(const char* arg, int limit) {
    int value = 0;
    const auto end = arg + std::strlen(arg);
    const auto parsed = std::from_chars(arg, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 1 || value > limit)
        throw std::runtime_error("argument outside supported range (see README)");
    return value;
}

size_t freeBytes() {
    size_t avail, total;
    check(cudaMemGetInfo(&avail, &total));
    return avail;
}

struct Stream {
    cudaStream_t s{};
    cudaEvent_t done{};
    Stream() {
        check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    ~Stream() { cudaEventDestroy(done); cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Mode {
    const char* name;
    FcdBackend backend;
    unsigned stride;
    bool shared = false;
};
constexpr Mode modes[] = {
    {"hash", FCD_BACKEND_ST_KNN, 2}, {"fast", FCD_BACKEND_ST_KNN, 6},
    {"hash-shared", FCD_BACKEND_ST_KNN, 2, true}, {"fast-shared", FCD_BACKEND_ST_KNN, 6, true},
    {"meshlet", FCD_BACKEND_MESHLET_KNN, 6}, {"bvh", FCD_BACKEND_BVH8, 1},
    {"amort", FCD_BACKEND_BVH8, 2}, {"grid", FCD_BACKEND_GRID_HASH, 1}
};

void run(Mode mode, int n, int worlds, int streams) {
    constexpr int warm = 6, timed = 24;
    constexpr float radius = 0.0075f;
    // Keep r/h and the layer gap fixed across resolutions. At n=64 this is Suite v3 S1.
    auto [rest, faces] = makeTwoLayerCloth(n, 0.6f * (n - 1) / 63.0f);
    const size_t xyz = rest.size();
    FcdConfig cfg;
    fcd_default_config(mode.backend, radius, &cfg);
    if (mode.backend == FCD_BACKEND_BVH8) cfg.bvh_stride = mode.stride;
    if (mode.backend == FCD_BACKEND_ST_KNN) cfg.hash_stride = mode.stride;

    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    const size_t before = freeBytes();
    Stream clock;
    std::vector<Stream> workers(streams);
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    using Detector = std::unique_ptr<FcdDetector, decltype(&fcd_destroy)>;
    std::vector<Detector> det;
    for (int i = 0; i < worlds; ++i) {
        const bool clone = mode.shared && i > 0;
        auto d = clone ? fcd_cuda_clone(det.front().get())
                       : fcd_create(rest.data(), xyz / 3, faces.data(), faces.size() / 3, &cfg);
        if (!d) throw std::runtime_error(clone ? "fcd_cuda_clone failed" : "fcd_create failed");
        det.emplace_back(d, fcd_destroy);
        if (!clone && mode.backend == FCD_BACKEND_ST_KNN) fcd_set_fast_budget(d, mode.stride == 6);
    }
    check(cudaDeviceSynchronize());
    const size_t created = freeBytes();
    uint32_t vt, ee;
    fcd_get_pair_capacity(det.front().get(), &vt, &ee);
    float* pos;
    uint32_t *pairs, *counts;
    const size_t width = 2ull * (vt + ee);
    check(cudaMalloc(&pos, worlds * xyz * sizeof(float)));
    check(cudaMalloc(&pairs, worlds * width * sizeof(uint32_t)));
    check(cudaMalloc(&counts, worlds * 2 * sizeof(uint32_t)));
    size_t low = std::min(created, freeBytes());
    std::vector<float> frame(worlds * xyz);
    std::vector<uint32_t> found(2 * worlds);
    std::array<double, 5> times{};
    uint64_t sumVT = 0, sumEE = 0;
    for (double& elapsed : times) {
        for (auto& d : det) fcd_reset(d.get());
        for (int t = 0; t < warm + timed; ++t) {
            // Independent inputs, phase shifted by up to seven substeps. No wrap within a rollout.
            for (int i = 0; i < worlds; ++i) {
                auto dst = frame.begin() + i * xyz;
                if (i < 8) {
                    auto p = twoLayerShearFrame(rest, n, t + i, 1.0f / 300.0f);
                    std::copy(p.begin(), p.end(), dst);
                } else {
                    std::copy_n(frame.begin() + (i % 8) * xyz, xyz, dst);
                }
            }
            check(cudaMemcpyAsync(pos, frame.data(), frame.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, clock.s));
            check(cudaStreamSynchronize(clock.s));
            check(cudaEventRecord(start, clock.s));
            for (auto& w : workers) check(cudaStreamWaitEvent(w.s, start, 0));
            for (int i = 0; i < worlds; ++i) {
                auto p = pairs + i * width;
                const int status = fcd_cuda_encode_detect(det[i].get(), pos + i * xyz, radius,
                    p, p + vt, p + 2 * vt, p + 2 * vt + ee, counts + 2 * i, 0, 0,
                    workers[i % streams].s);
                const bool skip = mode.backend == FCD_BACKEND_BVH8 && t % mode.stride != 0;
                if (status != (skip ? 0 : 1)) throw std::runtime_error("unexpected encode status");
            }
            for (auto& w : workers) {
                check(cudaEventRecord(w.done, w.s));
                check(cudaStreamWaitEvent(clock.s, w.done, 0));
            }
            check(cudaEventRecord(stop, clock.s));
            check(cudaEventSynchronize(stop));
            low = std::min(low, freeBytes());
            if (t < warm) continue;
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            elapsed += ms / timed;
            check(cudaMemcpy(found.data(), counts, found.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < worlds; ++i) {
                const auto a = found[2 * i], b = found[2 * i + 1];
                if (!a || !b || a > vt || b > ee) throw std::runtime_error("empty or truncated output");
                sumVT += a;
                sumEE += b;
            }
        }
    }
    if (created > before || low > before) throw std::runtime_error("device memory changed externally");
    std::sort(times.begin(), times.end());
    const double ms = times[times.size() / 2], mib = 1048576.0;
    const double samples = double(times.size()) * timed * worlds;
    std::printf("%s,%zu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.1f,%.3f,%.3f,%.3f,%.1f,%.1f\n",
        mode.name, xyz / 3, worlds, streams, times.front(), ms, times.back(), ms / worlds,
        1000.0 * worlds / ms, (before - created) / mib, (before - low) / mib,
        (before - low) / mib / worlds, sumVT / samples, sumEE / samples);
    check(cudaFree(counts));
    check(cudaFree(pairs));
    check(cudaFree(pos));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 5) throw std::runtime_error("usage: fcd-multi-env MODE GRID_SIDE WORLDS STREAMS");
    const int n = number(argv[2], 128), worlds = number(argv[3], 4096);
    const int streams = number(argv[4], worlds);
    if (n < 16) throw std::runtime_error("minimum grid side is 16");
    for (auto mode : modes) {
        if (mode.name == std::string(argv[1])) {
            run(mode, n, worlds, streams);
            return 0;
        }
    }
    throw std::runtime_error("unknown mode");
} catch (const std::exception& error) {
    std::fprintf(stderr, "fcd-multi-env: %s\n", error.what());
    return 1;
}
