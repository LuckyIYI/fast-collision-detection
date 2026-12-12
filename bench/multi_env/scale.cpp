// Dispatch controls for independent ST-kNN worlds. No changes to detection kernels.
#include "dispatch.hpp"
#include <dlfcn.h>
#include <cstdlib>

namespace {
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t).count();
}
size_t used() {
    size_t f{}, t{};
    check(cudaMemGetInfo(&f, &t));
    return t - f;
}
using Mark = void (*)(int);
struct Row {
    double upload{}, host{}, device{}, wall{};
};
void run(int side, unsigned count, unsigned streams, bool shared, int mode, int reps, bool validate) {
    auto [rest, faces] = makeTwoLayerCloth(side, 0.6f * (side - 1) / 63.0f);
    const fcd::CollisionMesh mesh(rest.data(), rest.size() / 3, faces.data(), faces.size() / 3);
    // Keep the distribution identical as E grows, with independent buffers per detector.
    Frames frames;
    for (unsigned t = 0; t < warm + steps + 7; ++t)
        frames.push_back(twoLayerShearFrame(mesh.restPositions, side, t, 1.0f / 300.0f));
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    Event start(cudaEventDefault), stop(cudaEventDefault);
    const size_t base = used();
    Batch batch(mesh, count, streams, shared, mode >= 2);
    const size_t created = used();
    batch.prewarm(frames);
    const size_t ready = used();
    const auto setup = Clock::now();
    if (mode == 1) batch.build();
    const double build = mode == 1 ? elapsed(setup) : 0;
    size_t high = std::max({created, ready, used()});
    auto mark = reinterpret_cast<Mark>(dlsym(RTLD_DEFAULT, "scale_trace"));
    for (int r = 0; r <= reps; ++r) {
        const auto begin = Clock::now();
        if (r) {
            batch.reset();
            batch.prewarm(frames);
        }
        const double warm_us = elapsed(begin);
        std::array<Row, steps> rows{};
        for (unsigned i = 0; i < steps; ++i) {
            auto& m = rows[i];
            auto t = Clock::now();
            batch.upload(frames, warm + i);
            m.upload = elapsed(t);
            const bool trace = mark && r == 1 && i >= 4 && i < 10;
            if (trace) mark(int(warm + i));
            const auto w = Clock::now();
            check(cudaEventRecord(start.e, batch.root()));
            const auto h = Clock::now();
            batch.submit(i, mode);
            m.host = elapsed(h);
            check(cudaEventRecord(stop.e, batch.root()));
            check(cudaEventSynchronize(stop.e));
            m.wall = elapsed(w);
            if (trace) mark(-1);
            float ms{};
            check(cudaEventElapsedTime(&ms, start.e, stop.e));
            m.device = 1000. * ms;
        }
        double cycle = elapsed(begin);
        high = std::max(high, used());
        if (r)
            for (unsigned i = 0; i < steps; ++i) {
                auto& m = rows[i];
                std::printf("T,%d,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", r, warm + i, m.upload, m.host,
                            m.device, m.wall, warm_us, cycle);
            }
    }
    std::printf("M,%.3f,%zu,%zu,%zu,%zu\n", build, base, created, ready, high);
    if (!validate) return;
    // Separate reset after timing. Force offsets unlike the timed rollouts.
    batch.reset();
    batch.prewarm(frames, 3);
    const std::set<unsigned> sample{0u, std::min(count - 1, count / 2 + 1), count - 1};
    for (unsigned i = 0; i < steps; ++i) {
        batch.upload(frames, warm + i, 3);
        batch.submit(i, mode);
        check(cudaStreamSynchronize(batch.root()));
        if (i != 0 && i != 11 && i != 23) continue;
        for (unsigned w : sample) {
            const auto phase = Batch::phase(frames, w, 3);
            const auto p = batch.io[w]->read(mesh);
            require(!p.vt.empty() && !p.ee.empty() && !p.dupVT && !p.dupEE, "bad pair set");
            const auto truth = oracle::evaluate(mesh, frames[warm + i + phase], radius, 4);
            const auto vt = match(truth.vtTopKGroups, p.vt), ee = match(truth.eeTopKGroups, p.ee);
            const auto cv = match(truth.vtCritGroups, p.vt), ce = match(truth.eeCritGroups, p.ee);
            std::printf("Q,%u,%u,%u,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", w, warm + i, phase,
                        p.vt.size(), p.ee.size(), vt.hit, vt.slots, ee.hit, ee.slots, cv.hit, cv.slots,
                        ce.hit, ce.slots);
            for (auto keys : {&p.vt, &p.ee}) {
                auto path = std::string(keys == &p.vt ? "vt" : "ee") + std::to_string(w) + "-" +
                            std::to_string(i) + ".bin";
                FILE* file = std::fopen(path.c_str(), "wbx");
                require(file != nullptr, "use a fresh output directory for sampled pairs");
                auto n = std::fwrite(keys->data(), sizeof(uint64_t), keys->size(), file);
                require(std::fclose(file) == 0 && n == keys->size(), "failed to save sampled pairs");
            }
        }
    }
}
} // namespace
int main(int argc, char** argv) try {
    require(argc == 8, "usage: scale SIDE E STREAMS SHARED MODE REPS CHECK");
    int visible = 0;
    check(cudaGetDeviceCount(&visible));
    require(visible == 1, "select one GPU via CUDA_VISIBLE_DEVICES");
    int a[7]{};
    for (int i = 0; i < 7; ++i)
        a[i] = std::stoi(argv[i + 1]);
    require((a[0] == 32 || a[0] == 64) && a[1] > 0 && a[1] <= 1024 && a[2] > 0 && a[2] <= a[1] &&
                a[5] > 0,
            "configuration out of range");
    require(a[4] >= 0 && a[4] <= 3 && (a[4] < 2 || (a[2] == 8 && a[1] % 16 == 0)),
            "invalid dispatch mode or group shape");
    for (int i : {3, 6})
        require(a[i] == 0 || a[i] == 1, "expected 0 or 1");
    run(a[0], a[1], a[2], a[3], a[4], a[5], a[6]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "scale: %s\n", e.what());
    return 1;
}
