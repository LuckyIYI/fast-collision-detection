// Optional preload library for separate, untimed CUDA 12.9 activity traces.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
namespace {
struct Kernel {
    uint64_t a, b;
    unsigned stream, grid, block;
    const char* kind;
};
std::mutex guard;
std::vector<Kernel> kernels;
size_t lost = 0;
void ok(CUptiResult rc) {
    if (rc == CUPTI_SUCCESS) return;
    const char* text = nullptr;
    cuptiGetResultString(rc, &text);
    std::fprintf(stderr, "CUPTI %d %s\n", int(rc), text ? text : "");
    std::exit(3);
}
void CUPTIAPI request(uint8_t** data, size_t* bytes, size_t* records) {
    *bytes = 8u << 20;
    *records = 0;
    *data = (uint8_t*)std::malloc(*bytes);
    if (!*data) std::abort();
}
void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buf, size_t, size_t n) {
    CUpti_Activity* a = nullptr;
    std::lock_guard<std::mutex> lock(guard);
    if (n)
        for (;;) {
            const auto rc = cuptiActivityGetNextRecord(buf, n, &a);
            if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
            ok(rc);
            if (a->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
            const auto& k = *reinterpret_cast<CUpti_ActivityKernel9*>(a);
            const char* name = k.name;
            const char* kind = std::strstr(name, "st_prop_vt")       ? "vt"
                               : std::strstr(name, "st_pack_insert") ? "pack"
                               : std::strstr(name, "st_cfl_check")   ? "cfl"
                               : std::strstr(name, "long")           ? "long"
                               : std::strstr(name, "ee")             ? "ee"
                                                                     : "other";
            kernels.push_back({k.start, k.end, k.streamId, unsigned(k.gridX), unsigned(k.blockX), kind});
        }
    size_t dropped{};
    ok(cuptiActivityGetNumDroppedRecords(context, stream, &dropped));
    lost += dropped;
    std::free(buf);
}
} // namespace
extern "C" void scale_trace(int step) {
    static int current = 0;
    static uint64_t start = 0;
    constexpr auto kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
    if (step >= 0) {
        if (!current) {
            kernels.reserve(40000);
            ok(cuptiActivityRegisterCallbacks(request, complete));
            ok(cuptiActivityEnable(kind));
        }
        current = step;
        ok(cuptiGetTimestamp(&start));
    } else {
        uint64_t stop{};
        ok(cuptiGetTimestamp(&stop));
        ok(cuptiActivityFlushAll(0));
        if (current == 15) ok(cuptiActivityDisable(kind));
        std::lock_guard<std::mutex> lock(guard);
        std::printf("W,%d,%llu,%llu,%zu\n", current, (unsigned long long)start, (unsigned long long)stop,
                    lost);
        for (const auto& k : kernels)
            std::printf("K,%d,%llu,%llu,%u,%u,%u,%s\n", current, (unsigned long long)k.a,
                        (unsigned long long)k.b, k.stream, k.grid, k.block, k.kind);
        kernels.clear();
    }
}
