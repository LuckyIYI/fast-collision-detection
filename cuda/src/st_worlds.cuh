#pragma once
#include "fast_collision_st_worlds.h"
#include "st_world_rows.cuh"
#include <utility>
namespace st_worlds {
// The caller supplies the full mask before each step on the same stream.
// A bit left set requests repeated resets. Every world advances
// once, even when reset. Phase is never selected by the host at graph capture.
struct Schedule {
    StCudaParams common;
    U* ticks;
    const U* reset;

    __device__ __forceinline__ StCudaParams current(U world) const {
        auto p = common;
        U t = ticks[world];
        p.detectCount = p.edgeProbePhase = t;
        p.doHash = (t & 1u) ? 0u : 2u; // Fixed stride 2, save positions on refresh.
        return p;
    }
};

// Mirror resetSt() for just the marked rows. One block owns a row. The next
// kernel is the global barrier, so no consumer can observe a partially reset row.
__global__ void resetRows(Schedule s, const State* table) {
    const U w = blockIdx.x;
    if (!s.reset[w])
        return;
    const auto& z = table[w];
    if (!threadIdx.x)
        s.ticks[w] = 0;
    if (threadIdx.x < fcd::ST_HASH_STATE_WORDS)
        z.hash[threadIdx.x] = 0;
    if (threadIdx.x < 4)
        z.longState[threadIdx.x] = 0;
    for (U i = threadIdx.x; i < 2u * s.common.hashBuckets; i += blockDim.x)
        z.hashCount[i] = 0;
    for (U i = threadIdx.x; i < fcd::CAND_STRIDE * s.common.vertexCount; i += blockDim.x)
        z.vt[0][i] = z.vt[1][i] = z.vtRev[0][i] = z.vtRev[1][i] = ~0u;
    for (U i = threadIdx.x; i < fcd::CAND_STRIDE * s.common.edgeCount; i += blockDim.x)
        z.ee[0][i] = z.ee[1][i] = z.eeRev[0][i] = z.eeRev[1][i] = ~0u;
}

__global__ void localMotion(Schedule s, const State* states) {
    auto u = s.current(blockIdx.y);
    if (!u.doHash)
        motionBody(u, states);
}
__global__ void localPack(Schedule s, Topology top, const State* states) {
    packBody(s.current(blockIdx.y), top, states);
}
template <int A>
__global__ void __launch_bounds__(128) localTail(Schedule s, Topology top, const State* states) {
    tailBody<A>(s.current(blockIdx.y), top, states);
}
__global__ void advance(U* ticks, U worlds) {
    U w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < worlds)
        ++ticks[w];
}

// One warp ballot per 32 worlds. Partition consecutive tiles independently.
// Produce a stable permutation of world IDs, leaving all data in place.
__global__ void orderRows(U* ids, const U* ticks, U n) {
    __shared__ U counts[32];
    const U i = threadIdx.x, warp = i / 32, lane = i % 32;
    const U base = blockIdx.x * blockDim.x;
    const bool even = base + i < n && !(ticks[base + i] & 1u);
    const U mask = __ballot_sync(0xffffffffu, even);
    if (!lane)
        counts[warp] = __popc(mask);
    __syncthreads();
    if (base + i >= n)
        return;
    U total = 0, before = __popc(mask & ((1u << lane) - 1u));
    for (U j = 0; j < blockDim.x / 32; ++j) {
        if (j < warp)
            before += counts[j];
        total += counts[j];
    }
    ids[base + (even ? before : total + i - before)] = base + i;
}
template <int A>
__global__ void __launch_bounds__(128)
    groupVT(Schedule s, Topology top, const State* states, const U* ids) {
    U w = ids[blockIdx.y];
    auto u = s.current(w);
    if (u.doHash)
        vtBody<A, true>(u, top, states[w]);
    else
        vtBody<A, false>(u, top, states[w]);
}
template <int A>
__global__ void __launch_bounds__(128, 7)
    groupEE(Schedule s, Topology top, const State* states, const U* ids) {
    U w = ids[blockIdx.y];
    auto u = s.current(w);
    if (u.doHash)
        eeBody<A, true>(u, top, states[w]);
    else
        eeBody<A, false>(u, top, states[w]);
}

template <int A> void submit(Schedule s, Topology top, const State* z, U n, U* ids, cudaStream_t stream) {
    U work = std::max(std::max(s.common.faceCount, s.common.edgeCount), (s.common.hashBuckets + 3) / 4);
    resetRows<<<n, 256, 0, stream>>>(s, z);
    localMotion<<<dim3((s.common.vertexCount + 255) / 256, n), 256, 0, stream>>>(s, z);
    localPack<<<dim3((work + 255) / 256, n), 256, 0, stream>>>(s, top, z);
    orderRows<<<(n + 1023) / 1024, std::min(1024u, ((n + 31) / 32) * 32), 0, stream>>>(ids, s.ticks, n);
    groupVT<A><<<dim3((s.common.vertexCount + 31) / 32, n), 128, 0, stream>>>(s, top, z, ids);
    localTail<A><<<dim3(std::min(8u, (s.common.edgeCount + 3) / 4), n), 128, 0, stream>>>(s, top, z);
    groupEE<A><<<dim3((s.common.edgeCount + 31) / 32, n), 128, 0, stream>>>(s, top, z, ids);
    advance<<<(n + 255) / 256, 256, 0, stream>>>(s.ticks, n);
}
} // namespace st_worlds

// One immutable binding per row. Each clone owns all mutable detector state.
// No caller-owned detector counters are advanced by this path.
struct FcdStWorlds {
    int device = -1;
    uint32_t count = 0;
    bool compact = false;
    st_worlds::Topology top{};
    st_worlds::State* states = nullptr;
    st_worlds::Schedule schedule{};
    uint32_t* order = nullptr;
    std::vector<std::unique_ptr<FcdDetector>> clones;
    ~FcdStWorlds() {
        fcd::ScopedCudaDevice guard(device);
        if (states)
            cudaFree(states);
        if (order)
            cudaFree(order);
        if (schedule.ticks)
            cudaFree(schedule.ticks);
        clones.clear();
    }
};

namespace st_worlds {
// Check the declared ranges once. Pointers may be slices of a larger allocation.
inline bool validIO(const FcdStWorldIO* io, U n, int device, U v, U vt, U ee) {
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(6u * n);
    auto add = [&](const void* p, size_t elements) {
        auto addr = reinterpret_cast<uintptr_t>(p);
        if (!p || addr % 4 || elements > (UINTPTR_MAX - addr) / 4)
            return false;
        cudaPointerAttributes a{};
        if (cudaPointerGetAttributes(&a, p) != cudaSuccess || a.type != cudaMemoryTypeDevice ||
            a.device != device)
            return false;
        ranges.emplace_back(addr, addr + 4 * elements);
        return true;
    };
    for (U i = 0; i < n; ++i) {
        const auto& x = io[i];
        if (x.max_vt < vt || x.max_ee < ee || !add(x.positions, size_t(v) * 3) || !add(x.vt_v, vt) ||
            !add(x.vt_f, vt) || !add(x.ee_a, ee) || !add(x.ee_b, ee) || !add(x.counters, 2))
            return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second)
            return false;
    return true;
}
} // namespace st_worlds

extern "C" FCD_API FcdStWorlds* fcd_cuda_create_st_worlds(const FcdDetector* prototype, uint32_t count,
                                                          const FcdStWorldIO* io) try {
    using namespace st_worlds;
    if (!prototype || !prototype->engine || !io || count == 0 || count > 65535)
        return nullptr;
    const auto& a = *prototype->engine;
    int device = -1;
    if (!a.backendReady || a.config.backend != FCD_BACKEND_ST_KNN || a.config.hash_stride != 2 ||
        !a.stReady || !a.st || !a.deviceMesh || a.stFastBudget || a.st->stRemap ||
        a.deviceMesh->ringMore || !a.mesh.vertexCount || !a.mesh.edgeCount || !a.mesh.faceCount ||
        std::max(a.mesh.vertexCount, a.mesh.edgeCount) > UINT32_MAX / fcd::CAND_STRIDE ||
        a.hashBuckets > UINT32_MAX / 2 || cudaGetDevice(&device) != cudaSuccess || device != a.deviceId ||
        !validIO(io, count, device, a.mesh.vertexCount, a.maxVtPairs, a.maxEePairs))
        return nullptr;
    auto out = std::make_unique<FcdStWorlds>();
    out->device = device;
    out->count = count;
    const auto& d = *a.deviceMesh;
    const auto& t = *a.st;
    out->compact = t.canCompactVertAdj8;
    out->top = {
        d.d_faces,     d.d_edges,    t.d_vertGraph8, t.d_faceAdj4,
        t.d_faceEdges, t.d_edgeAdj8, t.d_vertFace2,  out->compact ? t.d_vertAdj8Compact : d.d_vertAdj8};
    U tick = 0;
    fcd_core_prepare_st_step(&tick, 2, a.mesh.vertexCount, a.mesh.faceCount, a.mesh.edgeCount,
                             a.hashBuckets, a.config.query_radius, a.mesh.avgEdgeLen, a.maxVtPairs,
                             a.maxEePairs, &out->schedule.common, nullptr, nullptr);
    out->clones.reserve(count);
    std::vector<State> states;
    states.reserve(count);
    for (U i = 0; i < count; ++i) {
        std::unique_ptr<FcdDetector> clone(fcd_cuda_clone(prototype));
        if (!clone)
            return nullptr;
        const auto& m = *clone->engine;
        const auto& x = io[i];
        states.push_back({x.positions,
                          m.d_stPrevPos4,
                          m.d_stDoHashFlag,
                          m.d_stLongState,
                          m.d_stLongEdgeQueue,
                          x.counters,
                          x.vt_v,
                          x.vt_f,
                          x.ee_a,
                          x.ee_b,
                          m.d_faceHashCount,
                          m.d_faceHashSlots,
                          m.d_stFaceGeo,
                          m.d_stEdgeGeo,
                          {m.d_vtCandA, m.d_vtCandB},
                          {m.d_vtRevA, m.d_vtRevB},
                          {m.d_eeCandA, m.d_eeCandB},
                          {m.d_eeRevA, m.d_eeRevB}});
        out->clones.push_back(std::move(clone));
    }
    out->states = fcd::uploadDevice(states);
    out->order = fcd::allocDevice<U>(count);
    out->schedule.ticks = fcd::allocZeroDevice<U>(count);
    // A subsequent caller stream may be nonblocking.
    if (!out->states || !out->order || !out->schedule.ticks ||
        cudaStreamSynchronize(nullptr) != cudaSuccess)
        return nullptr;
    return out.release();
} catch (...) {
    return nullptr;
}

extern "C" FCD_API int32_t fcd_cuda_encode_st_worlds(FcdStWorlds* worlds, const uint32_t* d_reset,
                                                     cudaStream_t stream) {
    using namespace st_worlds;
    int device = -1;
    if (!worlds || !d_reset || cudaGetDevice(&device) != cudaSuccess || device != worlds->device)
        return -1;
    auto s = worlds->schedule;
    s.reset = d_reset;
    if (worlds->compact)
        submit<st::kAdjCompact>(s, worlds->top, worlds->states, worlds->count, worlds->order, stream);
    else
        submit<st::kAdjRow>(s, worlds->top, worlds->states, worlds->count, worlds->order, stream);
    return cudaGetLastError() == cudaSuccess ? 1 : -2;
}

extern "C" FCD_API void fcd_cuda_destroy_st_worlds(FcdStWorlds* worlds) { delete worlds; }
