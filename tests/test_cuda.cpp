#include <algorithm>
#include <cmath>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "fast_collision.h"
#include "fast_collision_cuda.h"

#ifndef FCD_TEST_SPATIAL_ONLY
// Test hooks exported by FastCollisionCUDA when it is built with FCD_TEST_HOOKS.
extern "C" void fcd_test_fail_grid_hash_alloc(int32_t enabled);
extern "C" uint32_t fcd_test_grid_hash_buffer_count(const FcdDetector* det);

extern "C" int32_t fcd_test_seed_ee_history(
    FcdDetector* det, const uint32_t* prev, const uint32_t* older, uint32_t count);
extern "C" int32_t fcd_test_seed_vt_history(
    FcdDetector* det, const uint32_t* prev, const uint32_t* older, uint32_t count);
// out6: mode, steps since full discovery, step index, VT budget bits, state words, virtual samples.
extern "C" int32_t fcd_test_meshlet_state(const FcdDetector* det, uint32_t* out6);
extern "C" int32_t fcd_test_meshlet_anchors(const FcdDetector* det, float* xyz);
extern "C" int32_t fcd_test_meshlet_serial_dag(FcdDetector* det, int32_t serial);
extern "C" int32_t fcd_test_meshlet_seed_vt(FcdDetector* det, uint32_t vertex, uint32_t face);
// keep: -2 = only read, -1 = clear all history, 0..3 = clear all history except this hint slot of the edge.
extern "C" int32_t fcd_test_meshlet_reverse_hints(
    FcdDetector* det, uint32_t edge, int32_t keep, uint32_t* hints4, uint32_t* reordered);
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define CHECKF(cond, fmt, ...)                                                    \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,   \
                         __VA_ARGS__);                                            \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#ifndef FCD_TEST_SPATIAL_ONLY
void makeTwoSheets(
    int n,
    float spacing,
    float zSep,
    std::vector<float>& pos,
    std::vector<uint32_t>& faces
) {
    pos.clear();
    faces.clear();
    for (int s = 0; s < 2; ++s) {
        const uint32_t base = static_cast<uint32_t>(pos.size() / 3);
        const float z = static_cast<float>(s) * zSep;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                pos.push_back(static_cast<float>(i) * spacing);
                pos.push_back(static_cast<float>(j) * spacing);
                pos.push_back(z);
            }
        }
        for (int j = 0; j < n - 1; ++j) {
            for (int i = 0; i < n - 1; ++i) {
                const uint32_t v00 = base + static_cast<uint32_t>(j * n + i);
                const uint32_t v10 = base + static_cast<uint32_t>(j * n + i + 1);
                const uint32_t v01 = base + static_cast<uint32_t>((j + 1) * n + i);
                const uint32_t v11 = base + static_cast<uint32_t>((j + 1) * n + i + 1);
                faces.push_back(v00); faces.push_back(v10); faces.push_back(v11);
                faces.push_back(v00); faces.push_back(v11); faces.push_back(v01);
            }
        }
    }
}
#endif

cudaError_t instantiateGraph(cudaGraphExec_t* exec, cudaGraph_t graph) {
#if CUDART_VERSION >= 12000
    return cudaGraphInstantiate(exec, graph, 0);
#else
    return cudaGraphInstantiate(exec, graph, nullptr, nullptr, 0);
#endif
}

struct DeviceDetectBuffers {
    float* d_pos = nullptr;
    uint32_t* d_vtV = nullptr;
    uint32_t* d_vtF = nullptr;
    uint32_t* d_ee0 = nullptr;
    uint32_t* d_ee1 = nullptr;
    uint32_t* d_counters = nullptr;

    DeviceDetectBuffers() = default;
    DeviceDetectBuffers(const DeviceDetectBuffers&) = delete;
    DeviceDetectBuffers& operator=(const DeviceDetectBuffers&) = delete;

    bool alloc(const std::vector<float>& pos, uint32_t maxVt, uint32_t maxEe) {
        if (cudaMalloc(reinterpret_cast<void**>(&d_pos), pos.size() * sizeof(float)) != cudaSuccess) return false;
        if (cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        if (cudaMalloc(reinterpret_cast<void**>(&d_vtV), static_cast<size_t>(maxVt) * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(reinterpret_cast<void**>(&d_vtF), static_cast<size_t>(maxVt) * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(reinterpret_cast<void**>(&d_ee0), static_cast<size_t>(maxEe) * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(reinterpret_cast<void**>(&d_ee1), static_cast<size_t>(maxEe) * sizeof(uint32_t)) != cudaSuccess) return false;
        if (cudaMalloc(reinterpret_cast<void**>(&d_counters), 2u * sizeof(uint32_t)) != cudaSuccess) return false;
        return true;
    }

    void freeAll() {
        cudaFree(d_counters); d_counters = nullptr;
        cudaFree(d_ee1);      d_ee1 = nullptr;
        cudaFree(d_ee0);      d_ee0 = nullptr;
        cudaFree(d_vtF);      d_vtF = nullptr;
        cudaFree(d_vtV);      d_vtV = nullptr;
        cudaFree(d_pos);      d_pos = nullptr;
    }

    ~DeviceDetectBuffers() {
        freeAll();
    }
};

#ifndef FCD_TEST_SPATIAL_ONLY
// Grid Hash keeps four contacts per query even in a wider BVH8 build.
// Ties can change which partners survive, but not the number of occupied slots.
uint32_t countTop4(const std::vector<uint32_t>& owners, uint32_t count, uint32_t ownerCount) {
    if (count > owners.size()) {
        CHECK(false, "BVH8 count exceeds pair capacity");
        return 0;
    }
    std::vector<uint32_t> slots(ownerCount);
    uint32_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (owners[i] >= ownerCount) {
            CHECK(false, "BVH8 returned an out-of-range owner");
            return 0;
        }
        if (++slots[owners[i]] <= 4u) ++total;
    }
    return total;
}

FcdDetectStats measureFreshBvh8(
    const std::vector<float>& pos,
    const std::vector<uint32_t>& faces,
    float qR,
    FcdDetectStats* top4 = nullptr
) {
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_BVH8, qR, &cfg);
    FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
    CHECK(det != nullptr, "reference bvh8 create failed");
    FcdDetectStats stats{};
    if (det) {
        if (top4) {
            uint32_t maxVt = 0, maxEe = 0;
            fcd_get_pair_capacity(det, &maxVt, &maxEe);
            std::vector<uint32_t> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);
            CHECK(fcd_detect(det, pos.data(), qR, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stats) == 0,
                  "reference bvh8 detect failed");
            top4->vt_count = countTop4(vtV, stats.vt_count, nv);
            top4->ee_count = countTop4(ee0, stats.ee_count, fcd_edge_count(det));
        } else {
            CHECK(fcd_detect(det, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &stats) == 0,
                  "reference bvh8 detect failed");
        }
        fcd_destroy(det);
    }
    return stats;
}
#endif

void makeMidEdgeCrossing(float gap, std::vector<float>& pos, std::vector<uint32_t>& faces) {
    pos = {-0.024f, -0.001f, 0.0f, 0.024f, -0.001f, 0.0f,
           -0.024f, 0.001f, 0.0f, -0.001f, -0.024f, gap,
           -0.001f, 0.024f, gap, 0.001f, -0.024f, gap};
    faces = {0u, 1u, 2u, 3u, 4u, 5u};
}

#ifdef FCD_ST_KNN_SLOTS
constexpr uint32_t kMeshletSlots = FCD_ST_KNN_SLOTS;
#else
constexpr uint32_t kMeshletSlots = 4u;
#endif
#ifdef FCD_EE_BOTH_SIDES
constexpr bool kBothSides = true;
#else
constexpr bool kBothSides = false;
#endif
constexpr uint32_t kCrossingPairs = kBothSides ? 8u : 4u;

bool validSpatialPair(uint32_t a, uint32_t b, uint32_t ne) {
    return a < ne && b < ne && (kBothSides ? a != b : a < b);
}

void testMeshletSpatialDiscovery() {
    std::printf("[test] opt-in meshlet spatial cold crossing, closing fold, reset, switch, Graph\n");
    constexpr float radius = 0.0075f;
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeMidEdgeCrossing(0.001f, pos, faces);
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
    CHECK(cfg.meshlet_high_recall == 0u, "meshlet spatial default changed");
    cfg.meshlet_high_recall = 2u;
    FcdDetector* det = fcd_create(pos.data(), 6u, faces.data(), 2u, &cfg);
    CHECK(det != nullptr, "spatial detector creation failed");
    if (!det) return;
    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    std::vector<uint32_t> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);
    auto run = [&](float gap) {
        makeMidEdgeCrossing(gap, pos, faces);
        FcdDetectStats stats{};
        CHECK(fcd_detect(det, pos.data(), radius, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stats) == 0,
              "spatial detect failed");
        for (uint32_t i = 0u; i < stats.ee_count; ++i) {
            CHECK(validSpatialPair(ee0[i], ee1[i], 6u), "spatial EE owner/index invalid");
            for (uint32_t j = 0u; j < i; ++j) {
                CHECK(ee0[i] != ee0[j] || ee1[i] != ee1[j], "spatial EE duplicate");
            }
        }
        return stats.ee_count;
    };
    CHECK(run(0.001f) == kCrossingPairs, "cold mid-edge crossing missed");
    fcd_reset(det);
    CHECK(run(0.013f) == 0u, "separated fold emitted EE pairs");
    for (int i = 1; i <= 30; ++i) {
        const uint32_t count = run(0.013f - 0.0004f * static_cast<float>(i));
        if (i == 30) CHECK(count == kCrossingPairs, "slow closing fold missed");
    }
    fcd_reset(det);
    CHECK(run(0.001f) == kCrossingPairs, "reset did not restore cold discovery");
    fcd_set_backend(det, FCD_BACKEND_BVH8);
    CHECK(run(0.001f) == kCrossingPairs, "mode switch to BVH8 failed");
    fcd_set_backend(det, FCD_BACKEND_MESHLET_KNN);
    CHECK(run(0.001f) == kCrossingPairs, "mode switch back to spatial failed");

    DeviceDetectBuffers buf;
    CHECK(buf.alloc(pos, maxVt, maxEe), "spatial Graph buffers failed");
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "spatial Graph stream failed");
    if (stream && buf.d_pos) {
        fcd_reset(det);
        cudaGraph_t graph = nullptr;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
              "spatial Graph begin capture failed");
        const int32_t encoded = fcd_cuda_encode_detect(det, buf.d_pos, radius, buf.d_vtV, buf.d_vtF,
                                                       buf.d_ee0, buf.d_ee1, buf.d_counters, 0u, 0u, stream);
        CHECK(encoded == 1, "spatial Graph encode failed");
        CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr,
              "spatial Graph end capture failed");
        if (graph) {
            cudaGraphExec_t exec = nullptr;
            CHECK(instantiateGraph(&exec, graph) == cudaSuccess && exec != nullptr,
                  "spatial Graph instantiate failed");
            if (exec) {
                for (int i = 0; i < 3; ++i) {
                    CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "spatial Graph replay failed");
                    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "spatial Graph sync failed");
                    uint32_t counts[2] = {};
                    CHECK(cudaMemcpy(counts, buf.d_counters, sizeof(counts), cudaMemcpyDeviceToHost) == cudaSuccess,
                          "spatial Graph counters read failed");
                    CHECK(counts[1] == kCrossingPairs, "spatial Graph EE crossing missed");
                }
                cudaGraphExecDestroy(exec);
            }
            cudaGraphDestroy(graph);
        }
    }
    if (stream) cudaStreamDestroy(stream);
    fcd_destroy(det);
}

void testMeshletSpatialDenseEmission() {
    std::printf("[test] CUDA meshlet spatial emits all dense EE slots on discovery and reuse\n");
    constexpr float radius = 0.005f;
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    // Separate triangles share no vertices. Their long base edges and endpoint
    // edges give the first base edge more than eight valid nearby EE targets.
    for (uint32_t i = 0u; i < 7u; ++i) {
        const uint32_t base = static_cast<uint32_t>(pos.size() / 3u);
        const float z = 0.0003f * static_cast<float>(i);
        pos.insert(pos.end(), {0.0f, 0.0f, z, 0.02f, 0.0f, z, 0.01f, 0.02f, z});
        faces.insert(faces.end(), {base, base + 1u, base + 2u});
    }
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3u);
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
    cfg.meshlet_high_recall = 2u;
    FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), 7u, &cfg);
    CHECK(det != nullptr, "dense spatial detector creation failed");
    if (!det) return;

    uint32_t vtCap = 0u, eeCap = 0u;
    fcd_get_pair_capacity(det, &vtCap, &eeCap);
    const uint32_t ne = fcd_edge_count(det);
    std::vector<uint32_t> edges(static_cast<size_t>(ne) * 2u);
    fcd_get_edges(det, edges.data());
    uint32_t queryEdge = UINT32_MAX;
    for (uint32_t e = 0u; e < ne; ++e) {
        if ((edges[2u * e] == 0u && edges[2u * e + 1u] == 1u) ||
            (edges[2u * e] == 1u && edges[2u * e + 1u] == 0u)) queryEdge = e;
    }
    CHECK(queryEdge < ne, "dense spatial query edge missing");
    std::vector<uint32_t> vtV(vtCap), vtF(vtCap), ee0(eeCap), ee1(eeCap);
    for (int step = 0; step < 2; ++step) {
        FcdDetectStats st{};
        CHECK(fcd_detect(det, pos.data(), radius, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &st) == 0,
              "dense spatial detect failed");
        uint32_t ownedVt = 0u;
        for (uint32_t i = 0u; i < st.vt_count; ++i) {
            CHECK(vtV[i] < nv && vtF[i] < faces.size() / 3u, "dense spatial VT index invalid");
            for (uint32_t j = 0u; j < i; ++j) {
                CHECK(vtV[i] != vtV[j] || vtF[i] != vtF[j], "dense spatial VT duplicate");
            }
            if (vtV[i] == 0u) ++ownedVt;
        }
        uint32_t owned = 0u;
        for (uint32_t i = 0u; i < st.ee_count; ++i) {
            CHECK(validSpatialPair(ee0[i], ee1[i], ne), "dense spatial EE owner/index invalid");
            for (uint32_t j = 0u; j < i; ++j) {
                CHECK(ee0[i] != ee0[j] || ee1[i] != ee1[j], "dense spatial EE duplicate");
            }
            if (ee0[i] == queryEdge) ++owned;
        }
        CHECKF(ownedVt == std::min(kMeshletSlots, 6u), "dense spatial K=%u emitted %u VT slots at step %d",
               kMeshletSlots, ownedVt, step);
        CHECKF(owned == kMeshletSlots, "dense spatial K=%u emitted %u EE slots at step %d",
               kMeshletSlots, owned, step);
    }
    fcd_destroy(det);
}

#ifdef FCD_EE_BOTH_SIDES
// More than K separated triangles cross the same low-ID edge. Each crossing
// must remain visible from its own owner even when the low edge is full.
void testMeshletSpatialReverseOwners() {
    constexpr uint32_t targets = 10u;
    std::vector<float> pos = {-0.06f, 0, 0, 0.06f, 0, 0, 0, 0.15f, 0};
    std::vector<uint32_t> faces = {0, 1, 2};
    for (uint32_t i = 0; i < targets; ++i) {
        const float x = 0.01f * (float(i) - 4.5f);
        const uint32_t v = 3u + 3u * i;
        pos.insert(pos.end(), {x, -0.01f, 0.001f, x, 0.01f, 0.001f, x + 0.001f, 0.01f, 0.001f});
        faces.insert(faces.end(), {v, v + 1u, v + 2u});
    }
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, 0.003f, &cfg);
    cfg.meshlet_high_recall = 2u;
    FcdDetector* det = fcd_create(pos.data(), 3u * (targets + 1u), faces.data(), targets + 1u, &cfg);
    CHECK(det != nullptr, "reverse-owner detector creation failed");
    if (!det) return;
    uint32_t vtCap = 0, eeCap = 0;
    fcd_get_pair_capacity(det, &vtCap, &eeCap);
#if defined(FCD_BVH_TOP_K) && FCD_BVH_TOP_K == 16
    CHECK(vtCap == 3u * (targets + 1u) * 16u, "expected BVH8 K=16 shared capacity");
#endif
    const uint32_t ne = fcd_edge_count(det);
    std::vector<uint32_t> edges(ne * 2u), a(eeCap), b(eeCap);
    fcd_get_edges(det, edges.data());
    auto baseEdge = [&](uint32_t v) {
        for (uint32_t e = 0; e < ne; ++e) {
            if (std::min(edges[2*e], edges[2*e+1]) == v &&
                std::max(edges[2*e], edges[2*e+1]) == v + 1u) return e;
        }
        return ne;
    };
    const uint32_t low = baseEdge(0);
    for (int step = 0; step < 2; ++step) {
        FcdDetectStats st{};
        CHECK(fcd_detect(det, pos.data(), cfg.query_radius, nullptr, nullptr, a.data(), b.data(), &st) == 0,
              "reverse-owner detection failed");
        CHECK(st.ee_count <= eeCap, "reverse-owner EE count exceeds capacity");
        if (st.ee_count > eeCap) break;
        CHECKF(std::count(a.begin(), a.begin() + st.ee_count, low) == kMeshletSlots,
               "low edge did not fill K=%u slots at step %d", kMeshletSlots, step);
        for (uint32_t i = 1; i <= targets; ++i) {
            const uint32_t high = baseEdge(3u * i);
            CHECK(low < high && high < ne, "unexpected crossing edge ID");
            uint32_t hits = 0;
            for (uint32_t j = 0; j < st.ee_count; ++j)
                if (a[j] == high && b[j] == low) ++hits;
            CHECKF(hits == 1u, "reverse pair (%u,%u) occurred %u times at step %d", high, low, hits, step);
        }
    }
    fcd_destroy(det);
}
#endif

#ifndef FCD_TEST_SPATIAL_ONLY
void testCudaGraphCaptureAllBackends() {
    std::printf("[test] CUDA Graph capture across all 4 backends\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");

    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(16, 0.01f, 0.004f, pos, faces);
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    const float qR = 0.01f;

    FcdDetectStats gridRef{};
    const FcdDetectStats refStats = measureFreshBvh8(pos, faces, qR, &gridRef);
    CHECKF(refStats.vt_count > 0u && refStats.ee_count > 0u,
           "expected non-zero reference contacts, got (%u, %u)", refStats.vt_count, refStats.ee_count);

    const FcdBackend backends[] = {
        FCD_BACKEND_ST_KNN, FCD_BACKEND_BVH8, FCD_BACKEND_GRID_HASH, FCD_BACKEND_MESHLET_KNN
    };
    const char* names[] = { "st-knn", "bvh8", "grid-hash", "meshlet-knn" };

    // Also capture ST-kNN and BVH8 immediately after first selecting them on a
    // grid-only detector. A reset before selection must skip absent workspaces.
    // The seventh capture uses a clone whose source dies before replay.
    for (int i = 0; i < 7; ++i) {
        const bool clone = i == 6;
        const int b = clone ? 0 : i % 4;
        const bool switched = !clone && i >= 4;
        (void)cudaGetLastError();
        FcdConfig cfg{};
        fcd_default_config(switched ? FCD_BACKEND_GRID_HASH : backends[b], qR, &cfg);
        FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
        CHECKF(det != nullptr, "%s create failed", names[b]);
        if (!det) continue;
        FcdDetector* source = nullptr;
        if (clone) {
            source = det;
            det = fcd_cuda_clone(source);
            CHECK(det != nullptr, "clone before first encode failed");
            if (!det) { fcd_destroy(source); continue; }
            fcd_reset(det);
        }
        if (switched) {
            fcd_reset(det);
            fcd_set_backend(det, backends[b]);
        }

        uint32_t maxVt = 0u, maxEe = 0u;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        DeviceDetectBuffers buf;
        CHECKF(buf.alloc(pos, maxVt, maxEe), "%s buffer alloc failed", names[b]);

        cudaStream_t stream = nullptr;
        CHECKF(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
               "%s stream create failed", names[b]);

        (void)cudaGetLastError();
        cudaError_t eBegin = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        int32_t rc = fcd_cuda_encode_detect(
            det, buf.d_pos, qR, buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
            buf.d_counters, 0u, 0u, stream
        );
        cudaGraph_t graph = nullptr;
        cudaError_t eEnd = cudaStreamEndCapture(stream, &graph);

        CHECKF(eBegin == cudaSuccess, "%s beginCapture failed: %s", names[b], cudaGetErrorString(eBegin));
        CHECKF(rc == 1, "%s encode_detect in capture returned %d (expected 1)", names[b], rc);
        CHECKF(eEnd == cudaSuccess && graph != nullptr, "%s endCapture failed: %s",
               names[b], cudaGetErrorString(eEnd));

        fcd_destroy(source);
        if (graph) {
            cudaGraphExec_t exec = nullptr;
            cudaError_t eInst = instantiateGraph(&exec, graph);
            CHECKF(eInst == cudaSuccess && exec != nullptr, "%s graph instantiate failed: %s",
                   names[b], cudaGetErrorString(eInst));
            if (exec) {
                // Host-side temporal state (stepCounter/parity) freezes at capture time,
                // so repeated replays deterministically reproduce the recorded step-0 frame.
                for (int r = 0; r < 3; ++r) {
                    cudaError_t eLaunch = cudaGraphLaunch(exec, stream);
                    CHECKF(eLaunch == cudaSuccess, "%s graph launch %d failed: %s",
                           names[b], r, cudaGetErrorString(eLaunch));
                }
                CHECKF(cudaStreamSynchronize(stream) == cudaSuccess, "%s stream sync failed", names[b]);
                uint32_t hCnt[2] = { 0u, 0u };
                CHECKF(cudaMemcpy(hCnt, buf.d_counters, sizeof(hCnt), cudaMemcpyDeviceToHost) == cudaSuccess,
                       "%s counter readback failed", names[b]);
                if (backends[b] == FCD_BACKEND_ST_KNN) {
                    CHECKF(hCnt[0] * 100u >= refStats.vt_count * 95u && hCnt[1] * 100u >= refStats.ee_count * 95u,
                           "%s graph replay counts (%u, %u) below 95%% of ref (%u, %u)",
                           names[b], hCnt[0], hCnt[1], refStats.vt_count, refStats.ee_count);
                } else {
                    const auto& ref = backends[b] == FCD_BACKEND_GRID_HASH ? gridRef : refStats;
                    CHECKF(hCnt[0] == ref.vt_count && hCnt[1] == ref.ee_count,
                           "%s graph replay counts (%u, %u) != ref (%u, %u)",
                           names[b], hCnt[0], hCnt[1], ref.vt_count, ref.ee_count);
                }
                cudaGraphExecDestroy(exec);
            }
            cudaGraphDestroy(graph);
        }

        cudaStreamDestroy(stream);
        FcdDetectStats host{};
        CHECK(fcd_detect(det, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &host) == 0 &&
              host.vt_count && host.ee_count, "first host detection after graph replay failed");
        fcd_destroy(det);
    }
}

void testCudaGraphAfterSetBackendAndRebuildGuard() {
    std::printf("[test] CUDA Graph capture after fcd_set_backend(MESHLET_KNN) and rebuild guard\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");

    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(16, 0.01f, 0.004f, pos, faces);
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    const float qR = 0.01f;

    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_ST_KNN, qR, &cfg);
    FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
    CHECK(det != nullptr, "st-knn create failed");
    if (!det) return;

    // Runtime switch to meshlet-knn must pre-build MeshletKnnCuda so capture succeeds immediately.
    fcd_set_backend(det, FCD_BACKEND_MESHLET_KNN);

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    DeviceDetectBuffers buf;
    CHECK(buf.alloc(pos, maxVt, maxEe), "buffer alloc failed");

    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream create failed");

    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "beginCapture failed");
    int32_t rc = fcd_cuda_encode_detect(
        det, buf.d_pos, qR, buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
        buf.d_counters, 0u, 0u, stream
    );
    cudaGraph_t graph = nullptr;
    cudaError_t eEnd = cudaStreamEndCapture(stream, &graph);
    CHECKF(rc == 1, "encode_detect after set_backend returned %d (expected 1)", rc);
    CHECKF(eEnd == cudaSuccess && graph != nullptr, "endCapture after set_backend failed: %s",
           cudaGetErrorString(eEnd));
    if (graph) {
        cudaGraphExec_t exec = nullptr;
        CHECK(instantiateGraph(&exec, graph) == cudaSuccess, "instantiate failed");
        if (exec) {
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "launch failed");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync failed");
            uint32_t hCnt[2] = { 0u, 0u };
            CHECK(cudaMemcpy(hCnt, buf.d_counters, sizeof(hCnt), cudaMemcpyDeviceToHost) == cudaSuccess, "memcpy failed");
            CHECK(hCnt[0] > 0u && hCnt[1] > 0u, "expected contacts after set_backend graph replay");
            cudaGraphExecDestroy(exec);
        }
        cudaGraphDestroy(graph);
    }

    // Passing a radius > 1.5x builtRadius inside capture must fail cleanly (-1) without poisoning capture.
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "beginCapture(2) failed");
    int32_t rcRebuildInCapture = fcd_cuda_encode_detect(
        det, buf.d_pos, qR * 2.0f, buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
        buf.d_counters, 0u, 0u, stream
    );
    cudaGraph_t emptyGraph = nullptr;
    cudaError_t eEnd2 = cudaStreamEndCapture(stream, &emptyGraph);
    CHECKF(rcRebuildInCapture < 0, "expected rebuild during capture to return <0, got %d", rcRebuildInCapture);
    CHECKF(eEnd2 == cudaSuccess, "capture should remain unpoisoned on clean reject, got: %s",
           cudaGetErrorString(eEnd2));
    if (emptyGraph) cudaGraphDestroy(emptyGraph);

    // Non-capturing call with 2.0x radius must still succeed and rebuild cleanly on stream.
    int32_t rcRebuildOut = fcd_cuda_encode_detect(
        det, buf.d_pos, qR * 2.0f, buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
        buf.d_counters, 0u, 0u, stream
    );
    CHECKF(rcRebuildOut == 1, "expected non-capturing 2x rebuild to return 1, got %d", rcRebuildOut);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync after 2x rebuild failed");

    // Switching away to BVH8 while mesh moves closer, then switching back to MESHLET_KNN must reset stale caches.
    std::vector<float> farPos, closePos;
    std::vector<uint32_t> faces2;
    makeTwoSheets(8, 0.02f, 0.020f, farPos, faces2);
    makeTwoSheets(8, 0.02f, 0.004f, closePos, faces2);
    FcdConfig cfg2{};
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, 0.007f, &cfg2);
    FcdDetector* det2 = fcd_create(farPos.data(), static_cast<uint32_t>(farPos.size() / 3),
                                   faces2.data(), static_cast<uint32_t>(faces2.size() / 3), &cfg2);
    CHECK(det2 != nullptr, "det2 create failed");
    if (det2) {
        FcdDetectStats sFar{}, sBvh{}, sBack{};
        CHECK(fcd_detect(det2, farPos.data(), 0.007f, nullptr, nullptr, nullptr, nullptr, &sFar) == 0, "sFar failed");
        CHECK(sFar.vt_count == 0u && sFar.ee_count == 0u, "expected 0 contacts when far");
        fcd_set_backend(det2, FCD_BACKEND_BVH8);
        CHECK(fcd_detect(det2, closePos.data(), 0.007f, nullptr, nullptr, nullptr, nullptr, &sBvh) == 0, "sBvh failed");
        CHECK(sBvh.vt_count > 0u && sBvh.ee_count > 0u, "expected contacts on bvh8 close");
        fcd_set_backend(det2, FCD_BACKEND_MESHLET_KNN);
        CHECK(fcd_detect(det2, closePos.data(), 0.007f, nullptr, nullptr, nullptr, nullptr, &sBack) == 0, "sBack failed");
        CHECKF(sBack.vt_count == sBvh.vt_count && sBack.ee_count == sBvh.ee_count,
               "meshlet-knn after backend switch-back (%u, %u) != bvh8 (%u, %u)",
               sBack.vt_count, sBack.ee_count, sBvh.vt_count, sBvh.ee_count);
        fcd_destroy(det2);
    }

    cudaStreamDestroy(stream);
    fcd_destroy(det);
}

void testMeshletQueryRadiusIncreaseAndCapture() {
    std::printf("[test] CUDA meshlet-knn query_radius increase (1.0x -> 1.4x) and rebuilds\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");

    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(8, 0.02f, 0.006f, pos, faces); // 6mm separation
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);

    FcdConfig cfgMk{};
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, 0.005f, &cfgMk);
    FcdDetector* detMk = fcd_create(pos.data(), nv, faces.data(), nf, &cfgMk);
    CHECK(detMk != nullptr, "meshlet-knn detector create failed");
    if (!detMk) return;

    // Fresh exact BVH8 reference counts per distinct query radius.
    const FcdDetectStats ref005 = measureFreshBvh8(pos, faces, 0.005f);
    const FcdDetectStats ref007 = measureFreshBvh8(pos, faces, 0.007f);
    const FcdDetectStats ref010 = measureFreshBvh8(pos, faces, 0.010f);
    CHECK(ref005.vt_count == 0u && ref005.ee_count == 0u, "expected 0 ref contacts at qR=0.005");
    CHECK(ref007.vt_count > 0u && ref007.ee_count > 0u, "expected >0 ref contacts at qR=0.007");
    CHECK(ref010.vt_count >= ref007.vt_count, "expected >= contacts at qR=0.010");

    // Step 0: 0.005 (0 contacts), Steps 1..6: 0.007 (1.4x, within [0.67x, 1.5x] -> must reset & find all contacts),
    // Steps 7..8: 0.005 (back down -> 0 contacts), Step 9: 0.010 (2.0x rebuild), Step 10: 0.005 (0.5x shrink rebuild).
    const float radii[] = {
        0.005f, 0.007f, 0.007f, 0.007f, 0.007f, 0.007f, 0.007f,
        0.005f, 0.005f, 0.010f, 0.005f
    };
    const FcdDetectStats refs[] = {
        ref005, ref007, ref007, ref007, ref007, ref007, ref007,
        ref005, ref005, ref010, ref005
    };
    const int nSteps = static_cast<int>(sizeof(radii) / sizeof(radii[0]));
    for (int step = 0; step < nSteps; ++step) {
        FcdDetectStats sm{};
        CHECKF(fcd_detect(detMk, pos.data(), radii[step], nullptr, nullptr, nullptr, nullptr, &sm) == 0,
               "meshlet-knn detect failed at step %d", step);
        CHECKF(sm.vt_count == refs[step].vt_count && sm.ee_count == refs[step].ee_count,
               "step %d (qR=%.4f): meshlet-knn=(%u,%u) != bvh8=(%u,%u)",
               step, radii[step], sm.vt_count, sm.ee_count, refs[step].vt_count, refs[step].ee_count);
    }

    // Also verify radius increase 0.005 -> 0.007 inside CUDA Graph capture (async reset path is capturable).
    fcd_reset(detMk);
    FcdDetectStats sm0{};
    CHECK(fcd_detect(detMk, pos.data(), 0.005f, nullptr, nullptr, nullptr, nullptr, &sm0) == 0, "step0 failed");
    CHECK(sm0.vt_count == 0u && sm0.ee_count == 0u, "expected 0 contacts at qR=0.005");

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(detMk, &maxVt, &maxEe);
    DeviceDetectBuffers buf;
    CHECK(buf.alloc(pos, maxVt, maxEe), "buf alloc failed");
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream create failed");

    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "beginCapture failed");
    int32_t rc = fcd_cuda_encode_detect(
        detMk, buf.d_pos, 0.007f, buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
        buf.d_counters, 0u, 0u, stream
    );
    cudaGraph_t graph = nullptr;
    cudaError_t eEnd = cudaStreamEndCapture(stream, &graph);
    CHECKF(rc == 1 && eEnd == cudaSuccess && graph != nullptr,
           "radius-increase reset inside capture failed: rc=%d, err=%s", rc, cudaGetErrorString(eEnd));
    if (graph) {
        cudaGraphExec_t exec = nullptr;
        CHECK(instantiateGraph(&exec, graph) == cudaSuccess, "instantiate failed");
        if (exec) {
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "launch failed");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync failed");
            uint32_t hCnt[2] = { 0u, 0u };
            CHECK(cudaMemcpy(hCnt, buf.d_counters, sizeof(hCnt), cudaMemcpyDeviceToHost) == cudaSuccess, "memcpy failed");
            CHECKF(hCnt[0] == ref007.vt_count && hCnt[1] == ref007.ee_count,
                   "captured radius-increase counts (%u, %u) != bvh8 (%u, %u)",
                   hCnt[0], hCnt[1], ref007.vt_count, ref007.ee_count);
            cudaGraphExecDestroy(exec);
        }
        cudaGraphDestroy(graph);
    }

    cudaStreamDestroy(stream);
    fcd_destroy(detMk);
}

// A radius jump rebuilds the meshlet engine on the caller's stream. The rebuilt buffers must be filled before the
// first search, so it returns the same pairs as a detector created at that radius.
void testMeshletRebuildOnNonBlockingStream() {
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(40, 0.01f, 0.004f, pos, faces);
    const uint32_t vCount = static_cast<uint32_t>(pos.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const float smallR = 0.003f, qR = 0.0075f;
    cudaStream_t stream = nullptr;
    float* dPos = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream create failed");
    CHECK(cudaMalloc(reinterpret_cast<void**>(&dPos), pos.size() * sizeof(float)) == cudaSuccess, "position alloc failed");
    CHECK(cudaMemcpy(dPos, pos.data(), pos.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
          "position upload failed");

    const auto firstSearch = [&](float createR) {
        std::vector<std::pair<uint32_t, uint32_t>> pairs[2];
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_MESHLET_KNN, createR, &cfg);
        FcdDetector* det = fcd_create(pos.data(), vCount, faces.data(), fCount, &cfg);
        CHECK(det != nullptr, "meshlet create failed");
        if (!det) return std::make_pair(pairs[0], pairs[1]);
        uint32_t cap[2] = {0u, 0u}, counts[2] = {0u, 0u};
        fcd_get_pair_capacity(det, &cap[0], &cap[1]);
        uint32_t* d[5] = {};
        for (uint32_t i = 0u; i < 5u; ++i) {
            const size_t n = i < 4u ? cap[i / 2u] : 16u;
            CHECK(cudaMalloc(reinterpret_cast<void**>(&d[i]), n * sizeof(uint32_t)) == cudaSuccess, "pair alloc failed");
        }
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "device sync failed");
        CHECK(fcd_cuda_encode_detect(det, dPos, qR, d[0], d[1], d[2], d[3], d[4], 0u, 0u, stream) == 1, "encode failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "stream sync failed");
        cudaMemcpy(counts, d[4], sizeof(counts), cudaMemcpyDeviceToHost);
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t n = std::min(counts[k], cap[k]);
            std::vector<uint32_t> a(n), b(n);
            cudaMemcpy(a.data(), d[2u * k], n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), d[2u * k + 1u], n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            for (uint32_t i = 0u; i < n; ++i) pairs[k].emplace_back(a[i], b[i]);
            std::sort(pairs[k].begin(), pairs[k].end());
        }
        for (uint32_t* p : d) cudaFree(p);
        fcd_destroy(det);
        return std::make_pair(pairs[0], pairs[1]);
    };

    const auto want = firstSearch(qR);
    CHECK(!want.first.empty() && !want.second.empty(), "two sheets within the radius must give VT and EE pairs");
    uint32_t wrong = 0u;
    for (uint32_t i = 0u; i < 5u; ++i) wrong += firstSearch(smallR) != want;
    CHECKF(wrong == 0u, "%u of 5 searches after a rebuild differ from a fresh detector", wrong);
    cudaFree(dPos);
    cudaStreamDestroy(stream);
}

void testMultiGpuDeviceIsolation() {
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount < 2) {
        std::printf("[test] Multi-GPU fcd_cuda_set_device isolation: SKIP (need >= 2 GPUs, found %d)\n", devCount);
        return;
    }
    std::printf("[test] Multi-GPU fcd_cuda_set_device isolation (%d GPUs)\n", devCount);

    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(48, 0.01f, 0.004f, pos, faces);
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    const float qR = 0.01f;

    FcdConfig cfgSt{}, cfgMk{};
    fcd_default_config(FCD_BACKEND_ST_KNN, qR, &cfgSt);
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, qR, &cfgMk);

    // Warm up primary contexts AND lazily loaded CUDA modules on GPU 0 before sampling free VRAM,
    // so module residency is not miscounted as a detector VRAM leak.
    CHECK(fcd_cuda_set_device(0) == 0, "set_device(0) warm-up failed");
    {
        FcdDetector* warmSt = fcd_create(pos.data(), nv, faces.data(), nf, &cfgSt);
        FcdDetector* warmMk = fcd_create(pos.data(), nv, faces.data(), nf, &cfgMk);
        CHECK(warmSt != nullptr && warmMk != nullptr, "GPU 0 warm-up create failed");
        FcdDetectStats ws{};
        if (warmSt) CHECK(fcd_detect(warmSt, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &ws) == 0, "warmSt failed");
        if (warmMk) CHECK(fcd_detect(warmMk, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &ws) == 0, "warmMk failed");
        fcd_destroy(warmSt);
        fcd_destroy(warmMk);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "GPU 0 warm-up sync failed");
    }
    CHECK(fcd_cuda_set_device(1) == 0, "set_device(1) warm-up failed");
    CHECK(cudaFree(nullptr) == cudaSuccess, "init ctx 1 failed");

    CHECK(fcd_cuda_set_device(0) == 0, "set_device(0) failed");
    size_t free0Before = 0, total0 = 0;
    CHECK(cudaMemGetInfo(&free0Before, &total0) == cudaSuccess, "cudaMemGetInfo before failed");

    FcdDetector* det0St = fcd_create(pos.data(), nv, faces.data(), nf, &cfgSt);
    FcdDetector* det0Mk = fcd_create(pos.data(), nv, faces.data(), nf, &cfgMk);
    CHECK(det0St != nullptr && det0Mk != nullptr, "GPU 0 detector create failed");
    if (!det0St || !det0Mk) {
        fcd_destroy(det0St);
        fcd_destroy(det0Mk);
        return;
    }

    size_t free0AfterCreate = 0;
    CHECK(cudaMemGetInfo(&free0AfterCreate, &total0) == cudaSuccess, "cudaMemGetInfo after create failed");
    CHECK(free0AfterCreate < free0Before, "expected GPU 0 free VRAM to decrease after creating GPU 0 detectors");

    FcdDetectStats baseSt{}, baseMk{};
    CHECK(fcd_detect(det0St, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &baseSt) == 0, "base st detect failed");
    CHECK(fcd_detect(det0Mk, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &baseMk) == 0, "base mk detect failed");
    CHECK(baseSt.vt_count > 0u && baseMk.vt_count > 0u, "expected baseline contacts on GPU 0");

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det0Mk, &maxVt, &maxEe);
    DeviceDetectBuffers gpu0Buf;
    CHECK(gpu0Buf.alloc(pos, maxVt, maxEe), "GPU 0 buffer alloc failed");
    cudaStream_t stream0 = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream0, cudaStreamNonBlocking) == cudaSuccess, "stream0 create failed");

    // Switch active device to GPU 1 using the public API and create a second detector there.
    CHECK(fcd_cuda_set_device(1) == 0, "set_device(1) failed");
    FcdDetector* wrong = fcd_cuda_clone(det0St);
    CHECK(!wrong, "cross-device clone must be rejected");
    fcd_destroy(wrong);
    int active = -1;
    CHECK(cudaGetDevice(&active) == cudaSuccess && active == 1, "clone changed active device");
    FcdDetector* det1 = fcd_create(pos.data(), nv, faces.data(), nf, &cfgSt);
    CHECK(det1 != nullptr, "GPU 1 detector create failed");

    auto checkCurrentDevIs1 = [](const char* where) {
        int cur = -1;
        CHECKF(cudaGetDevice(&cur) == cudaSuccess && cur == 1,
               "%s changed active CUDA device (expected 1, got %d)", where, cur);
    };

    // 1) fcd_detect on GPU 0 detectors while GPU 1 is active
    (void)cudaGetLastError();
    FcdDetectStats crossSt{}, crossMk{};
    CHECK(fcd_detect(det0St, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &crossSt) == 0,
          "fcd_detect(det0St) while on GPU 1 failed");
    // ST-kNN uses a lossy atomic hash + JFA, so step 1 can differ slightly from step 0.
    CHECKF(crossSt.vt_count * 100u >= baseSt.vt_count * 95u && crossSt.ee_count * 100u >= baseSt.ee_count * 95u,
           "cross-device st-knn counts (%u,%u) below 95%% of base (%u,%u)",
           crossSt.vt_count, crossSt.ee_count, baseSt.vt_count, baseSt.ee_count);
    checkCurrentDevIs1("fcd_detect(det0St)");

    CHECK(fcd_detect(det0Mk, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &crossMk) == 0,
          "fcd_detect(det0Mk) while on GPU 1 failed");
    CHECKF(crossMk.vt_count == baseMk.vt_count && crossMk.ee_count == baseMk.ee_count,
           "cross-device meshlet-knn counts (%u,%u) != base (%u,%u)",
           crossMk.vt_count, crossMk.ee_count, baseMk.vt_count, baseMk.ee_count);
    checkCurrentDevIs1("fcd_detect(det0Mk)");

    // 2) fcd_cuda_encode_detect on GPU 0 detector + GPU 0 stream while GPU 1 is active
    int32_t encRc = fcd_cuda_encode_detect(
        det0Mk, gpu0Buf.d_pos, qR, gpu0Buf.d_vtV, gpu0Buf.d_vtF,
        gpu0Buf.d_ee0, gpu0Buf.d_ee1, gpu0Buf.d_counters, 0u, 0u, stream0
    );
    CHECKF(encRc == 1, "fcd_cuda_encode_detect(det0Mk) while on GPU 1 returned %d", encRc);
    checkCurrentDevIs1("fcd_cuda_encode_detect(det0Mk)");

    // 3) fcd_set_backend(det0St, MESHLET_KNN) while GPU 1 is active must allocate meshletKnn on GPU 0
    fcd_set_backend(det0St, FCD_BACKEND_MESHLET_KNN);
    checkCurrentDevIs1("fcd_set_backend(det0St, MESHLET_KNN)");
    FcdDetectStats switchedMk{};
    CHECK(fcd_detect(det0St, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &switchedMk) == 0,
          "fcd_detect(det0St) after cross-device set_backend failed");
    CHECKF(switchedMk.vt_count == baseMk.vt_count && switchedMk.ee_count == baseMk.ee_count,
           "switched meshlet-knn counts (%u,%u) != base (%u,%u)",
           switchedMk.vt_count, switchedMk.ee_count, baseMk.vt_count, baseMk.ee_count);
    checkCurrentDevIs1("fcd_detect after set_backend");

    // 4) fcd_reset on GPU 0 detectors while GPU 1 is active
    (void)cudaGetLastError();
    fcd_reset(det0St);
    fcd_reset(det0Mk);
    CHECK(cudaGetLastError() == cudaSuccess, "fcd_reset on GPU 0 detector left sticky CUDA error");
    checkCurrentDevIs1("fcd_reset(det0)");

    // 5) Synchronize GPU 0 caller stream before cross-device destroy, then destroy on GPU 1
    CHECK(fcd_cuda_set_device(0) == 0, "set_device(0) before stream0 sync failed");
    CHECK(cudaStreamSynchronize(stream0) == cudaSuccess, "stream0 sync failed");
    CHECK(fcd_cuda_set_device(1) == 0, "set_device(1) before cross-device destroy failed");

    (void)cudaGetLastError();
    fcd_destroy(det0St);
    fcd_destroy(det0Mk);
    CHECK(cudaGetLastError() == cudaSuccess, "fcd_destroy on GPU 0 detector left sticky CUDA error");
    checkCurrentDevIs1("fcd_destroy(det0)");

    // GPU 1 detector still works cleanly
    FcdDetectStats st1{};
    CHECK(fcd_detect(det1, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &st1) == 0,
          "det1 detect on GPU 1 failed");
    CHECK(st1.vt_count > 0u && st1.ee_count > 0u, "expected contacts on GPU 1");
    fcd_destroy(det1);

    // Free GPU 0 test harness buffers & stream, then verify GPU 0 VRAM returned to baseline.
    CHECK(fcd_cuda_set_device(0) == 0, "set_device(0) cleanup failed");
    cudaStreamDestroy(stream0);
    gpu0Buf.freeAll();
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "GPU 0 sync failed");
    size_t free0After = 0;
    CHECK(cudaMemGetInfo(&free0After, &total0) == cudaSuccess, "cudaMemGetInfo after failed");
    const size_t leakedBytes = (free0Before > free0After) ? (free0Before - free0After) : 0u;
    CHECKF(leakedBytes <= 1024u * 1024u,
           "GPU 0 leaked %.2f MiB after cross-device fcd_destroy",
           static_cast<double>(leakedBytes) / (1024.0 * 1024.0));

    // Measure the clone lifecycle separately from the mixed-backend workload above.
    // Drop the last reference to GPU 0 topology with GPU 1 current.
    const size_t beforeClones = free0After;
    for (int i = 0; i < 3; ++i) {
        FcdDetector* source = fcd_create(pos.data(), nv, faces.data(), nf, &cfgSt);
        FcdDetector* sibling = fcd_cuda_clone(source);
        CHECK(source && sibling, "clone on current device failed");
        CHECK(fcd_cuda_set_device(1) == 0, "set_device(1) for clone cleanup failed");
        fcd_destroy(source);
        fcd_destroy(sibling);
        CHECK(cudaGetLastError() == cudaSuccess, "cross-device clone cleanup failed");
        checkCurrentDevIs1("destroy last clone");
        CHECK(fcd_cuda_set_device(0) == 0, "set_device(0) after clone cleanup failed");
    }
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "GPU 0 clone sync failed");
    CHECK(cudaMemGetInfo(&free0After, &total0) == cudaSuccess, "cudaMemGetInfo after clones failed");
    CHECK(free0After + 1024u * 1024u >= beforeClones, "GPU 0 leaked memory after clone cleanup");
}

void testMeshletApproachingSheetsNoTunneling() {
    std::printf("[test] CUDA meshlet-knn approaching sheets no-tunneling CFL bound\n");
    const float qR = 0.01f;
    auto makeFrame = [](float gap) {
        const float h = 0.5f * gap;
        return std::vector<float>{
            -0.02f, -h, -0.02f,   0.02f, -h, -0.02f,   0.0f, -h, 0.02f,
            -0.02f,  h, -0.02f,   0.02f,  h, -0.02f,   0.0f,  h, 0.02f,
        };
    };
    const std::vector<uint32_t> faces = {0, 1, 2, 3, 4, 5};
    const auto rest = makeFrame(1.4f * qR);
    FcdConfig cfg{};
    cfg.backend = FCD_BACKEND_MESHLET_KNN;
    cfg.query_radius = qR;
    cfg.max_vt_pairs = 128;
    cfg.max_ee_pairs = 128;
    FcdDetector* det = fcd_create(rest.data(), 6, faces.data(), 2, &cfg);
    CHECK(det != nullptr, "meshlet-knn detector create failed");
    const float gaps[] = {1.4f * qR, 1.0f * qR, 0.6f * qR, 0.2f * qR};
    FcdDetectStats st{};
    for (float g : gaps) {
        const auto pos = makeFrame(g);
        CHECK(fcd_detect(det, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &st) == 0,
              "meshlet-knn approaching sheets detect failed");
    }
    CHECK(st.vt_count > 0u && st.ee_count > 0u,
          "expected VT and EE contacts before approaching sheets cross");
    fcd_destroy(det);
}

void testMeshletVtUniqueAfterRediscovery() {
    std::printf("[test] CUDA meshlet-knn VT uniqueness after rediscovery\n");
    // Dense sheets fill both halves of a K=8 list with unequal distances.
    // Move both sheets together to force discovery while retaining warm seeds.
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(10, 0.0028f, 0.0038f, pos, faces);
    const auto nv = static_cast<uint32_t>(pos.size() / 3);
    const auto nf = static_cast<uint32_t>(faces.size() / 3);
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, 0.0075f, &cfg);
    FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
    CHECK(det != nullptr, "meshlet-knn detector create failed");
    if (!det) return;
    uint32_t cap = 0, eeCap = 0;
    fcd_get_pair_capacity(det, &cap, &eeCap);
    std::vector<uint32_t> v(cap), f(cap);
    for (int step = 0; step < 3; ++step) {
        if (step) {
            for (size_t i = 2; i < pos.size(); i += 3) pos[i] += 0.01f;
        }
        FcdDetectStats stats{};
        CHECK(fcd_detect(det, pos.data(), cfg.query_radius, v.data(), f.data(), nullptr, nullptr, &stats) == 0,
              "meshlet-knn rediscovery failed");
        CHECK(stats.vt_count > 0, "empty VT output");
        std::vector<bool> seen(nv * nf);
        unsigned duplicates = 0;
        for (uint32_t i = 0; i < stats.vt_count; ++i) {
            CHECK(v[i] < nv && f[i] < nf, "invalid VT pair");
            if (v[i] >= nv || f[i] >= nf) continue;
            const uint32_t key = v[i] * nf + f[i];
            duplicates += seen[key];
            seen[key] = true;
        }
        CHECKF(duplicates == 0, "step %d repeated %u VT pairs", step, duplicates);
    }
    fcd_destroy(det);
}

void testFoundCountsExceedASmallPairCapacity() {
    std::printf("[test] fcd_get_found_counts reports pairs dropped by a small capacity\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");

    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(16, 0.01f, 0.004f, pos, faces);
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    const float qR = 0.01f;
    const uint32_t cap = 16u;

    const FcdBackend backends[] = {
        FCD_BACKEND_ST_KNN, FCD_BACKEND_BVH8, FCD_BACKEND_GRID_HASH, FCD_BACKEND_MESHLET_KNN
    };
    const char* names[] = { "st-knn", "bvh8", "grid-hash", "meshlet-knn" };

    for (int b = 0; b < 4; ++b) {
        FcdConfig cfg{};
        fcd_default_config(backends[b], qR, &cfg);
        FcdDetector* full = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
        cfg.max_vt_pairs = cap;
        cfg.max_ee_pairs = cap;
        FcdDetector* capped = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
        CHECKF(full && capped, "%s create failed", names[b]);
        if (!full || !capped) {
            fcd_destroy(full);
            fcd_destroy(capped);
            continue;
        }

        uint32_t foundVt = 1u, foundEe = 1u;
        fcd_get_found_counts(capped, &foundVt, &foundEe);
        CHECKF(foundVt == 0u && foundEe == 0u, "%s found (%u, %u) before any detect", names[b], foundVt, foundEe);

        FcdDetectStats ref{}, stats{};
        CHECKF(fcd_detect(full, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &ref) == 0,
               "%s uncapped detect failed", names[b]);
        fcd_get_found_counts(full, &foundVt, &foundEe);
        CHECKF(foundVt == ref.vt_count && foundEe == ref.ee_count,
               "%s uncapped found (%u, %u) != stats (%u, %u)", names[b], foundVt, foundEe, ref.vt_count, ref.ee_count);

        std::vector<uint32_t> vtV(cap), vtF(cap), ee0(cap), ee1(cap);
        CHECKF(fcd_detect(capped, pos.data(), qR, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stats) == 0,
               "%s capped detect failed", names[b]);
        fcd_get_found_counts(capped, &foundVt, &foundEe);
        CHECKF(ref.vt_count > cap && ref.ee_count > cap,
               "%s reference (%u, %u) does not exceed the cap", names[b], ref.vt_count, ref.ee_count);
        CHECKF(stats.vt_count == cap && stats.ee_count == cap,
               "%s capped stats (%u, %u) != cap %u", names[b], stats.vt_count, stats.ee_count, cap);
        // st-knn and meshlet-knn break ties run to run, so allow a small margin there.
        CHECKF(10u * foundVt >= 9u * ref.vt_count && 9u * foundVt <= 10u * ref.vt_count &&
               10u * foundEe >= 9u * ref.ee_count && 9u * foundEe <= 10u * ref.ee_count,
               "%s capped found (%u, %u) far from uncapped (%u, %u)",
               names[b], foundVt, foundEe, ref.vt_count, ref.ee_count);

        fcd_reset(capped);
        fcd_get_found_counts(capped, &foundVt, &foundEe);
        CHECKF(foundVt == 0u && foundEe == 0u, "%s found (%u, %u) after reset", names[b], foundVt, foundEe);

        fcd_destroy(full);
        fcd_destroy(capped);
    }
}

float pointTriDistSq(const float* p, const float* a, const float* b, const float* c) {
    // Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
    float ab[3], ac[3], ap[3];
    for (int k = 0; k < 3; ++k) { ab[k] = b[k] - a[k]; ac[k] = c[k] - a[k]; ap[k] = p[k] - a[k]; }
    auto dot = [](const float* x, const float* y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; };
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    float q[3];
    auto at = [&](float v, float w) { for (int k = 0; k < 3; ++k) q[k] = a[k] + v * ab[k] + w * ac[k]; };
    if (d1 <= 0.0f && d2 <= 0.0f) { at(0.0f, 0.0f); }
    else {
        float bp[3], cp[3];
        for (int k = 0; k < 3; ++k) { bp[k] = p[k] - b[k]; cp[k] = p[k] - c[k]; }
        const float d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
        const float vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
        if (d3 >= 0.0f && d4 <= d3) at(1.0f, 0.0f);
        else if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) at(d1 / (d1 - d3), 0.0f);
        else if (d6 >= 0.0f && d5 <= d6) at(0.0f, 1.0f);
        else if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) at(0.0f, d2 / (d2 - d6));
        else if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
            const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            at(1.0f - w, w);
        } else {
            const float denom = 1.0f / (va + vb + vc);
            at(vb * denom, vc * denom);
        }
    }
    const float d[3] = { p[0] - q[0], p[1] - q[1], p[2] - q[2] };
    return dot(d, d);
}

void testSharedWorlds() {
    std::printf("[test] independent ST-kNN worlds and lazy host buffers\n");
    CHECK(fcd_cuda_set_device(0) == 0, "set_device(0) failed");
    CHECK(fcd_cuda_clone(nullptr) == nullptr, "null source accepted");
    // With only two triangles all contacts fit. Compare actual (unordered)
    // pairs, including through independent resets and backend switches.
    const float positions[] = {0,0,0, .002f,0,0, 0,.002f,0, 0,0,.006f, .002f,0,.006f, 0,.002f,.006f};
    const uint32_t faces[] = {0,1,2, 3,4,5};
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_ST_KNN, .007f, &cfg);
    cfg.max_vt_pairs = cfg.max_ee_pairs = 24;
    using Detector = std::unique_ptr<FcdDetector, decltype(&fcd_destroy)>;
    auto make = [&] { return Detector(fcd_create(positions, 6, faces, 2, &cfg), fcd_destroy); };
    auto source = make(), ref = make();
    CHECK(source && ref, "world create failed");
    if (!source || !ref) return;
    using Pairs = std::vector<std::pair<uint32_t, uint32_t>>;
    auto query = [&](FcdDetector* d, float radius) {
        uint32_t v[24], f[24], e0[24], e1[24];
        FcdDetectStats stats{};
        CHECK(fcd_detect(d, positions, radius, v, f, e0, e1, &stats) == 0, "world query failed");
        std::pair<Pairs, Pairs> result;
        for (uint32_t i = 0; i < stats.vt_count; ++i) result.first.emplace_back(v[i], f[i]);
        for (uint32_t i = 0; i < stats.ee_count; ++i) result.second.emplace_back(e0[i], e1[i]);
        std::sort(result.first.begin(), result.first.end());
        std::sort(result.second.begin(), result.second.end());
        return result;
    };
    auto first = query(source.get(), .007f);
    CHECK(first.first.size() == 6 && first.second.size() == 9, "unexpected reference contacts");
    Detector a(fcd_cuda_clone(source.get()), fcd_destroy);
    Detector b(fcd_cuda_clone(a.get()), fcd_destroy);
    CHECK(a && b, "clone chain failed");
    if (!a || !b) return;
    uint32_t vt = 0, ee = 0;
    fcd_get_pair_capacity(b.get(), &vt, &ee);
    CHECK(vt == 24 && ee == 24, "clone lost capacity limits");
    fcd_get_found_counts(a.get(), &vt, &ee);
    CHECK(!vt && !ee, "clone inherited source counts");
    source.reset();
    fcd_reset(a.get());
    fcd_set_fast_budget(a.get(), 1);
    for (int i = 0; i < 8; ++i) {
        if (i == 2) {
            fcd_set_backend(a.get(), FCD_BACKEND_BVH8);
            Detector invalid(fcd_cuda_clone(a.get()), fcd_destroy);
            CHECK(!invalid, "non-ST source accepted");
        }
        if (i == 4) {
            fcd_set_backend(a.get(), FCD_BACKEND_ST_KNN);
            fcd_reset(a.get());
        }
        auto distant = query(a.get(), .005f);
        CHECK(distant.first.empty() && distant.second.empty(), "sibling emitted out-of-radius contacts");
        const float r = i % 3 == 1 ? .005f : .007f;
        CHECK(query(b.get(), r) == query(ref.get(), r), "sibling affected independent pair sets");
    }
    a.reset();
    fcd_reset(b.get());
    CHECK(query(b.get(), .007f) == first, "last surviving world lost topology");
}

// Disconnected, single-scale triangles with an ID gap of 384 across every side
// force Morton reordering. Each world has a different isolated contact patch.
// No crowded cells or top-K ties at the capacity boundary in this fixture.
void testConcurrentMortonClones() {
    std::printf("[test] concurrent Morton clones vs independent pair sets\n");
    constexpr unsigned n = 384, vertices = 3 * n;
    constexpr float r = .007f;
    std::vector<uint32_t> faces;
    std::vector<float> pos[2];
    for (auto& p : pos) p.resize(vertices * 3);
    for (unsigned t = 0; t < n; ++t) {
        for (unsigned corner = 0; corner < 3; ++corner) {
            const unsigned v = corner * n + t;
            faces.push_back(v);
            for (unsigned world = 0; world < 2; ++world) {
                auto* p = pos[world].data() + 3 * v;
                p[0] = (t < 4 ? t / 2 : t) * .05f + (corner == 1 ? .002f : 0);
                p[1] = corner == 2 ? .002f : 0;
                p[2] = t % 2 ? (t / 2 == world ? .006f : .012f) : 0;
            }
        }
    }
    using Detector = std::unique_ptr<FcdDetector, decltype(&fcd_destroy)>;
    auto create = [&] { return Detector(fcd_create(pos[0].data(), vertices, faces.data(), n, nullptr), fcd_destroy); };
    auto source = create();
    Detector clones[] = {Detector(fcd_cuda_clone(source.get()), fcd_destroy),
                         Detector(fcd_cuda_clone(source.get()), fcd_destroy)};
    Detector refs[] = {create(), create()};
    CHECK(clones[0] && clones[1] && refs[0] && refs[1], "Morton world creation failed");
    if (!clones[0] || !clones[1] || !refs[0] || !refs[1]) return;
    source.reset();
    uint32_t vt, ee;
    fcd_get_pair_capacity(clones[0].get(), &vt, &ee);
    DeviceDetectBuffers buf[2];
    cudaStream_t streams[2]{};
    for (int i = 0; i < 2; ++i) {
        if (!buf[i].alloc(pos[i], vt, ee) ||
            cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking) != cudaSuccess) {
            CHECK(false, "stream or buffer allocation failed");
            if (i) cudaStreamDestroy(streams[0]);
            return;
        }
    }
    auto sorted = [](const uint32_t* a, const uint32_t* b, unsigned count) {
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        for (unsigned j = 0; j < count; ++j) pairs.emplace_back(a[j], b[j]);
        std::sort(pairs.begin(), pairs.end());
        return pairs;
    };
    std::vector<uint32_t> a(vt), b(vt), c(ee), d(ee), u(vt), v(vt), x(ee), y(ee);
    for (int step = 0; step < 6; ++step) {
        if (step == 3) {
            fcd_reset(clones[0].get());
            fcd_reset(refs[0].get());
        }
        for (int i = 0; i < 2; ++i) {
            auto& z = buf[i];
            CHECK(fcd_cuda_encode_detect(clones[i].get(), z.d_pos, r, z.d_vtV, z.d_vtF, z.d_ee0,
                                         z.d_ee1, z.d_counters, 0, 0, streams[i]) == 1, "encode failed");
        }
        for (int i = 0; i < 2; ++i) {
            CHECK(cudaStreamSynchronize(streams[i]) == cudaSuccess, "world sync failed");
            FcdDetectStats ref{};
            CHECK(fcd_detect(refs[i].get(), pos[i].data(), r, a.data(), b.data(), c.data(), d.data(), &ref) == 0,
                  "reference query failed");
            uint32_t counts[2]{};
            auto& z = buf[i];
            CHECK(cudaMemcpy(counts, z.d_counters, sizeof(counts), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "count readback failed");
            CHECK(ref.vt_count == 6 && ref.ee_count == 9, "unexpected isolated patch contacts");
            CHECK(counts[0] == ref.vt_count && counts[1] == ref.ee_count, "world counts differ");
            if (counts[0] > vt || counts[1] > ee) continue;
            auto read = [](uint32_t* dst, const uint32_t* src, size_t size) {
                CHECK(cudaMemcpy(dst, src, size * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
                      "pair readback failed");
            };
            read(u.data(), z.d_vtV, counts[0]);
            read(v.data(), z.d_vtF, counts[0]);
            read(x.data(), z.d_ee0, counts[1]);
            read(y.data(), z.d_ee1, counts[1]);
            CHECK(sorted(u.data(), v.data(), counts[0]) == sorted(a.data(), b.data(), ref.vt_count),
                  "concurrent Morton VT mismatch");
            CHECK(sorted(x.data(), y.data(), counts[1]) == sorted(c.data(), d.data(), ref.ee_count),
                  "concurrent Morton EE mismatch");
        }
    }
    for (auto stream : streams) cudaStreamDestroy(stream);
}

// Nine disconnected layers share one centroid bucket (cell width >= 0.75r).
// Every layer is needed by a neighbor's nearest four. A cold eight-face
// reservoir must omit at least one needed face, regardless of insertion order.
void testStKnnOverflowNearestFour() {
    std::printf("[test] st-knn ranks full VT rows after a small hash overflow\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");
    constexpr uint32_t n = 9, cap = 4 * 3 * n;
    constexpr float r = 1.0f / 64;
    uint32_t faces[3*n], vertices[cap], triangles[cap];
    float x[9*n];
    auto height = [](int i) { return 32 + 64*i + i*i; };
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < 3; ++j) {
            const uint32_t v = 3*i + j;
            faces[v] = v;
            x[3*v]   = j == 1 ? 3*r/8 : r/8;
            x[3*v+1] = j == 2 ? 3*r/8 : r/8;
            x[3*v+2] = height(i) * (r/1024);
        }
    }
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_ST_KNN, r, &cfg);
    cfg.hash_stride = 1;
    cfg.max_vt_pairs = cap;
    FcdDetector* det = fcd_create(x, 3*n, faces, n, &cfg);
    CHECK(det != nullptr, "overflow create failed");
    if (!det) return;
    FcdDetectStats st{};
    const int rc = fcd_detect(det, x, r, vertices, triangles, nullptr, nullptr, &st);
    fcd_destroy(det);
    CHECK(rc == 0 && st.vt_count <= cap, "overflow detect failed");
    if (rc || st.vt_count > cap) return;

    // Matching corners differ only in z. Integer height gaps give the exact
    // distance order, with no ties. Compare sets, not atomic emission order.
    for (uint32_t i = 0; i < n; ++i) {
        std::pair<int, uint32_t> order[n-1];
        uint32_t count = 0, got = 0, expected = 0;
        for (uint32_t j = 0; j < n; ++j)
            if (j != i) order[count++] = {std::abs(height(i) - height(j)), j};
        std::sort(order, order + (n - 1));
        for (uint32_t j = 0; j < 4; ++j) expected |= 1u << order[j].second;
        count = 0;
        for (uint32_t k = 0; k < st.vt_count; ++k) {
            if (vertices[k] != 3*i) continue;
            ++count;
            if (triangles[k] < n) got |= 1u << triangles[k];
        }
        CHECKF(count == 4 && got == expected,
               "overflow VT v=%u count=%u mask=0x%x expected=0x%x", 3*i, count, got, expected);
    }
}

// At stride two the overflowing bank must survive a sub-CFL movement.
// Independent clones share topology, not candidates or overflow state.
void testStKnnOverflowReuse() {
    constexpr uint32_t k = kMeshletSlots, n = 10, cap = k * 3 * n;
    constexpr float r = 1.0f / 128;
    uint32_t faces[3*n];
    for (uint32_t i = 0; i < 3*n; ++i) faces[i] = i;
    auto tri = [](float* p, uint32_t i, float x, float y, float z, float w, float h) {
        const float xyz[] = {x,y,z, x+w,y,z, x,y+h,z};
        std::copy(xyz, xyz + 9, p + 9*i);
    };
    float rest[9*n], x[9*n], y[9*n];
    for (uint32_t i = 0; i < n; ++i) tri(rest, i, 100.f+i, 0, 0, 6*r, 8*r);
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_ST_KNN, r, &cfg);
    cfg.hash_stride = 2;
    cfg.max_vt_pairs = cap;
    FcdDetector* det = fcd_create(rest, 3*n, faces, n, &cfg);
    FcdDetector* clone = det ? fcd_cuda_clone(det) : nullptr;
    CHECK(det && clone, "overflow reuse clone failed");
    if (!clone) { if (det) fcd_destroy(det); return; }
    auto check = [&](FcdDetector* d, const float* pos, uint32_t expected, const char* step) {
        FcdDetectStats st{};
        uint32_t vertices[cap], triangles[cap];
        const int rc = fcd_detect(d, pos, r, vertices, triangles, nullptr, nullptr, &st);
        CHECK(rc == 0 && st.vt_count <= cap, "overflow reuse detect failed");
        if (rc || st.vt_count > cap) return;
        uint32_t count = 0, mask = 0;
        for (uint32_t i = 0; i < st.vt_count; ++i) {
            if (vertices[i] != 27) continue;
            ++count;
            if (triangles[i] < n) mask |= 1u << triangles[i];
        }
        CHECKF(mask == expected && count == (expected ? k : 0u),
               "overflow reuse %s count=%u mask=0x%x expected=0x%x", step, count, mask, expected);
    };
    // The origin projects strictly inside all nine target triangles.
    for (uint32_t i = 0; i < 9; ++i) tri(x, i, -r/8, -r/8, (i+6)*r/32, r/2, r/2);
    tri(x, 9, 0, 0, 0, 6*r, 8*r);
    constexpr uint32_t first = (1u << k) - 1u;
    check(det, x, first, "cold");
    std::copy(x, x + 9*n, y);
    tri(y, 9, 0, 0, -7*r/8, 6*r, 8*r);
    check(clone, y, 0, "clone empty");
    tri(x, 8, -r/8, -r/8, r/32, r/2, r/2);
    check(det, x, (first >> 1) | (1u << 8), "closer face");
    fcd_reset(det);
    tri(y, 9, 0, 0, -r/2, 6*r, 8*r);
    check(clone, y, first, "clone without seed");
    check(det, rest, 0, "reset");
    check(clone, rest, 0, "retired bank");
    fcd_destroy(clone);
    fcd_destroy(det);
}

// ST-kNN renumbers a mesh with shuffled vertex IDs into Morton order (CollisionMesh::wantsStRemap:
// at least 1024 vertices, edges far apart in ID order). Its pairs must still come back in the
// caller's IDs: VT pairs must be in radius and EE pairs must respect caller-space ownership.
void testStKnnShuffledIds() {
    std::printf("[test] st-knn on shuffled vertex IDs returns the caller's IDs\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(32, 0.005f, 0.004f, pos, faces);
    const uint32_t vCount = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3);

    std::vector<uint32_t> vNew(vCount), fOld(fCount);
    for (uint32_t i = 0; i < vCount; ++i) vNew[i] = i;
    for (uint32_t i = 0; i < fCount; ++i) fOld[i] = i;
    uint32_t state = 2024u;
    auto shuffle = [&](std::vector<uint32_t>& ids) {
        for (size_t i = ids.size() - 1; i > 0; --i) {
            state = state * 1664525u + 1013904223u;
            std::swap(ids[i], ids[state % (i + 1)]);
        }
    };
    shuffle(vNew);
    shuffle(fOld);
    std::vector<float> sPos(pos.size());
    std::vector<uint32_t> sFaces(faces.size());
    for (uint32_t i = 0; i < vCount; ++i) {
        for (int k = 0; k < 3; ++k) sPos[vNew[i] * 3 + k] = pos[i * 3 + k];
    }
    for (uint32_t n = 0; n < fCount; ++n) {
        for (int k = 0; k < 3; ++k) sFaces[n * 3 + k] = vNew[faces[fOld[n] * 3 + k]];
    }

    const float qR = 0.0075f;
    struct Run { FcdDetectStats stats{}; std::vector<uint32_t> vtV, vtF, ee0, ee1; };
    auto run = [&](const std::vector<float>& p, const std::vector<uint32_t>& f, Run& out, bool clone = false) {
        FcdConfig cfg;
        fcd_default_config(FCD_BACKEND_ST_KNN, qR, &cfg);
        FcdDetector* det = fcd_create(p.data(), vCount, f.data(), fCount, &cfg);
        CHECK(det != nullptr, "st-knn create failed");
        if (!det) return;
        if (clone) {
            auto* child = fcd_cuda_clone(det);
            fcd_destroy(det);
            CHECK(child, "Morton clone failed");
            if (!child) return;
            det = child;
        }
        uint32_t maxVt = 0, maxEe = 0;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        out.vtV.resize(maxVt); out.vtF.resize(maxVt); out.ee0.resize(maxEe); out.ee1.resize(maxEe);
        for (int step = 0; step < 4; ++step) {
            CHECK(fcd_detect(det, p.data(), qR, out.vtV.data(), out.vtF.data(), out.ee0.data(), out.ee1.data(),
                             &out.stats) == 0, "st-knn detect failed");
        }
        const uint32_t ne = fcd_edge_count(det);
        fcd_destroy(det);

        const char* order = clone ? "shuffled" : "ordered";
        if (out.stats.ee_count > maxEe || out.stats.vt_count > maxVt) {
            CHECKF(false, "%s count exceeds pair capacity", order);
            out.stats = {};
            return;
        }
        std::vector<std::pair<uint32_t, uint32_t>> pairs;
        pairs.reserve(out.stats.ee_count);
        for (uint32_t i = 0; i < out.stats.ee_count; ++i) {
            const uint32_t a = out.ee0[i], b = out.ee1[i];
            CHECKF(validSpatialPair(a, b, ne), "%s invalid EE pair (%u, %u)", order, a, b);
            pairs.emplace_back(a, b);
        }
        std::sort(pairs.begin(), pairs.end());
        CHECKF(std::adjacent_find(pairs.begin(), pairs.end()) == pairs.end(), "%s duplicate EE pair", order);

        // The lower caller edge ID owns each pair. Shuffling can change how many
        // owners saturate at K, so compare against BVH8 in the same ID order.
        const uint32_t ref = measureFreshBvh8(p, f, qR).ee_count;
        CHECKF(ref > 0u && 10u * out.stats.ee_count >= 9u * ref && out.stats.ee_count <= ref,
               "%s EE count %u outside 90-100%% of BVH8 (%u)", order, out.stats.ee_count, ref);
    };
    Run ordered, shuffled;
    run(pos, faces, ordered);
    run(sPos, sFaces, shuffled, true);

    uint32_t bad = 0;
    for (uint32_t i = 0; i < shuffled.stats.vt_count; ++i) {
        const uint32_t v = shuffled.vtV[i], f = shuffled.vtF[i];
        if (v >= vCount || f >= fCount) { ++bad; continue; }
        const uint32_t* tri = &sFaces[f * 3];
        if (tri[0] == v || tri[1] == v || tri[2] == v ||
            pointTriDistSq(&sPos[v * 3], &sPos[tri[0] * 3], &sPos[tri[1] * 3], &sPos[tri[2] * 3]) > 1.0001f * qR * qR) {
            ++bad;
        }
    }
    CHECKF(bad == 0u, "%u of %u shuffled-mesh VT pairs are not in-radius pairs of the caller's mesh",
           bad, shuffled.stats.vt_count);
    const FcdDetectStats& a = ordered.stats;
    const FcdDetectStats& b = shuffled.stats;
    CHECKF(a.vt_count > 0u && a.ee_count > 0u, "ordered mesh found (%u, %u) pairs", a.vt_count, a.ee_count);
    CHECKF(10u * b.vt_count >= 9u * a.vt_count && 9u * b.vt_count <= 10u * a.vt_count,
           "shuffled VT count %u far from ordered %u", b.vt_count, a.vt_count);
}

void makeSingleSheet(
    int n,
    float spacing,
    float z,
    std::vector<float>& pos,
    std::vector<uint32_t>& faces
) {
    pos.clear();
    faces.clear();
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            pos.push_back(static_cast<float>(i) * spacing);
            pos.push_back(static_cast<float>(j) * spacing);
            pos.push_back(z);
        }
    }
    for (int j = 0; j < n - 1; ++j) {
        for (int i = 0; i < n - 1; ++i) {
            const uint32_t v00 = static_cast<uint32_t>(j * n + i);
            const uint32_t v10 = static_cast<uint32_t>(j * n + i + 1);
            const uint32_t v01 = static_cast<uint32_t>((j + 1) * n + i);
            const uint32_t v11 = static_cast<uint32_t>((j + 1) * n + i + 1);
            faces.push_back(v00); faces.push_back(v10); faces.push_back(v11);
            faces.push_back(v00); faces.push_back(v11); faces.push_back(v01);
        }
    }
}

void testDirectedVtValidationAndSwitch() {
    std::vector<float> targetPos;
    std::vector<uint32_t> faces;
    makeSingleSheet(6, 0.01f, 0.0f, targetPos, faces);
    std::vector<float> queryPos;
    std::vector<uint32_t> unusedFaces;
    makeSingleSheet(5, 0.01f, 0.003f, queryPos, unusedFaces);

    const uint32_t vCount = static_cast<uint32_t>(targetPos.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryPos.size() / 3u);

    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_ST_KNN, 0.008f, &cfg);
    CHECK(fcd_create_directed_vt(targetPos.data(), vCount, faces.data(), fCount,
                                 queryPos.data(), qCount, 1u, &cfg) == nullptr,
          "unsupported ST-kNN backend should return NULL for directed VT");

    fcd_default_config(FCD_BACKEND_BVH8, 0.008f, &cfg);
    CHECK(fcd_create_directed_vt(nullptr, vCount, faces.data(), fCount,
                                 queryPos.data(), qCount, 1u, &cfg) == nullptr,
          "NULL target should fail");
    CHECK(fcd_create_directed_vt(targetPos.data(), vCount, faces.data(), fCount,
                                 queryPos.data(), qCount, 0u, &cfg) == nullptr,
          "zero worlds should fail");

    std::vector<float> nanQuery = queryPos;
    nanQuery[0] = std::nanf("");
    CHECK(fcd_create_directed_vt(targetPos.data(), vCount, faces.data(), fCount,
                                 nanQuery.data(), qCount, 1u, &cfg) == nullptr,
          "NaN rest query should fail");

    FcdDetector* det = fcd_create_directed_vt(
        targetPos.data(), vCount, faces.data(), fCount, queryPos.data(), qCount, 2u, &cfg
    );
    CHECK(det != nullptr, "directed VT create (BVH8) failed");
    if (!det) return;

    uint32_t maxVt = 0u, maxEe = 123u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    CHECK(maxVt >= 2u * qCount * 4u && maxEe == 0u, "directed VT capacity mismatch");

    // Calling self-collision fcd_detect on a directed detector must fail cleanly.
    FcdDetectStats st{};
    CHECK(fcd_detect(det, targetPos.data(), 0.008f, nullptr, nullptr, nullptr, nullptr, &st) != 0,
          "fcd_detect on directed detector must fail");

    std::vector<float> allTarget(targetPos.size() * 2u);
    std::vector<float> allQuery(queryPos.size() * 2u);
    for (uint32_t w = 0u; w < 2u; ++w) {
        std::copy(targetPos.begin(), targetPos.end(), allTarget.begin() + w * targetPos.size());
        std::copy(queryPos.begin(), queryPos.end(), allQuery.begin() + w * queryPos.size());
    }
    std::vector<uint32_t> outQ(maxVt), outF(maxVt);
    CHECK(fcd_detect_directed_vt(det, allTarget.data(), allQuery.data(), 0.008f,
                                 outQ.data(), outF.data(), &st) == 0,
          "directed BVH8 detect failed");
    const uint32_t bvhCnt = st.vt_count;
    CHECK(bvhCnt > 0u && st.ee_count == 0u, "directed BVH8 found no VT pairs");

    // Switch runtime backend BVH8 -> Meshlet-kNN and verify matching counts.
    fcd_set_backend(det, FCD_BACKEND_MESHLET_KNN);
    fcd_reset(det);
    CHECK(fcd_detect_directed_vt(det, allTarget.data(), allQuery.data(), 0.008f,
                                 outQ.data(), outF.data(), &st) == 0,
          "directed Meshlet-kNN detect after set_backend failed");
    CHECKF(st.vt_count == bvhCnt && st.ee_count == 0u,
           "directed Meshlet-kNN count %u != BVH8 count %u", st.vt_count, bvhCnt);

    // Count-only mode (NULL output buffers).
    FcdDetectStats countOnly{};
    CHECK(fcd_detect_directed_vt(det, allTarget.data(), allQuery.data(), 0.008f,
                                 nullptr, nullptr, &countOnly) == 0,
          "directed count-only detect failed");
    CHECK(countOnly.vt_count == bvhCnt, "count-only VT mismatch");

    fcd_destroy(det);
}

void testDirectedVtMultiWorldOracleAndFarOffset() {
    std::vector<float> targetRest;
    std::vector<uint32_t> faces;
    makeSingleSheet(10, 0.01f, 0.0f, targetRest, faces);
    std::vector<float> queryRest;
    std::vector<uint32_t> unusedFaces;
    makeSingleSheet(8, 0.01f, 0.004f, queryRest, unusedFaces);

    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);
    const uint32_t worlds = 6u;
    const float qR = 0.0075f;
    const float qR2 = qR * qR;

    // Give each world distinct offsets (including far-from-origin coordinates) and z-gaps:
    // w=0: far in the air (0 contacts), w=1..5: contacting at varying gaps and large world translations.
    const float offsets[6][3] = {
        {   0.0f,    0.0f,   0.0f },
        { 500.0f, -300.0f, 120.0f },
        { -80.0f,  250.0f, -40.0f },
        {   1.5f,   -2.5f,   0.5f },
        {1000.0f, 1000.0f, 500.0f },
        {  -0.2f,    0.3f,  -0.1f },
    };
    const float zGaps[6] = { 0.200f, 0.0025f, 0.0055f, 0.0015f, 0.0030f, 0.0065f };

    std::vector<float> allTarget(static_cast<size_t>(worlds) * targetRest.size());
    std::vector<float> allQuery(static_cast<size_t>(worlds) * queryRest.size());
    for (uint32_t w = 0u; w < worlds; ++w) {
        for (uint32_t i = 0u; i < vCount; ++i) {
            allTarget[(w * vCount + i) * 3u + 0u] = targetRest[i * 3u + 0u] + offsets[w][0];
            allTarget[(w * vCount + i) * 3u + 1u] = targetRest[i * 3u + 1u] + offsets[w][1];
            allTarget[(w * vCount + i) * 3u + 2u] = targetRest[i * 3u + 2u] + offsets[w][2];
        }
        for (uint32_t i = 0u; i < qCount; ++i) {
            allQuery[(w * qCount + i) * 3u + 0u] = queryRest[i * 3u + 0u] + offsets[w][0] + 0.003f;
            allQuery[(w * qCount + i) * 3u + 1u] = queryRest[i * 3u + 1u] + offsets[w][1] + 0.002f;
            allQuery[(w * qCount + i) * 3u + 2u] = offsets[w][2] + zGaps[w];
        }
    }

    // Exact brute-force CPU oracle: find closest triangle within qR for each (w, q).
    std::vector<uint32_t> oracleBestF(worlds * qCount, 0xFFFFFFFFu);
    std::vector<float> oracleBestD2(worlds * qCount, qR2);
    uint32_t expectedCrit = 0u;
    for (uint32_t w = 0u; w < worlds; ++w) {
        for (uint32_t q = 0u; q < qCount; ++q) {
            const float* qp = &allQuery[(w * qCount + q) * 3u];
            float best = qR2;
            uint32_t bestF = 0xFFFFFFFFu;
            for (uint32_t f = 0u; f < fCount; ++f) {
                const uint32_t* tri = &faces[f * 3u];
                const float d2 = pointTriDistSq(
                    qp,
                    &allTarget[(w * vCount + tri[0]) * 3u],
                    &allTarget[(w * vCount + tri[1]) * 3u],
                    &allTarget[(w * vCount + tri[2]) * 3u]
                );
                if (d2 < best) {
                    best = d2;
                    bestF = f;
                }
            }
            oracleBestF[w * qCount + q] = bestF;
            oracleBestD2[w * qCount + q] = best;
            if (best < 0.25f * qR2) ++expectedCrit;
        }
    }
    CHECK(expectedCrit > 0u, "oracle must have critical contacts");

    const struct { FcdBackend backend; uint32_t highRecall; const char* name; } cases[] = {
        { FCD_BACKEND_BVH8,        0u, "directed-bvh8" },
        { FCD_BACKEND_MESHLET_KNN, 0u, "directed-meshlet" },
        { FCD_BACKEND_MESHLET_KNN, 1u, "directed-meshlet-high" },
    };

    for (const auto& tc : cases) {
        FcdConfig cfg{};
        fcd_default_config(tc.backend, qR, &cfg);
        cfg.meshlet_high_recall = tc.highRecall;
        FcdDetector* det = fcd_create_directed_vt(
            targetRest.data(), vCount, faces.data(), fCount,
            queryRest.data(), qCount, worlds, &cfg
        );
        CHECKF(det != nullptr, "%s create failed", tc.name);
        if (!det) continue;

        uint32_t maxVt = 0u, maxEe = 0u;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        std::vector<uint32_t> outQ(maxVt), outF(maxVt);
        FcdDetectStats st{};
        CHECKF(fcd_detect_directed_vt(det, allTarget.data(), allQuery.data(), qR,
                                      outQ.data(), outF.data(), &st) == 0,
               "%s detect failed", tc.name);

        // Verify zero out-of-range, zero cross-world, zero out-of-radius pairs, and world 0 has 0 hits.
        uint32_t bad = 0u;
        uint32_t world0Hits = 0u;
        std::vector<float> bestFoundD2(worlds * qCount, qR2 * 2.0f);
        for (uint32_t i = 0u; i < st.vt_count; ++i) {
            const uint32_t gq = outQ[i], gf = outF[i];
            if (gq >= worlds * qCount || gf >= worlds * fCount) { ++bad; continue; }
            const uint32_t wq = gq / qCount, wf = gf / fCount;
            if (wq != wf) { ++bad; continue; }
            if (wq == 0u) ++world0Hits;
            const uint32_t fl = gf % fCount;
            const uint32_t* tri = &faces[fl * 3u];
            const float d2 = pointTriDistSq(
                &allQuery[gq * 3u],
                &allTarget[(wq * vCount + tri[0]) * 3u],
                &allTarget[(wq * vCount + tri[1]) * 3u],
                &allTarget[(wq * vCount + tri[2]) * 3u]
            );
            if (d2 > 1.0005f * qR2) ++bad;
            if (d2 < bestFoundD2[gq]) bestFoundD2[gq] = d2;
        }
        CHECKF(bad == 0u, "%s emitted %u invalid/cross-world/out-of-radius pairs", tc.name, bad);
        CHECKF(world0Hits == 0u, "%s emitted %u hits in separated world 0", tc.name, world0Hits);

        // Verify 100% critical recall (closest distance matches oracle within tiny tolerance).
        uint32_t missedCrit = 0u;
        for (uint32_t gq = 0u; gq < worlds * qCount; ++gq) {
            if (oracleBestD2[gq] < 0.25f * qR2) {
                if (bestFoundD2[gq] > oracleBestD2[gq] + 1.0e-7f) ++missedCrit;
            }
        }
        CHECKF(missedCrit == 0u, "%s missed %u / %u critical contacts across far-offset worlds",
               tc.name, missedCrit, expectedCrit);
        fcd_destroy(det);
    }
}

void testDirectedVtApproachingMaskAndSingleStepGraph() {
    std::vector<float> targetRest;
    std::vector<uint32_t> faces;
    makeSingleSheet(12, 0.01f, 0.0f, targetRest, faces);
    std::vector<float> queryRest;
    std::vector<uint32_t> unusedFaces;
    makeSingleSheet(10, 0.01f, 0.010f, queryRest, unusedFaces);

    const uint32_t vCount = static_cast<uint32_t>(targetRest.size() / 3u);
    const uint32_t fCount = static_cast<uint32_t>(faces.size() / 3u);
    const uint32_t qCount = static_cast<uint32_t>(queryRest.size() / 3u);
    const uint32_t worlds = 4u;
    const float qR = 0.008f;

    // 1. Test approaching query sheet crossing from 1.4*r down to 0.2*r across s=6 reuse steps
    //    AND dynamic active-query masking + single-step CUDA Graph capture & replay.
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_MESHLET_KNN, qR, &cfg);
    cfg.meshlet_high_recall = 1u;
    FcdDetector* det = fcd_create_directed_vt(
        targetRest.data(), vCount, faces.data(), fCount,
        queryRest.data(), qCount, worlds, &cfg
    );
    CHECK(det != nullptr, "directed meshlet create failed");
    if (!det) return;

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);

    std::vector<float> hTarget(static_cast<size_t>(worlds) * targetRest.size());
    std::vector<float> hQuery(static_cast<size_t>(worlds) * queryRest.size());
    std::vector<uint8_t> hMask(static_cast<size_t>(worlds) * qCount, 1u);
    for (uint32_t w = 0u; w < worlds; ++w) {
        std::copy(targetRest.begin(), targetRest.end(), hTarget.begin() + w * targetRest.size());
        std::copy(queryRest.begin(), queryRest.end(), hQuery.begin() + w * queryRest.size());
    }

    float* dTarget = nullptr;
    float* dQuery = nullptr;
    uint8_t* dMask = nullptr;
    uint32_t* dVtQ = nullptr;
    uint32_t* dVtF = nullptr;
    uint32_t* dCounts = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&dTarget), hTarget.size() * sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&dQuery),  hQuery.size() * sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&dMask),   hMask.size() * sizeof(uint8_t));
    cudaMalloc(reinterpret_cast<void**>(&dVtQ),    maxVt * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dVtF),    maxVt * sizeof(uint32_t));
    cudaMalloc(reinterpret_cast<void**>(&dCounts), 2u * sizeof(uint32_t));

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaMemcpy(dTarget, hTarget.data(), hTarget.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dQuery,  hQuery.data(),  hQuery.size() * sizeof(float),  cudaMemcpyHostToDevice);
    cudaMemcpy(dMask,   hMask.data(),   hMask.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);

    // Capture a SINGLE-STEP CUDA Graph and replay it across 12 moving frames!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess,
          "directed VT single-step graph begin capture failed");
    const int32_t enc = fcd_cuda_encode_directed_vt(
        det, dTarget, dQuery, dMask, qR, dVtQ, dVtF, dCounts, 0u, stream
    );
    CHECK(enc == 1, "fcd_cuda_encode_directed_vt returned != 1 during capture");
    CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess,
          "directed VT single-step graph end capture failed");
    CHECK(instantiateGraph(&exec, graph) == cudaSuccess,
          "directed VT single-step graph instantiate failed");

    // Step 0..11: query sheet approaches smoothly from z = 1.35*r to z = 0.25*r (delta = 0.1*r per step, below CFL!).
    // Mask out world 1 on steps 0..7, then enable world 1 on step 8 (mid-stride) to test mask reactivation!
    for (int step = 0; step < 12; ++step) {
        const float z = qR * (1.35f - 0.10f * static_cast<float>(step));
        for (uint32_t w = 0u; w < worlds; ++w) {
            for (uint32_t q = 0u; q < qCount; ++q) {
                hQuery[(w * qCount + q) * 3u + 2u] = z;
                hMask[w * qCount + q] = (w == 1u && step < 8) ? 0u : 1u;
            }
        }
        cudaMemcpyAsync(dQuery, hQuery.data(), hQuery.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(dMask,  hMask.data(),  hMask.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream);
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "directed VT graph launch failed");
        uint32_t hCnt[2] = {0u, 0u};
        cudaMemcpyAsync(hCnt, dCounts, 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        if (z > qR + 1.0e-4f) {
            CHECKF(hCnt[0] == 0u, "step %d (z=%.5f > r) expected 0 pairs, got %u", step, z, hCnt[0]);
        } else if (z < qR - 1.0e-4f) {
            std::vector<uint32_t> gotQ(std::min(hCnt[0], maxVt));
            cudaMemcpy(gotQ.data(), dVtQ, gotQ.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            uint32_t perWorld[4] = {0u, 0u, 0u, 0u};
            for (uint32_t gq : gotQ) {
                if (gq < worlds * qCount) ++perWorld[gq / qCount];
            }
            if (step < 8) {
                CHECKF(perWorld[1] == 0u, "step %d masked world 1 emitted %u pairs", step, perWorld[1]);
                CHECKF(perWorld[0] > 0u && perWorld[2] > 0u && perWorld[3] > 0u,
                       "step %d approaching sheet missed contacts during reuse (%u, %u, %u)",
                       step, perWorld[0], perWorld[2], perWorld[3]);
            } else {
                // World 1 reactivated mid-stride must match active worlds immediately!
                CHECKF(perWorld[1] == perWorld[0] && perWorld[1] > 0u,
                       "step %d reactivated world 1 count %u != world 0 count %u",
                       step, perWorld[1], perWorld[0]);
            }
        }
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(dTarget);
    cudaFree(dQuery);
    cudaFree(dMask);
    cudaFree(dVtQ);
    cudaFree(dVtF);
    cudaFree(dCounts);
    fcd_destroy(det);
}

void testDirectedVtRadiusShrinkAndGrow() {
    // Stationary probe 4 mm above one triangle; consecutive radii 10 -> 1 -> 10 mm
    // without a reset must return counts [1, 0, 1] for both Meshlet modes.
    const std::vector<float> targetPos = {
        -0.02f, -0.02f, 0.0f,
         0.02f, -0.02f, 0.0f,
         0.00f,  0.02f, 0.0f,
    };
    const std::vector<uint32_t> faces = { 0u, 1u, 2u };
    const std::vector<float> queryPos = { 0.0f, 0.0f, 0.004f };
    const float radii[3] = { 0.010f, 0.001f, 0.010f };
    const uint32_t expected[3] = { 1u, 0u, 1u };

    for (uint32_t highRecall : { 0u, 1u }) {
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_MESHLET_KNN, 0.010f, &cfg);
        cfg.meshlet_high_recall = highRecall;
        FcdDetector* det = fcd_create_directed_vt(
            targetPos.data(), 3u, faces.data(), 1u, queryPos.data(), 1u, 1u, &cfg
        );
        CHECKF(det != nullptr, "directed meshlet (high=%u) create failed", highRecall);
        if (!det) continue;

        uint32_t maxVt = 0u, maxEe = 0u;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        std::vector<uint32_t> outQ(maxVt), outF(maxVt);
        for (int s = 0; s < 3; ++s) {
            FcdDetectStats st{};
            CHECKF(fcd_detect_directed_vt(det, targetPos.data(), queryPos.data(), radii[s],
                                          outQ.data(), outF.data(), &st) == 0,
                   "directed meshlet (high=%u) step %d detect failed", highRecall, s);
            CHECKF(st.vt_count == expected[s],
                   "directed meshlet (high=%u) radius %.3f m (step %d): got %u, expected %u",
                   highRecall, radii[s], s, st.vt_count, expected[s]);
        }
        fcd_destroy(det);
    }
}

void testStK8FanRecovery() {
    std::printf("[test] CUDA st-knn K=8 shared-endpoint recovery and neighboring query isolation\n");
    constexpr float radius = 0.0075f;
    for (float height : {1.8f, 3.0f}) {
        // Two query edges, a fan of eight spokes and two other sheets. The
        // hidden edge is closer than the previous leader only at 1.8 mm.
        std::vector<float> p = {
            -1,0,0, 1,0,0, 0,-1,0, -1,0,.1f, 1,0,.1f, 0,1,.1f, 0,0,3.5f};
        std::vector<uint32_t> faces = {0,1,2, 3,4,5};
        for (uint32_t i = 0; i < 8; ++i) {
            const float t = 0.7853981634f * i;
            p.insert(p.end(), {std::cos(t), std::sin(t), 4.5f});
            faces.insert(faces.end(), {6u, 7u+i, 7u+(i+1u)%8u});
        }
        p.insert(p.end(), {0,-3.9f,2.4f, 0,3.9f,2.4f, 0,0,9,
                           0,4,height, 0,2,height, 0,-2,height, 4,1,height});
        faces.insert(faces.end(), {15,16,17, 18,19,21, 19,20,21});
        for (auto& x : p) x *= .001f;
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_ST_KNN, radius, &cfg);
        cfg.hash_stride = 0u;
        FcdDetector* det = fcd_create(p.data(), uint32_t(p.size()/3), faces.data(),
                                      uint32_t(faces.size()/3), &cfg);
        CHECK(det, "create ST fan detector");
        if (!det) return;
        const uint32_t n = fcd_edge_count(det);
        std::vector<uint32_t> edges(n*2u);
        fcd_get_edges(det, edges.data());
        auto edge = [&](uint32_t a, uint32_t b) {
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t x = edges[2*i], y = edges[2*i+1];
                if ((x == a && y == b) || (x == b && y == a)) return i;
            }
            CHECK(false, "missing fixture edge");
            return 0u;
        };
        const auto x = edge(0,1), y = edge(3,4), leader = edge(15,16);
        const auto link = edge(18,19), hidden = edge(19,20);
        CHECK(x / 8u == y / 8u, "the neighboring query must occupy the same warp");
        uint32_t nv = 0, ne = 0;
        fcd_get_pair_capacity(det, &nv, &ne);
        std::vector<uint32_t> vt(nv), vf(nv), a(ne), b(ne);
        for (uint32_t slot = 0; slot < 8; ++slot) {
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<uint32_t> prev(n*8u, UINT32_MAX), older(prev);
                for (uint32_t j = 0; j < 8; ++j)
                    prev[x*8+j] = prev[y*8+j] = edge(6,7+j);
                prev[y*8+7] = edge(7,8); // break only the neighboring fan
                older[x*8+4] = older[y*8+4] = leader;
                if (mode != 1) prev[prev[x*8+slot]*8] = link;
                if (mode == 2) prev[x*8+7] = UINT32_MAX;
                fcd_reset(det);
                const int rc = fcd_test_seed_ee_history(det, prev.data(), older.data(), n);
                CHECK(rc == 0, "seed EE histories");
                if (rc) { fcd_destroy(det); return; }
                FcdDetectStats stats{};
                CHECK(fcd_detect(det, p.data(), radius, vt.data(), vf.data(), a.data(),
                                  b.data(), &stats) == 0, "fan detection");
                for (auto owner : {x, y}) {
                    std::vector<uint32_t> row;
                    for (uint32_t j = 0; j < stats.ee_count; ++j)
                        if (a[j] == owner) row.push_back(b[j]);
                    CHECK(!row.empty() && row.front() == leader && row.size() <= 8, "leader or width");
                    const bool expected = owner == x && mode == 0 && height < 2.4f;
                    CHECK((std::find(row.begin(), row.end(), hidden) != row.end()) == expected,
                          "unexpected recovery decision");
                    if (expected) CHECK(row.size() == 8 && row.back() == hidden, "only replace the tail");
                    std::sort(row.begin(), row.end());
                    CHECK(std::adjacent_find(row.begin(), row.end()) == row.end(), "duplicate EE pair");
                }
            }
        }
        fcd_destroy(det);
    }
}

// A leader displaced by eight nearer faces keeps the last slot, except on a signed refresh, which is exact.
void testStK8VtTailOnRefresh() {
    std::printf("[test] CUDA st-knn K=8 VT last slot on ordinary, hash and signed refresh steps\n");
    constexpr float radius = 0.0075f;
    // One query vertex under nine stacked faces (ids 1..9, nearest first) and a distant fan of eight spokes.
    std::vector<float> p = {0,0,0, -10,0,-20, 10,0,-20};
    std::vector<uint32_t> faces = {0,1,2};
    for (uint32_t i = 0; i < 9; ++i) {
        const float z = i < 8 ? 0.5f + 0.1f * i : 1.5f;
        p.insert(p.end(), {-5,-5,z, 5,-5,z, 0,6,z});
        faces.insert(faces.end(), {3u+3u*i, 4u+3u*i, 5u+3u*i});
    }
    p.insert(p.end(), {0,0,500});
    for (uint32_t i = 0; i < 8; ++i) {
        const float t = 0.7853981634f * i;
        p.insert(p.end(), {std::cos(t), std::sin(t), 501});
        faces.insert(faces.end(), {30u, 31u+i, 31u+(i+1u)%8u});
    }
    for (auto& x : p) x *= .001f;
    std::vector<float> away = p;
    for (auto& x : away) x += .1f;
    const uint32_t n = uint32_t(p.size()/3);
    struct Case { const char* name; uint32_t stride; int32_t discovery; bool moved; bool exact; };
    for (const Case& c : {Case{"no discovery", 0u, 0, false, false}, Case{"hash scheduled", 2u, 0, false, false},
                          Case{"hash motion", 3u, 0, true, false},
                          Case{"signed quiet", 3u, 1, false, false}, Case{"signed scheduled", 2u, 1, false, true},
                          Case{"signed motion", 3u, 1, true, true}}) {
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_ST_KNN, radius, &cfg);
        cfg.hash_stride = c.stride;
        FcdDetector* det = fcd_create(p.data(), n, faces.data(), uint32_t(faces.size()/3), &cfg);
        CHECKF(det && fcd_set_st_signed_discovery(det, c.discovery) == 0, "%s: create", c.name);
        if (!det) return;
        uint32_t nv = 0, ne = 0;
        fcd_get_pair_capacity(det, &nv, &ne);
        std::vector<uint32_t> vt(nv), vf(nv), a(ne), b(ne);
        FcdDetectStats stats{};
        auto detect = [&](const std::vector<float>& x) {
            return fcd_detect(det, x.data(), radius, vt.data(), vf.data(), a.data(), b.data(), &stats) == 0;
        };
        CHECKF(detect(c.moved ? away : p), "%s: first step", c.name);
        std::vector<uint32_t> prev(n*8u, UINT32_MAX), older(prev);
        prev[0] = 9u;
        for (uint32_t j = 1; j < 8; ++j) prev[j] = j;
        older[4] = 8u;
        CHECKF(fcd_test_seed_vt_history(det, prev.data(), older.data(), n) == 0, "%s: seed", c.name);
        CHECKF(detect(p), "%s: detect", c.name);
        std::vector<uint32_t> row;
        for (uint32_t j = 0; j < stats.vt_count; ++j)
            if (vt[j] == 0u) row.push_back(vf[j]);
        std::sort(row.begin(), row.end());
        const std::vector<uint32_t> want = {1u, 2u, 3u, 4u, 5u, 6u, 7u, c.exact ? 8u : 9u};
        CHECKF(row == want, "%s: %zu faces, last %u, expected last %u", c.name, row.size(),
               row.empty() ? UINT32_MAX : row.back(), want.back());
        fcd_destroy(det);
    }
}

void testMeshletK8UpperSlotVtToEeSeeding() {
    std::printf("[test] CUDA meshlet-knn K=8 upper-slot VT-to-EE seeding on discovery and reuse\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");

    const float qR = 0.010f;
    const std::vector<float> rest = {
        // Faces 0..3: 4 closer triangles at z = 2, 3, 4, 5 mm (edges 0..11)
        -0.0060f, -0.0060f, 0.0020f,   0.0060f, -0.0060f, 0.0020f,   0.0000f,  0.0080f, 0.0020f,
        -0.0060f, -0.0060f, 0.0030f,   0.0060f, -0.0060f, 0.0030f,   0.0000f,  0.0080f, 0.0030f,
        -0.0060f, -0.0060f, 0.0040f,   0.0060f, -0.0060f, 0.0040f,   0.0000f,  0.0080f, 0.0040f,
        -0.0060f, -0.0060f, 0.0050f,   0.0060f, -0.0060f, 0.0050f,   0.0000f,  0.0080f, 0.0050f,
        // Face 4: query triangle carrying eQ = (12, 13) along Y at z = 0 (edges 12..14)
         0.0000f, -0.0030f, 0.0000f,   0.0000f,  0.0030f, 0.0000f,   0.0000f,  0.0000f, -0.0080f,
        // Face 5: 5th triangle carrying opposing crossing edge eTarget = (15, 16) at z = 6.5 mm (edges 15..17)
        -0.0085f,  0.0000f, 0.0065f,   0.0085f,  0.0000f, 0.0065f,   0.0000f,  0.0080f,  0.0135f,
    };
    const std::vector<uint32_t> faces = {
         0,  1,  2,
         3,  4,  5,
         6,  7,  8,
         9, 10, 11,
        12, 13, 14,
        15, 16, 17,
    };
    const uint32_t nv = static_cast<uint32_t>(rest.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);

    for (uint32_t highRecall = 0u; highRecall <= 1u; ++highRecall) {
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_MESHLET_KNN, qR, &cfg);
        cfg.meshlet_high_recall = highRecall;
        FcdDetector* det = fcd_create(rest.data(), nv, faces.data(), nf, &cfg);
        CHECK(det != nullptr, "meshlet-knn detector create failed");
        if (!det) continue;

        const uint32_t ne = fcd_edge_count(det);
        std::vector<uint32_t> edges(static_cast<size_t>(ne) * 2u);
        fcd_get_edges(det, edges.data());
        auto findEdge = [&](uint32_t a, uint32_t b) -> uint32_t {
            const uint32_t lo = std::min(a, b), hi = std::max(a, b);
            for (uint32_t ei = 0u; ei < ne; ++ei) {
                const uint32_t u = edges[ei * 2u], v = edges[ei * 2u + 1u];
                if (std::min(u, v) == lo && std::max(u, v) == hi) return ei;
            }
            return UINT32_MAX;
        };
        const uint32_t eQ = findEdge(12u, 13u);
        const uint32_t eTarget = findEdge(15u, 16u);
        CHECK(eQ < eTarget && eTarget < ne, "expected eQ < eTarget in test mesh");

        uint32_t vtCap = 0u, eeCap = 0u;
        fcd_get_pair_capacity(det, &vtCap, &eeCap);
        const bool isK8Build = (vtCap >= nv * 8u);

        std::vector<uint32_t> vtV(vtCap), vtF(vtCap), ee0(eeCap), ee1(eeCap);
        for (int step = 0; step < 4; ++step) {
            std::vector<float> pos = rest;
            const float dx = static_cast<float>(step) * 0.0004f;
            for (uint32_t v = 15u; v <= 17u; ++v) pos[v * 3u] += dx;

            FcdDetectStats st{};
            CHECK(fcd_detect(det, pos.data(), qR, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &st) == 0,
                  "meshlet-knn detect failed");

            std::vector<bool> seenVt(static_cast<size_t>(nv) * nf, false);
            for (uint32_t i = 0u; i < st.vt_count; ++i) {
                CHECK(vtV[i] < nv && vtF[i] < nf, "invalid VT pair bounds");
                if (vtV[i] < nv && vtF[i] < nf) {
                    const size_t key = static_cast<size_t>(vtV[i]) * nf + vtF[i];
                    CHECK(!seenVt[key], "duplicate VT pair");
                    seenVt[key] = true;
                }
            }

            std::vector<bool> seenEe(static_cast<size_t>(ne) * ne, false);
            bool foundTarget = false;
            for (uint32_t i = 0u; i < st.ee_count; ++i) {
                CHECK(ee0[i] < ee1[i] && ee1[i] < ne, "non-canonical or out-of-bounds EE pair");
                if (ee0[i] < ne && ee1[i] < ne) {
                    const size_t key = static_cast<size_t>(ee0[i]) * ne + ee1[i];
                    CHECK(!seenEe[key], "duplicate EE pair");
                    seenEe[key] = true;
                    if (ee0[i] == eQ && ee1[i] == eTarget) foundTarget = true;
                }
            }

            if (isK8Build) {
                CHECKF(foundTarget, "K=8 meshlet-knn missed upper-slot VT->EE pair (%u, %u) at step %d (high=%u)",
                       eQ, eTarget, step, highRecall);
            } else {
                CHECKF(!foundTarget, "K=4 meshlet-knn unexpectedly seeded (%u, %u) without upper VT slots at step %d",
                       eQ, eTarget, step);
            }
        }
        fcd_destroy(det);
    }
}

void testDirectedVtGroupExclusion() {
    std::printf("[TEST] directed VT exclusion groups (multi-object BVH8 + Meshlet-kNN, pair-list + nearest)\n");
    // Build 3 stacked subdivided square plates (groups 0, 1, 2) separated by a 4 mm gap
    // along Z, and query ALL vertices of all 3 plates against the single concatenated
    // 3-plate mesh across W = 3 worlds. Without group filtering, every query vertex sits
    // at distance 0 from its own >= 2..6 incident triangles, crowding out cross-plate hits.
    const int gridN = 4; // (gridN+1)^2 = 25 verts, 2*gridN^2 = 32 faces per plate
    const uint32_t numBodies = 3u;
    const uint32_t vertsPerBody = static_cast<uint32_t>((gridN + 1) * (gridN + 1));
    const uint32_t facesPerBody = static_cast<uint32_t>(2 * gridN * gridN);
    const uint32_t totalVerts = numBodies * vertsPerBody;
    const uint32_t totalFaces = numBodies * facesPerBody;
    const uint32_t W = 3u;
    const float gap = 0.004f;
    const float qR = 0.008f;

    std::vector<float> restPos;
    std::vector<uint32_t> faces;
    std::vector<uint32_t> queryGroups;
    std::vector<uint32_t> faceGroups;
    for (uint32_t b = 0u; b < numBodies; ++b) {
        const uint32_t vOff = b * vertsPerBody;
        const float z = static_cast<float>(b) * gap;
        for (int iy = 0; iy <= gridN; ++iy) {
            for (int ix = 0; ix <= gridN; ++ix) {
                restPos.push_back(static_cast<float>(ix) * 0.02f);
                restPos.push_back(static_cast<float>(iy) * 0.02f);
                restPos.push_back(z);
                queryGroups.push_back(b);
            }
        }
        for (int iy = 0; iy < gridN; ++iy) {
            for (int ix = 0; ix < gridN; ++ix) {
                const uint32_t v00 = vOff + static_cast<uint32_t>(iy * (gridN + 1) + ix);
                const uint32_t v10 = v00 + 1u;
                const uint32_t v01 = v00 + static_cast<uint32_t>(gridN + 1);
                const uint32_t v11 = v01 + 1u;
                faces.push_back(v00); faces.push_back(v10); faces.push_back(v11);
                faceGroups.push_back(b);
                faces.push_back(v00); faces.push_back(v11); faces.push_back(v01);
                faceGroups.push_back(b);
            }
        }
    }

    // Replicate across W worlds with distinct world offsets and slight Z variation.
    std::vector<float> allPos(static_cast<size_t>(W) * totalVerts * 3u);
    for (uint32_t w = 0u; w < W; ++w) {
        for (uint32_t v = 0u; v < totalVerts; ++v) {
            allPos[(w * totalVerts + v) * 3u + 0u] = restPos[v * 3u + 0u] + static_cast<float>(w) * 10.0f;
            allPos[(w * totalVerts + v) * 3u + 1u] = restPos[v * 3u + 1u];
            allPos[(w * totalVerts + v) * 3u + 2u] = restPos[v * 3u + 2u];
        }
    }

    // Reject non-directed handle.
    {
        FcdConfig regCfg{};
        fcd_default_config(FCD_BACKEND_BVH8, qR, &regCfg);
        FcdDetector* regDet = fcd_create(restPos.data(), totalVerts, faces.data(), totalFaces, &regCfg);
        CHECK(regDet != nullptr, "fcd_create failed");
        CHECK(fcd_set_directed_groups(regDet, queryGroups.data(), faceGroups.data()) != 0,
              "fcd_set_directed_groups should fail on non-directed detector");
        fcd_destroy(regDet);
    }

    const FcdBackend backends[2] = { FCD_BACKEND_BVH8, FCD_BACKEND_MESHLET_KNN };
    const char* bNames[2] = { "bvh8", "meshlet" };

    for (int bi = 0; bi < 2; ++bi) {
        FcdConfig cfg{};
        fcd_default_config(backends[bi], qR, &cfg);
        FcdDetector* det = fcd_create_directed_vt(
            restPos.data(), totalVerts, faces.data(), totalFaces,
            restPos.data(), totalVerts, W, &cfg
        );
        CHECKF(det != nullptr, "fcd_create_directed_vt failed for %s", bNames[bi]);
        if (!det) continue;

        // Invalid argument checks: mismatched NULL / non-NULL must fail.
        CHECKF(fcd_set_directed_groups(det, queryGroups.data(), nullptr) != 0,
               "%s: mismatched NULL face_group_ids should fail", bNames[bi]);
        CHECKF(fcd_set_directed_groups(det, nullptr, faceGroups.data()) != 0,
               "%s: mismatched NULL query_group_ids should fail", bNames[bi]);

        // Set exclusion groups.
        CHECKF(fcd_set_directed_groups(det, queryGroups.data(), faceGroups.data()) == 0,
               "%s: fcd_set_directed_groups failed", bNames[bi]);

        uint32_t maxVt = 0u, maxEe = 0u;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        std::vector<uint32_t> outQ(maxVt), outF(maxVt);

        // Run 4 steps (exercising both discovery and temporal reuse on meshlet-knn)
        // with tiny 0.2 mm lateral drift per step.
        std::vector<float> stepPos = allPos;
        for (int step = 0; step < 4; ++step) {
            for (uint32_t w = 0u; w < W; ++w) {
                for (uint32_t v = 0u; v < totalVerts; ++v) {
                    const uint32_t b = queryGroups[v];
                    stepPos[(w * totalVerts + v) * 3u + 0u] =
                        allPos[(w * totalVerts + v) * 3u + 0u] + static_cast<float>(step * b) * 0.0002f;
                }
            }
            FcdDetectStats st{};
            CHECKF(fcd_detect_directed_vt(det, stepPos.data(), stepPos.data(), qR, outQ.data(), outF.data(), &st) == 0,
                   "%s step %d: fcd_detect_directed_vt failed", bNames[bi], step);

            uint32_t selfHits = 0u;
            std::vector<uint8_t> hasCrossHit(static_cast<size_t>(W) * totalVerts, 0u);
            for (uint32_t i = 0u; i < st.vt_count; ++i) {
                const uint32_t ql = outQ[i] % totalVerts;
                const uint32_t fl = outF[i] % totalFaces;
                if (queryGroups[ql] == faceGroups[fl]) {
                    ++selfHits;
                } else {
                    hasCrossHit[outQ[i]] = 1u;
                }
            }
            uint32_t covered = 0u;
            for (uint8_t h : hasCrossHit) covered += h;
            CHECKF(selfHits == 0u, "%s step %d: expected 0 self-group pairs, got %u", bNames[bi], step, selfHits);
            CHECKF(covered == W * totalVerts,
                   "%s step %d: expected all %u queries to hit another group, got %u",
                   bNames[bi], step, W * totalVerts, covered);
        }

        // Verify Top-1 nearest-face encoder also excludes self-group faces and hits adjacent plates.
        float* dPos = nullptr;
        int32_t* dFace = nullptr;
        float* dDist2 = nullptr;
        cudaStream_t stream = nullptr;
        CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "cudaStreamCreateWithFlags failed");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&dPos), allPos.size() * sizeof(float)) == cudaSuccess, "cudaMalloc dPos failed");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&dFace), static_cast<size_t>(W) * totalVerts * sizeof(int32_t)) == cudaSuccess, "cudaMalloc dFace failed");
        CHECK(cudaMalloc(reinterpret_cast<void**>(&dDist2), static_cast<size_t>(W) * totalVerts * sizeof(float)) == cudaSuccess, "cudaMalloc dDist2 failed");
        CHECK(cudaMemcpy(dPos, allPos.data(), allPos.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cudaMemcpy failed");
        // The copy may return before it lands on the device, and the search runs on another stream.
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "position upload failed");

        CHECKF(fcd_cuda_encode_directed_vt_nearest(det, dPos, dPos, nullptr, qR, dFace, dDist2, stream) == 1,
               "%s: fcd_cuda_encode_directed_vt_nearest failed", bNames[bi]);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "cudaStreamSynchronize failed");

        std::vector<int32_t> hFace(static_cast<size_t>(W) * totalVerts);
        std::vector<float> hDist2(static_cast<size_t>(W) * totalVerts);
        CHECK(cudaMemcpy(hFace.data(), dFace, hFace.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H face failed");
        CHECK(cudaMemcpy(hDist2.data(), dDist2, hDist2.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H dist2 failed");

        uint32_t nearestSelf = 0u, nearestMiss = 0u, nearestBadDist = 0u;
        const float expectedD2 = gap * gap;
        for (uint32_t idx = 0u; idx < W * totalVerts; ++idx) {
            const int32_t f = hFace[idx];
            if (f < 0 || static_cast<uint32_t>(f) >= totalFaces) {
                ++nearestMiss;
            } else if (faceGroups[static_cast<uint32_t>(f)] == queryGroups[idx % totalVerts]) {
                ++nearestSelf;
            } else if (std::fabs(hDist2[idx] - expectedD2) > 1e-5f) {
                ++nearestBadDist;
            }
        }
        CHECKF(nearestSelf == 0u && nearestMiss == 0u && nearestBadDist == 0u,
               "%s nearest: self=%u miss=%u badDist=%u", bNames[bi], nearestSelf, nearestMiss, nearestBadDist);

        // Clearing groups (NULL, NULL) restores unfiltered behavior where d=0 self-faces win.
        CHECKF(fcd_set_directed_groups(det, nullptr, nullptr) == 0,
               "%s: clearing groups failed", bNames[bi]);
        CHECKF(fcd_cuda_encode_directed_vt_nearest(det, dPos, dPos, nullptr, qR, dFace, dDist2, stream) == 1,
               "%s: nearest after clear failed", bNames[bi]);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "cudaStreamSynchronize failed");
        CHECK(cudaMemcpy(hDist2.data(), dDist2, hDist2.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H dist2 failed");
        uint32_t zeroHits = 0u;
        for (float d2 : hDist2) {
            if (d2 < 1e-8f) ++zeroHits;
        }
        CHECKF(zeroHits == W * totalVerts,
               "%s: after clearing groups, expected all %u queries at d2==0, got %u",
               bNames[bi], W * totalVerts, zeroHits);

        // CUDA Graph lifecycle test: capture with groups enabled -> replay -> update groups
        // in-place (merge plates 0 and 1 into group 0 so plate 0 only sees plate 2 at 2*gap
        // or misses, while plate 2 sees plate 1 at gap) -> replay without UAF -> clear with
        // (NULL, NULL) -> replay without UAF (d2==0 self-hits return).
        CHECKF(fcd_set_directed_groups(det, queryGroups.data(), faceGroups.data()) == 0,
               "%s: re-enabling groups before graph capture failed", bNames[bi]);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graphExec = nullptr;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture failed");
        CHECKF(fcd_cuda_encode_directed_vt_nearest(det, dPos, dPos, nullptr, qR, dFace, dDist2, stream) == 1,
               "%s: encode during graph capture failed", bNames[bi]);
        CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "end capture failed");
        CHECK(cudaGraphInstantiate(&graphExec, graph, 0) == cudaSuccess, "instantiate graph failed");

        // 1) Replay with original groups (0, 1, 2): all queries hit adjacent plate at d2 == gap^2.
        CHECK(cudaGraphLaunch(graphExec, stream) == cudaSuccess, "graph launch 1 failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync 1 failed");
        CHECK(cudaMemcpy(hDist2.data(), dDist2, hDist2.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H 1 failed");
        uint32_t bad1 = 0u;
        for (float d2 : hDist2) {
            if (std::fabs(d2 - expectedD2) > 1e-5f) ++bad1;
        }
        CHECKF(bad1 == 0u, "%s graph replay 1: %u queries had unexpected dist2", bNames[bi], bad1);

        // 2) Update groups in-place (merge plates 0 and 1 into group 0; plate 2 stays group 2).
        //    Plate 0's closest external plate is now plate 2 at distance 2*gap == qR (misses strict < qR).
        std::vector<uint32_t> mergedQ = queryGroups;
        std::vector<uint32_t> mergedF = faceGroups;
        for (uint32_t& g : mergedQ) if (g == 1u) g = 0u;
        for (uint32_t& g : mergedF) if (g == 1u) g = 0u;
        CHECKF(fcd_set_directed_groups(det, mergedQ.data(), mergedF.data()) == 0,
               "%s: in-place group update failed", bNames[bi]);
        CHECK(cudaGraphLaunch(graphExec, stream) == cudaSuccess, "graph launch 2 failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync 2 failed");
        CHECK(cudaMemcpy(hFace.data(), dFace, hFace.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H 2 failed");
        uint32_t bad2 = 0u;
        for (uint32_t w = 0u; w < W; ++w) {
            for (uint32_t v = 0u; v < vertsPerBody; ++v) {
                // Plate 0 queries (group 0) must not hit plate 0 or plate 1 (also group 0).
                const int32_t f = hFace[w * totalVerts + v];
                if (f >= 0 && mergedF[static_cast<uint32_t>(f)] == 0u) ++bad2;
            }
        }
        CHECKF(bad2 == 0u, "%s graph replay 2 (in-place update): %u stale self-group hits", bNames[bi], bad2);

        // 3) Clear groups with (NULL, NULL) and replay the same graph: zero UAF, self-hits at d2==0 return.
        CHECKF(fcd_set_directed_groups(det, nullptr, nullptr) == 0,
               "%s: clear groups while graph alive failed", bNames[bi]);
        CHECK(cudaGraphLaunch(graphExec, stream) == cudaSuccess, "graph launch 3 failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync 3 failed");
        CHECK(cudaMemcpy(hDist2.data(), dDist2, hDist2.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H 3 failed");
        uint32_t zeroHits3 = 0u;
        for (float d2 : hDist2) {
            if (d2 < 1e-8f) ++zeroHits3;
        }
        CHECKF(zeroHits3 == W * totalVerts,
               "%s graph replay 3 (cleared): expected all %u queries at d2==0, got %u",
               bNames[bi], W * totalVerts, zeroHits3);

        cudaGraphExecDestroy(graphExec);
        cudaGraphDestroy(graph);

        cudaFree(dPos);
        cudaFree(dFace);
        cudaFree(dDist2);
        cudaStreamDestroy(stream);
        fcd_destroy(det);
    }
}

// Make the grid-hash workspace allocation fail partway through on first selection, then
// let the retry succeed. The failed attempt must not keep any of the partial workspace.
void testGridHashAllocationRetry() {
    std::printf("[test] grid-hash allocation retry after a failed allocation\n");
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(128, 0.01f, 0.004f, pos, faces);
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    const float qR = 0.01f;
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_ST_KNN, qR, &cfg);
    FcdDetectStats stats{};

    // Selecting grid-hash on an ST-kNN detector allocates only the grid-hash workspace.
    FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
    CHECK(det != nullptr, "st-knn create failed");
    if (!det) return;
    CHECK(fcd_detect(det, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &stats) == 0, "st-knn detect failed");

    fcd_test_fail_grid_hash_alloc(1);
    fcd_set_backend(det, FCD_BACKEND_GRID_HASH);
    CHECK(fcd_detect(det, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &stats) == -1,
          "grid-hash detect should fail while the allocation fails");
    fcd_test_fail_grid_hash_alloc(0);
    const uint32_t kept = fcd_test_grid_hash_buffer_count(det);
    CHECKF(kept == 0u, "failed grid-hash allocation kept %u buffers", kept);

    CHECK(fcd_detect(det, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &stats) == 0,
          "grid-hash detect failed after the allocation recovered");
    CHECKF(stats.vt_count > 0u && stats.ee_count > 0u, "grid-hash retry found (%u, %u) pairs", stats.vt_count, stats.ee_count);
    fcd_destroy(det);
}

void testBvhHighRecallAndCudaGraph() {
    std::printf("[test] bvh8 Tier-2 high-recall CFL refresh, stop-after-jump, buffer swap & CUDA Graph\n");
    std::vector<float> farPos, closePos, midPos;
    std::vector<uint32_t> faces;
    makeTwoSheets(12, 0.01f, 0.05f, farPos, faces);
    makeTwoSheets(12, 0.01f, 0.002f, closePos, faces);
    makeTwoSheets(12, 0.01f, 0.003f, midPos, faces);
    const uint32_t nv = static_cast<uint32_t>(farPos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    const float qR = 0.0075f;

    // Fresh stride-2 cold step-0 detector provides the exact Top-8 reference on closePos & midPos.
    FcdConfig amortCfg{};
    fcd_default_config(FCD_BACKEND_BVH8, qR, &amortCfg);
    amortCfg.bvh_stride = 2u;
    FcdDetector* refTop8Close = fcd_create(farPos.data(), nv, faces.data(), nf, &amortCfg);
    FcdDetector* refTop8Mid = fcd_create(farPos.data(), nv, faces.data(), nf, &amortCfg);
    CHECK(refTop8Close != nullptr && refTop8Mid != nullptr, "refTop8 bvh8 create failed");
    if (!refTop8Close || !refTop8Mid) {
        if (refTop8Close) fcd_destroy(refTop8Close);
        if (refTop8Mid) fcd_destroy(refTop8Mid);
        return;
    }
    FcdDetectStats exactCloseStats{}, exactMidStats{};
    CHECK(fcd_detect(refTop8Close, closePos.data(), qR, nullptr, nullptr, nullptr, nullptr, &exactCloseStats) == 0,
          "refTop8Close detect failed");
    CHECK(fcd_detect(refTop8Mid, midPos.data(), qR, nullptr, nullptr, nullptr, nullptr, &exactMidStats) == 0,
          "refTop8Mid detect failed");
    CHECK(exactCloseStats.vt_count > 0u && exactCloseStats.ee_count > 0u, "refTop8Close found no contacts");

    FcdDetector* amortDet = fcd_create(farPos.data(), nv, faces.data(), nf, &amortCfg);
    FcdDetector* highDet = fcd_create(farPos.data(), nv, faces.data(), nf, &amortCfg);
    CHECK(amortDet != nullptr && highDet != nullptr, "amortized/high bvh8 create failed");
    if (!amortDet || !highDet) {
        fcd_destroy(refTop8Close);
        fcd_destroy(refTop8Mid);
        if (amortDet) fcd_destroy(amortDet);
        if (highDet) fcd_destroy(highDet);
        return;
    }
    fcd_set_bvh_high_recall(highDet, 1);

    // Step 0 (even): sheets 5 cm apart (0 contacts).
    FcdDetectStats s0Amort{}, s0High{};
    CHECK(fcd_detect(amortDet, farPos.data(), qR, nullptr, nullptr, nullptr, nullptr, &s0Amort) == 0, "s0 amort");
    CHECK(fcd_detect(highDet, farPos.data(), qR, nullptr, nullptr, nullptr, nullptr, &s0High) == 0, "s0 high");
    CHECK(s0Amort.vt_count == 0u && s0High.vt_count == 0u, "s0 unexpected contacts");

    // Step 1 (odd): sudden jump to 2 mm separation (> 0.25r prediction error).
    // Default Tier-3 amortized BVH8 skips odd steps; Tier-2 high-recall refreshes on device.
    FcdDetectStats s1Amort{}, s1High{};
    CHECK(fcd_detect(amortDet, closePos.data(), qR, nullptr, nullptr, nullptr, nullptr, &s1Amort) == 0, "s1 amort");
    CHECK(fcd_detect(highDet, closePos.data(), qR, nullptr, nullptr, nullptr, nullptr, &s1High) == 0, "s1 high");
    CHECK(s1Amort.vt_count == 0u && s1Amort.ee_count == 0u, "Tier-3 amort should skip odd step 1");
    CHECKF(s1High.vt_count == exactCloseStats.vt_count && s1High.ee_count == exactCloseStats.ee_count,
           "Tier-2 odd-step refresh mismatch: got (%u, %u), expected (%u, %u)",
           s1High.vt_count, s1High.ee_count, exactCloseStats.vt_count, exactCloseStats.ee_count);

    // Step 2 (even): resting at 2 mm after 50 mm -> 2 mm jump (lookahead predicts -22 mm, so Pass 2
    // current-pose union must preserve all 2 mm contacts!).
    FcdDetectStats s2High{};
    CHECK(fcd_detect(highDet, closePos.data(), qR, nullptr, nullptr, nullptr, nullptr, &s2High) == 0, "s2 high");
    CHECKF(s2High.vt_count >= exactCloseStats.vt_count && s2High.ee_count >= exactCloseStats.ee_count,
           "Tier-2 stop-after-jump step 2 lost contacts: got (%u, %u), expected >= (%u, %u)",
           s2High.vt_count, s2High.ee_count, exactCloseStats.vt_count, exactCloseStats.ee_count);

    uint32_t maxVt = 0u, maxEe = 0u;
    fcd_get_pair_capacity(highDet, &maxVt, &maxEe);
    DeviceDetectBuffers dbuf, dbufReplacement;
    CHECK(dbuf.alloc(closePos, maxVt, maxEe), "dbuf alloc failed");
    CHECK(dbufReplacement.alloc(closePos, maxVt, maxEe), "dbufReplacement alloc failed");
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream create failed");
    if (dbuf.d_pos && dbufReplacement.d_pos && stream) {
        // Zero-copy replacement output buffer on a stationary odd step must force a refresh into the new buffer.
        fcd_reset(highDet);
        CHECK(fcd_cuda_encode_detect(highDet, dbuf.d_pos, qR, dbuf.d_vtV, dbuf.d_vtF,
                                     dbuf.d_ee0, dbuf.d_ee1, dbuf.d_counters, 0, 0, stream) == 1,
              "step 0 into dbuf failed");
        CHECK(fcd_cuda_encode_detect(highDet, dbuf.d_pos, qR, dbufReplacement.d_vtV, dbufReplacement.d_vtF,
                                     dbufReplacement.d_ee0, dbufReplacement.d_ee1, dbufReplacement.d_counters,
                                     0, 0, stream) == 1,
              "step 1 replacement output buffer encode failed");
        uint32_t repCounts[2]{};
        CHECK(cudaMemcpyAsync(repCounts, dbufReplacement.d_counters, sizeof(repCounts),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess, "repCounts memcpy");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "repCounts sync");
        CHECKF(repCounts[0] == exactCloseStats.vt_count && repCounts[1] == exactCloseStats.ee_count,
               "replacement output buffer not populated on odd step: (%u, %u) vs (%u, %u)",
               repCounts[0], repCounts[1], exactCloseStats.vt_count, exactCloseStats.ee_count);

        // Full 4-step (`2 * bvh_stride`) CUDA Graph cycle after step-0 warm-up, replayed across moving frames.
        fcd_reset(highDet);
        CHECK(cudaMemcpyAsync(dbuf.d_pos, farPos.data(), farPos.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream) == cudaSuccess, "warm farPos copy");
        CHECK(fcd_cuda_encode_detect(highDet, dbuf.d_pos, qR, dbuf.d_vtV, dbuf.d_vtF,
                                     dbuf.d_ee0, dbuf.d_ee1, dbuf.d_counters, 0, 0, stream) == 1,
              "warm step 0 encode failed");
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "warm step 0 sync");

        cudaGraph_t cycleGraph = nullptr;
        cudaGraphExec_t cycleExec = nullptr;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture 4-step cycle");
        for (int s = 0; s < 4; ++s) {
            CHECK(fcd_cuda_encode_detect(highDet, dbuf.d_pos, qR, dbuf.d_vtV, dbuf.d_vtF,
                                         dbuf.d_ee0, dbuf.d_ee1, dbuf.d_counters, 0, 0, stream) == 1,
                  "4-step cycle encode failed");
        }
        CHECK(cudaStreamEndCapture(stream, &cycleGraph) == cudaSuccess && cycleGraph != nullptr,
              "end capture 4-step cycle");
        if (cycleGraph) {
            CHECK(instantiateGraph(&cycleExec, cycleGraph) == cudaSuccess && cycleExec != nullptr,
                  "instantiate 4-step cycle");
            if (cycleExec) {
                const std::vector<float>* replayFrames[3] = { &closePos, &farPos, &midPos };
                const FcdDetectStats expected[3] = { exactCloseStats, FcdDetectStats{0u, 0u, 0.0}, exactMidStats };
                for (int r = 0; r < 3; ++r) {
                    CHECK(cudaMemcpyAsync(dbuf.d_pos, replayFrames[r]->data(),
                                          replayFrames[r]->size() * sizeof(float),
                                          cudaMemcpyHostToDevice, stream) == cudaSuccess, "replay frame copy");
                    CHECK(cudaGraphLaunch(cycleExec, stream) == cudaSuccess, "launch 4-step cycle");
                    uint32_t counts[2]{};
                    CHECK(cudaMemcpyAsync(counts, dbuf.d_counters, sizeof(counts),
                                          cudaMemcpyDeviceToHost, stream) == cudaSuccess, "replay counts copy");
                    CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "replay sync");
                    CHECKF(counts[0] == expected[r].vt_count && counts[1] == expected[r].ee_count,
                           "4-step CUDA Graph replay %d mismatch: (%u, %u) vs (%u, %u)",
                           r, counts[0], counts[1], expected[r].vt_count, expected[r].ee_count);
                }
                cudaGraphExecDestroy(cycleExec);
            }
            cudaGraphDestroy(cycleGraph);
        }
    }
    if (stream) cudaStreamDestroy(stream);

    fcd_destroy(highDet);
    fcd_destroy(amortDet);
    fcd_destroy(refTop8Mid);
    fcd_destroy(refTop8Close);
}

void testAmortizedBvhNonFiniteRecovery() {
    std::printf("[test] amortized bvh8 finds every pair once non-finite positions become finite again\n");
    // Two still triangles 6 mm apart, all six vertex-face and nine edge-edge pairs in range. The
    // positions are bad for one full stride, so the first finite step searches and has bad history.
    const std::vector<float> pos = {
        0.0f, 0.0f, -0.003f,  0.002f, 0.0f, -0.003f,  0.0f, 0.002f, -0.003f,
        0.0f, 0.0f,  0.003f,  0.002f, 0.0f,  0.003f,  0.0f, 0.002f,  0.003f,
    };
    const std::vector<uint32_t> faces = { 0u, 1u, 2u, 3u, 4u, 5u };
    const float radius = 0.007f;
    for (uint32_t highRecall : { 0u, 1u }) {
        for (uint32_t stride : { 1u, 2u, 4u, 6u }) {
            for (float bad : { std::nanf(""), INFINITY, -INFINITY }) {
                for (size_t badFloats : { size_t(1), pos.size() }) {
                    FcdConfig cfg{};
                    fcd_default_config(FCD_BACKEND_BVH8, radius, &cfg);
                    cfg.bvh_stride = stride;
                    FcdDetector* det = fcd_create(pos.data(), 6u, faces.data(), 2u, &cfg);
                    CHECKF(det != nullptr, "bvh8 stride %u create failed", stride);
                    if (!det) continue;
                    fcd_set_bvh_high_recall(det, static_cast<int>(highRecall));
                    std::vector<float> badPos = pos;
                    std::fill_n(badPos.begin(), badFloats, bad);
                    for (uint32_t step = 0u; step < 5u * stride; ++step) {
                        const bool isBad = step / stride == 1u;
                        FcdDetectStats st{};
                        CHECK(fcd_detect(det, (isBad ? badPos : pos).data(), radius,
                                         nullptr, nullptr, nullptr, nullptr, &st) == 0, "bvh8 detect");
                        CHECKF(isBad || (st.vt_count == 6u && st.ee_count == 9u),
                               "bvh8 stride %u high recall %u, %zu floats at %g, step %u: got (%u, %u), expected (6, 9)",
                               stride, highRecall, badFloats, bad, step, st.vt_count, st.ee_count);
                    }
                    fcd_destroy(det);
                }
            }
        }
    }
}

void testBvhRecoveringVertexKeepsTheCorrectivePass() {
    std::printf("[test] a vertex that turns finite again still triggers the corrective bvh8 pass\n");
    // The upper triangle moves too little to count as fast, but its extrapolated position is out of
    // range. Only the corrective pass finds the pairs, and only the recovering vertex asks for it.
    const float radius = 0.007f;
    auto pose = [](float gap) {
        return std::vector<float>{
            0.0f, 0.0f, 0.0f,  0.002f, 0.0f, 0.0f,  0.0f, 0.002f, 0.0f,
            0.0f, 0.0f, gap,   0.002f, 0.0f, gap,   0.0f, 0.002f, gap,
        };
    };
    const std::vector<uint32_t> faces = { 0u, 1u, 2u, 3u, 4u, 5u };
    for (int highRecall : { 0, 1 }) {
        const std::vector<float> before = pose(highRecall ? 0.0035f : 0.0086f);
        const std::vector<float> after = pose(highRecall ? 0.0060f : 0.0074f);
        for (float bad : { std::nanf(""), INFINITY, -INFINITY }) {
            FcdConfig cfg{};
            fcd_default_config(FCD_BACKEND_BVH8, radius, &cfg);
            cfg.bvh_stride = 2u;
            FcdDetector* det = fcd_create(before.data(), 6u, faces.data(), 2u, &cfg);
            CHECK(det != nullptr, "bvh8 corrective pass create failed");
            if (!det) continue;
            fcd_set_bvh_high_recall(det, highRecall);
            std::vector<float> badBefore = before;
            badBefore[3] = bad;
            FcdDetectStats st{};
            for (int step = 0; step < 5; ++step) {
                const std::vector<float>& p = step < 2 ? before : step < 4 ? badBefore : after;
                CHECK(fcd_detect(det, p.data(), radius, nullptr, nullptr, nullptr, nullptr, &st) == 0, "bvh8 detect");
            }
            CHECKF(st.vt_count == 6u && st.ee_count == 9u,
                   "bvh8 corrective pass, high recall %d, vertex at %g: got (%u, %u), expected (6, 9)",
                   highRecall, bad, st.vt_count, st.ee_count);
            fcd_destroy(det);
        }
    }
}

// The diagonal of a ground made of two triangles is a query whose box holds the whole sheet, but only the corner of the
// sheet is within reach. The sheet is flat, so the distance of each of its edges from the diagonal has a closed form.
void testBvhLongEdge() {
    std::printf("[test] bvh8: diagonal of a large ground below the corner of a sheet\n");
    constexpr uint32_t n = 24u;
    constexpr float h = 0.005f, height = 0.004f, radius = 0.0075f;
    std::vector<float> pos = {-1.0f, -1.0f, 0.0f, 1.2f, -1.0f, 0.0f, 1.2f, 1.2f, 0.0f, -1.0f, 1.2f, 0.0f};
    std::vector<uint32_t> faces = {0u, 1u, 2u, 0u, 2u, 3u};
    uint32_t seed = 1u;
    auto jitter = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return 0.2f * h * (static_cast<float>(seed >> 8) / 8388608.0f - 1.0f);
    };
    std::vector<float> sheet;
    for (uint32_t i = 0; i < n * n; ++i) {
        const uint32_t v = 4u + i;
        sheet.push_back(h * static_cast<float>(i % n) + jitter());
        sheet.push_back(h * (static_cast<float>(i / n) - static_cast<float>(n - 1u)) + jitter());
        pos.insert(pos.end(), {sheet[2u * i], sheet[2u * i + 1u], height});
        if (i % n + 1u < n && i / n + 1u < n) faces.insert(faces.end(), {v, v + 1u, v + n, v + 1u, v + n + 1u, v + n});
    }

    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_BVH8, radius, &cfg);
    cfg.bvh_stride = 1u;
    FcdDetector* det = fcd_create(pos.data(), static_cast<uint32_t>(pos.size() / 3), faces.data(), static_cast<uint32_t>(faces.size() / 3), &cfg);
    CHECK(det != nullptr, "bvh8 creation failed");
    if (!det) return;
    std::vector<uint32_t> edges(size_t(fcd_edge_count(det)) * 2u);
    fcd_get_edges(det, edges.data());
    uint32_t diagonal = 0u, maxVt = 0u, maxEe = 0u;
    while (edges[2u * diagonal] != 0u || edges[2u * diagonal + 1u] != 2u) ++diagonal;
    fcd_get_pair_capacity(det, &maxVt, &maxEe);
    std::vector<uint32_t> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);
    int reached = 0;
    for (int step = 0; step < 24; ++step) {   // the corner moves across the diagonal, along it, and back
        const float across = h * (1.6f - 0.15f * static_cast<float>(step)), along = 0.031f * static_cast<float>(step % 5);
        for (uint32_t i = 0; i < n * n; ++i) {
            pos[12u + 3u * i] = sheet[2u * i] + across + along;
            pos[13u + 3u * i] = sheet[2u * i + 1u] - across + along;
        }
        std::vector<double> want, got;
        auto distance = [&](uint32_t e) {
            const uint32_t a = edges[2u * e], b = edges[2u * e + 1u];
            const double da = double(pos[3u * a]) - pos[3u * a + 1u], db = double(pos[3u * b]) - pos[3u * b + 1u];
            const double beside = da * db <= 0.0 ? 0.0 : std::min(std::fabs(da), std::fabs(db));
            return std::sqrt(0.5 * beside * beside + double(height) * height);
        };
        for (uint32_t e = 0; e < edges.size() / 2u; ++e) {
            if (edges[2u * e] >= 4u && distance(e) < radius) want.push_back(distance(e));
        }
        FcdDetectStats stats{};
        CHECK(fcd_detect(det, pos.data(), radius, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stats) == 0, "bvh8 detect failed");
        for (uint32_t i = 0; i < stats.ee_count; ++i) if (ee0[i] == diagonal) got.push_back(distance(ee1[i]));
        std::sort(want.begin(), want.end());
        std::sort(got.begin(), got.end());
        for (auto* d : {&want, &got}) if (d->size() > 4u) d->resize(4u);   // bvh8 keeps at least four
        bool same = want.size() == got.size();
        for (size_t i = 0; same && i < want.size(); ++i) same = std::fabs(want[i] - got[i]) < 1e-3 * radius;
        CHECKF(same, "step %d: the diagonal has %zu targets, expected the nearest %zu", step, got.size(), want.size());
        reached += !want.empty();
    }
    CHECK(reached > 12, "the sheet hardly ever reaches the diagonal");
    fcd_destroy(det);
}

void testAmortizedBvhRadiusGrowth() {
    std::printf("[test] amortized bvh8 searches when the query radius grows between searches\n");
    // Two still triangles 6 mm apart. All six vertex-face and nine edge-edge pairs enter range
    // together when the radius goes from 5 to 7 mm.
    const std::vector<float> pos = {
        0.0f, 0.0f, -0.003f,  0.002f, 0.0f, -0.003f,  0.0f, 0.002f, -0.003f,
        0.0f, 0.0f,  0.003f,  0.002f, 0.0f,  0.003f,  0.0f, 0.002f,  0.003f,
    };
    const std::vector<uint32_t> faces = { 0u, 1u, 2u, 3u, 4u, 5u };
    const float narrow = 0.005f, wide = 0.007f;
    // Single-step pulses, a held radius and a shrink followed by regrowth.
    const float radii[] = { narrow, wide, narrow, wide, wide, narrow, narrow, wide, narrow, wide, wide, wide };

    for (uint32_t stride : { 1u, 2u, 4u, 6u }) {
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_BVH8, narrow, &cfg);
        cfg.bvh_stride = stride;
        FcdDetector* det = fcd_create(pos.data(), 6u, faces.data(), 2u, &cfg);
        CHECKF(det != nullptr, "bvh8 stride %u create failed", stride);
        if (!det) continue;

        auto detect = [&](float radius) {
            FcdDetectStats st{};
            CHECK(fcd_detect(det, pos.data(), radius, nullptr, nullptr, nullptr, nullptr, &st) == 0, "bvh8 detect");
            if (radius == wide) {
                CHECKF(st.vt_count == 6u && st.ee_count == 9u,
                       "bvh8 stride %u at 7 mm: got (%u, %u), expected (6, 9)", stride, st.vt_count, st.ee_count);
            }
            return st;
        };
        for (float radius : radii) (void)detect(radius);

        // A radius that does not grow keeps the schedule and reuses the wide pairs.
        fcd_reset(det);
        CHECK(detect(wide).gpu_ms > 0.0, "bvh8 step 0 did not search");
        for (uint32_t s = 1u; s < stride; ++s) {
            CHECKF(detect(s % 2u ? narrow : wide).gpu_ms == 0.0, "bvh8 stride %u searched at step %u", stride, s);
        }

        // The pairs of a detour through another backend can also be too narrow to reuse.
        fcd_reset(det);
        (void)detect(wide);
        fcd_set_backend(det, FCD_BACKEND_ST_KNN);
        (void)detect(narrow);
        fcd_set_backend(det, FCD_BACKEND_BVH8);
        (void)detect(wide);

        // The stream entry point follows the same rule and reports whether it enqueued work.
        uint32_t maxVt = 0u, maxEe = 0u, counts[2]{};
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        DeviceDetectBuffers buf;
        CHECK(buf.alloc(pos, maxVt, maxEe), "bvh8 radius buffers");
        fcd_reset(det);
        const float streamRadii[] = { narrow, narrow, wide, wide };
        for (uint32_t s = 0u; s < 4u; ++s) {
            const int32_t runs = (s % stride == 0u || s == 2u) ? 1 : 0;
            CHECKF(fcd_cuda_encode_detect(det, buf.d_pos, streamRadii[s], buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
                                          buf.d_counters, 0, 0, nullptr) == runs,
                   "bvh8 stride %u stream step %u: expected return %d", stride, s, runs);
        }
        CHECK(cudaMemcpy(counts, buf.d_counters, sizeof(counts), cudaMemcpyDeviceToHost) == cudaSuccess, "bvh8 counts");
        CHECKF(counts[0] == 6u && counts[1] == 9u, "bvh8 stride %u stream counts (%u, %u), expected (6, 9)",
               stride, counts[0], counts[1]);

        // Alternate the private host outputs with stream outputs between scheduled
        // searches. Neither set can reuse the other one's counters or pairs.
        fcd_reset(det);
        (void)detect(narrow);
        CHECK(fcd_cuda_encode_detect(det, buf.d_pos, narrow, buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
                                     buf.d_counters, 0, 0, nullptr) == 1, "new stream outputs must be filled");
        CHECK(cudaMemcpy(counts, buf.d_counters, sizeof(counts), cudaMemcpyDeviceToHost) == cudaSuccess, "stream counts");
        CHECK(counts[0] == 0u && counts[1] == 0u, "stream retained wide pairs");
        fcd_reset(det);
        CHECK(fcd_cuda_encode_detect(det, buf.d_pos, wide, buf.d_vtV, buf.d_vtF, buf.d_ee0, buf.d_ee1,
                                     buf.d_counters, 0, 0, nullptr) == 1, "initial stream search");
        CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess, "stream sync");
        (void)detect(wide);
        fcd_destroy(det);
    }
}

void testBvhFaceFrameKeepsNearContacts() {
    std::printf("[test] bvh8 keeps a vertex-face contact whatever the face frame's origin\n");
    // Vertex 0 sets the frame, vertex 1 queries, face 0 must be found.
    using Vec = std::vector<float>;
    const float u = 1.0f / 4096.0f;
    auto addTri = [](Vec& pos, float x, float y, float s) {
        const float t[] = { x, y - s, -s, x, y + s, -s, x, y, 1.5f * s };
        pos.insert(pos.end(), t, t + 9);
    };
    // Stride 2 keeps eight contacts per vertex. A face that jumped can enter one search late there, so
    // each frame is searched twice.
    auto findsAt = [](uint32_t stride, const Vec& rest, const std::vector<Vec>& frames,
                      const std::vector<uint32_t>& faces, float radius) {
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_BVH8, radius, &cfg);
        cfg.bvh_stride = stride;
        FcdDetector* det = fcd_create(rest.data(), static_cast<uint32_t>(rest.size() / 3), faces.data(),
                                      static_cast<uint32_t>(faces.size() / 3), &cfg);
        CHECK(det != nullptr, "bvh8 face frame create");
        if (!det) return false;
        uint32_t maxVt = 0u, maxEe = 0u;
        fcd_get_pair_capacity(det, &maxVt, &maxEe);
        std::vector<uint32_t> v(maxVt), f(maxVt), e0(maxEe), e1(maxEe);
        FcdDetectStats st{};
        for (const Vec& pos : frames) {
            for (uint32_t s = 0u; s < 2u * stride; ++s) {
                CHECK(fcd_detect(det, pos.data(), radius, v.data(), f.data(), e0.data(), e1.data(), &st) == 0, "bvh8 detect");
            }
        }
        fcd_destroy(det);
        for (uint32_t i = 0u; i < std::min(st.vt_count, maxVt); ++i) if (v[i] == 1u && f[i] == 0u) return true;
        return false;
    };
    auto expect = [&](const char* what, float value, const Vec& rest, const std::vector<Vec>& frames,
                      const std::vector<uint32_t>& faces, float radius) {
        for (uint32_t stride : { 1u, 2u }) {
            CHECKF(findsAt(stride, rest, frames, faces, radius), "bvh8 stride %u lost the contact: %s %g", stride, what, value);
        }
    };

    // The query's relative position rounds by up to 2^-9 at x = 49152 from the frame, and by up to 2^-16
    // at 384. Both true distances are inside the 2.4 mm crease radius.
    for (const auto& [frameX, queryX] : { std::pair<float, float>{ 49152.0f, 9.0f * u }, { 384.0f, 0.002398f } }) {
        Vec crease = { frameX, 60000.0f, 0.0f, queryX, 60000.0f, 0.0f };
        addTri(crease, 0.0f, 60000.0f, 20.0f);
        crease.insert(crease.end(), { 60.0f, 60050.0f, 50.0f });
        expect("1-ring face inside the crease radius, frame x", frameX, crease, { crease }, { 2u, 3u, 4u, 1u, 2u, 5u }, 50.0f);
    }

    // Eight warm faces at 11/4096 tighten the search before face 0 arrives at 9/4096.
    auto warm = [&](float x) {
        Vec pos = { 49152.0f, 60000.0f, 0.0f, 9.0f * u, 60000.0f, 0.0f };
        addTri(pos, x, 60000.0f, 20.0f);
        for (int i = 0; i < 8; ++i) addTri(pos, 20.0f * u, 60000.0f, 20.0f + static_cast<float>(i));
        return pos;
    };
    std::vector<uint32_t> faces;
    for (uint32_t i = 0u; i < 27u; ++i) faces.push_back(i + 2u);
    expect("face closer than the warm set, radius", 50.0f, warm(-100.0f), { warm(-100.0f), warm(0.0f) }, faces, 50.0f);

    // A NaN coordinate of vertex 0 must not hide the faces of the other vertices.
    for (float radius : { 1.0f / 512.0f, 1.0f / 128.0f }) {
        Vec rest = { 0.0f, 128.0f, 0.0f, 0.0f, 128.0f, 0.0f };
        addTri(rest, 1.0f / 1024.0f, 128.0f, 1.0f);
        Vec bad = rest;
        bad[0] = NAN;
        expect("finite vertex 0, radius", radius, rest, { rest }, { 2u, 3u, 4u }, radius);
        expect("NaN vertex 0, radius", radius, rest, { bad }, { 2u, 3u, 4u }, radius);
    }
}

// Regular high-recall meshlet-knn (s=6): full discovery (F), VT-only refresh (T), and reuse (R) steps.
constexpr float kHighRadius = 0.0075f;
constexpr uint32_t kModeR = 0u, kModeF = 1u, kModeT = 2u;
using PairList = std::vector<std::pair<uint32_t, uint32_t>>;

struct HighMeshlet {
    struct State { uint32_t mode, age, step; float budget; uint32_t words, virtuals; };

    FcdDetector* det = nullptr;
    uint32_t nv = 0u, nf = 0u, ne = 0u, vtCap = 0u, eeCap = 0u;
    std::vector<uint32_t> edges, vtV, vtF, ee0, ee1;
    PairList vt, ee;

    HighMeshlet(const std::vector<float>& rest, const std::vector<uint32_t>& faces, float radius = kHighRadius) {
        nv = static_cast<uint32_t>(rest.size() / 3u);
        nf = static_cast<uint32_t>(faces.size() / 3u);
        FcdConfig cfg{};
        fcd_default_config(FCD_BACKEND_MESHLET_KNN, radius, &cfg);
        cfg.meshlet_high_recall = 1u;
        det = fcd_create(rest.data(), nv, faces.data(), nf, &cfg);
        CHECK(det != nullptr, "high-recall meshlet create failed");
        if (!det) return;
        ne = fcd_edge_count(det);
        edges.resize(static_cast<size_t>(ne) * 2u);
        fcd_get_edges(det, edges.data());
        fcd_get_pair_capacity(det, &vtCap, &eeCap);
        vtV.resize(vtCap); vtF.resize(vtCap); ee0.resize(eeCap); ee1.resize(eeCap);
    }
    ~HighMeshlet() { if (det) fcd_destroy(det); }
    HighMeshlet(const HighMeshlet&) = delete;
    HighMeshlet& operator=(const HighMeshlet&) = delete;

    uint32_t edge(uint32_t a, uint32_t b) const {
        for (uint32_t e = 0u; e < ne; ++e) {
            const uint32_t u = edges[2u * e], v = edges[2u * e + 1u];
            if ((u == a && v == b) || (u == b && v == a)) return e;
        }
        CHECKF(false, "missing edge (%u, %u)", a, b);
        return 0u;
    }

    // Sort and validate the pairs. EE pairs become undirected, because FCD_EE_BOTH_SIDES may emit both directions.
    void setPairs(uint32_t vtCount, uint32_t eeCount) {
        vt.clear();
        ee.clear();
        CHECK(vtCount <= vtCap && eeCount <= eeCap, "pair count exceeds capacity");
        for (uint32_t i = 0u; i < std::min(vtCount, vtCap); ++i) vt.emplace_back(vtV[i], vtF[i]);
        for (uint32_t i = 0u; i < std::min(eeCount, eeCap); ++i) ee.emplace_back(ee0[i], ee1[i]);
        for (PairList* list : {&vt, &ee}) {
            std::sort(list->begin(), list->end());
            CHECK(std::adjacent_find(list->begin(), list->end()) == list->end(), "duplicate pair");
        }
        for (const auto& p : vt) CHECK(p.first < nv && p.second < nf, "VT pair out of range");
        for (auto& p : ee) {
            CHECK(p.first < ne && p.second < ne && p.first != p.second, "EE pair out of range");
            if (!kBothSides) CHECK(p.first < p.second, "EE pair emitted by the wrong owner");
            if (p.first > p.second) std::swap(p.first, p.second);
        }
        std::sort(ee.begin(), ee.end());
        ee.erase(std::unique(ee.begin(), ee.end()), ee.end());
    }

    void detect(const std::vector<float>& pos, float radius = kHighRadius) {
        FcdDetectStats st{};
        CHECK(fcd_detect(det, pos.data(), radius, vtV.data(), vtF.data(), ee0.data(), ee1.data(), &st) == 0,
              "high-recall meshlet detect failed");
        setPairs(st.vt_count, st.ee_count);
    }

    // The stride-1 result: every step is a full discovery without history.
    void detectFresh(const std::vector<float>& pos, float radius = kHighRadius) {
        fcd_reset(det);
        detect(pos, radius);
    }

    void encode(const DeviceDetectBuffers& b, const float* d_pos, cudaStream_t stream, float radius = kHighRadius) {
        CHECK(fcd_cuda_encode_detect(det, d_pos, radius, b.d_vtV, b.d_vtF, b.d_ee0, b.d_ee1, b.d_counters,
                                     0u, 0u, stream) == 1, "high-recall meshlet encode failed");
    }

    void read(const DeviceDetectBuffers& b) {
        uint32_t counts[2] = {};
        bool ok = cudaMemcpy(counts, b.d_counters, sizeof(counts), cudaMemcpyDeviceToHost) == cudaSuccess;
        ok = ok && cudaMemcpy(vtV.data(), b.d_vtV, vtCap * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        ok = ok && cudaMemcpy(vtF.data(), b.d_vtF, vtCap * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        ok = ok && cudaMemcpy(ee0.data(), b.d_ee0, eeCap * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        ok = ok && cudaMemcpy(ee1.data(), b.d_ee1, eeCap * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        CHECK(ok, "pair readback failed");
        setPairs(counts[0], counts[1]);
    }

    State state() const {
        uint32_t w[6] = {};
        CHECK(fcd_test_meshlet_state(det, w) == 0, "meshlet state hook failed");
        State s{w[0], w[1], w[2], 0.0f, w[4], w[5]};
        std::memcpy(&s.budget, &w[3], sizeof(float));
        return s;
    }

    std::vector<float> anchors() const {
        std::vector<float> xyz(static_cast<size_t>(nv) * 3u);
        CHECK(fcd_test_meshlet_anchors(det, xyz.data()) == 0, "meshlet anchor hook failed");
        return xyz;
    }

    void expect(uint32_t mode, uint32_t age, const char* name, size_t step) const {
        const State s = state();
        CHECKF(s.mode == mode && s.age == age, "%s step %zu: mode %u age %u, expected mode %u age %u",
               name, step, s.mode, s.age, mode, age);
        if (mode != kModeR) CHECKF(s.budget == 0.0f, "%s step %zu: budget %g after a VT discovery", name, step, s.budget);
    }
};

void expectSamePairs(const HighMeshlet& a, const HighMeshlet& b, const char* name, size_t step) {
    CHECKF(a.vt == b.vt, "%s step %zu: VT pairs differ (%zu, %zu)", name, step, a.vt.size(), b.vt.size());
    CHECKF(a.ee == b.ee, "%s step %zu: EE pairs differ (%zu, %zu)", name, step, a.ee.size(), b.ee.size());
}

const std::vector<uint32_t> kTwoLayerFaces = {0u, 1u, 2u, 3u, 4u, 5u};

// Two parallel 3 mm triangles, `gap` query radii apart. Both move by half of a change of the gap.
std::vector<float> twoLayers(float gap) {
    const float z = 0.5f * gap * kHighRadius;
    return {0, 0, -z, 0.003f, 0, -z, 0, 0.003f, -z, 0, 0, z, 0.003f, 0, z, 0, 0.003f, z};
}

// Separation and reversal. The vertices return to their anchors, so only the summed relative motion shows that
// the contacts dropped at 1.32 r may be back.
const std::vector<float> kReversalGaps = {0.90f, 1.32f, 0.90f, 0.48f, 0.90f, 0.90f, 0.90f, 0.48f};
const std::vector<uint32_t> kReversalModes = {kModeF, kModeR, kModeT, kModeR, kModeT, kModeR, kModeF, kModeR};

void testMeshletHighVtRefreshSchedule() {
    std::printf("[test] CUDA meshlet-knn high recall: VT refresh on relative motion\n");
    const float r = kHighRadius;
    for (const bool serial : {false, true}) {
        HighMeshlet det(twoLayers(0.9f), kTwoLayerFaces), ref(twoLayers(0.9f), kTwoLayerFaces);
        if (!det.det || !ref.det) return;
        CHECK(fcd_test_meshlet_serial_dag(det.det, serial) == 0, "launch order hook failed");
        std::vector<float> anchor;
        for (size_t i = 0; i < kReversalGaps.size(); ++i) {
            const std::vector<float> pos = twoLayers(kReversalGaps[i]);
            det.detect(pos);
            ref.detectFresh(pos);
            det.expect(kReversalModes[i], static_cast<uint32_t>(i % 6u), "reversal", i);
            CHECKF(det.state().step == i + 1u && det.state().words == 16u, "reversal step %zu: wrong state", i);
            CHECKF(det.vt.size() == (i == 1u ? 0u : 6u), "reversal step %zu: %zu VT pairs", i, det.vt.size());
            expectSamePairs(det, ref, "reversal", i);
            // A VT-only refresh must not move the anchors of the absolute motion test.
            if (kReversalModes[i] == kModeF) anchor = pos;
            CHECKF(det.anchors() == anchor, "reversal step %zu: anchors moved", i);
        }
    }

    // First contact: 0.35 r per vertex stays below the absolute 0.45 r test, but the layers close by 0.70 r.
    HighMeshlet first(twoLayers(1.1f), kTwoLayerFaces), ref(twoLayers(1.1f), kTwoLayerFaces);
    if (!first.det || !ref.det) return;
    first.detect(twoLayers(1.1f));
    first.expect(kModeF, 0u, "first contact", 0u);
    CHECK(first.vt.empty(), "first contact: unexpected VT pairs beyond the radius");
    first.detect(twoLayers(0.4f));
    first.expect(kModeT, 1u, "first contact", 1u);
    CHECK(first.vt.size() == 6u, "first contact: VT pairs missed");
    ref.detectFresh(twoLayers(0.4f));
    expectSamePairs(first, ref, "first contact", 1u);

    // Slow approach. The refresh waits until the sum exceeds 0.45 r, so the step at 0.60 r may still miss pairs.
    HighMeshlet slow(twoLayers(1.04f), kTwoLayerFaces);
    if (!slow.det) return;
    const std::vector<float> gaps = {1.04f, 1.04f, 1.04f, 1.04f, 0.60f, 0.16f};
    const std::vector<uint32_t> modes = {kModeF, kModeR, kModeR, kModeR, kModeR, kModeT};
    for (size_t i = 0; i < gaps.size(); ++i) {
        slow.detect(twoLayers(gaps[i]));
        slow.expect(modes[i], static_cast<uint32_t>(i), "slow approach", i);
        if (i < 4u) CHECKF(slow.state().budget == 0.0f, "slow approach step %zu: budget without motion", i);
        if (i == 4u) CHECK(std::fabs(slow.state().budget - 0.44f * r) < 1e-3f * r, "slow approach: wrong budget");
    }
    ref.detectFresh(twoLayers(0.16f));
    CHECK(slow.vt.size() == 6u, "slow approach: VT pairs missed after the refresh");
    expectSamePairs(slow, ref, "slow approach", 5u);
}

// Folds inside one 1-ring, where graph neighbors cannot supply the face. Reuse must find it in the crease table.
void testMeshletHighCreaseReuse() {
    std::printf("[test] CUDA meshlet-knn high recall: 1-ring creases on reuse\n");
    struct Case { const char* name; std::vector<float> pos; std::vector<uint32_t> faces; uint32_t vertex; size_t ee; };
    const std::vector<Case> cases = {
        {"hinge", {0, 0, 0, 0.01f, 0, 0, 0, 0.01f, 0, 0, 0, 0.0027f}, {0, 1, 2, 2, 1, 3}, 3u, 2u},
        // Faces 0 and 2 share only vertex 2.
        {"fan", {0, 0, 0, 0.007f, 0, 0, 0.007f, 0.007f, 0, 0.007f, 0.007f, 0.007f, 0, 0, 0.0027f},
         {0, 1, 2, 2, 1, 3, 2, 3, 4}, 4u, 3u},
    };
    for (const Case& c : cases) {
        HighMeshlet det(c.pos, c.faces), ref(c.pos, c.faces);
        if (!det.det || !ref.det) return;
        det.detect(c.pos);
        CHECKF(det.vt.empty() && det.ee.empty(), "%s: contacts before the fold", c.name);
        std::vector<float> folded = c.pos;
        folded[c.vertex * 3u + 2u] = 0.0001f;
        ref.detectFresh(folded);
        CHECKF(ref.vt.size() == 2u && ref.ee.size() == c.ee, "%s: discovery found %zu VT and %zu EE pairs",
               c.name, ref.vt.size(), ref.ee.size());
        for (uint32_t i = 1u; i <= 5u; ++i) {
            det.detect(folded);
            det.expect(kModeR, i, c.name, i);
            expectSamePairs(det, ref, c.name, i);
        }
    }
}

void testMeshletHighCreaseSeeds() {
    std::printf("[test] CUDA meshlet-knn high recall: cold and warm crease probes at zero and positive budget\n");
    // Face 0 folds onto vertex 3. Face 2 is disconnected, so its seed alone cannot reach face 0.
    const std::vector<float> rest = {
        0, 0, 0, 0.01f, 0, 0, 0, 0.01f, 0, 0, 0, 0.0001f,
        0, 0, 0.004f, 0.003f, 0, 0.004f, 0, 0.003f, 0.004f
    };
    HighMeshlet det(rest, {0, 1, 2, 2, 1, 3, 4, 5, 6});
    if (!det.det) return;
    for (bool warm : {false, true}) {
        for (bool move : {false, true}) {
            det.detectFresh(rest);
            uint32_t hints[4] = {}, reordered = 0;
            CHECK(fcd_test_meshlet_reverse_hints(det.det, 0u, -1, hints, &reordered) == 0, "clear meshlet history");
            if (warm) CHECK(fcd_test_meshlet_seed_vt(det.det, 3u, 2u) == 0, "inject non-local VT seed");
            auto pos = rest;
            if (move) pos[3u * 3u + 2u] += 0.0001f;
            det.detect(pos);
            det.expect(kModeR, 1u, "crease seed", 1u);
            CHECK(move ? det.state().budget > 0.0f : det.state().budget == 0.0f, "unexpected crease budget");
            std::vector<uint32_t> got, expected;
            for (const auto& pair : det.vt) if (pair.first == 3u) got.push_back(pair.second);
            if (warm || move) expected.push_back(0u);
            if (warm) expected.push_back(2u);
            CHECKF(got == expected, "crease seed: warm=%d move=%d, wrong faces for vertex 3", warm, move);
        }
    }
}

void testMeshletHighWideRing(uint32_t n) {
    std::printf("[test] CUDA meshlet-knn high recall: crease cutoff on a %u-spoke fan\n", n);
    // The extra triangle covers the center, but only its last neighbor, vertex n, connects them.
    std::vector<float> pos{0, 0, 0};
    std::vector<uint32_t> faces;
    for (uint32_t i = 0u; i < n; ++i) {
        const float angle = (6.2831853f / n) * i;
        pos.insert(pos.end(), {0.005f * std::cos(angle), 0.005f * std::sin(angle), 0});
        faces.insert(faces.end(), {0u, i + 1u, (i + 1u) % n + 1u});
    }
    pos.insert(pos.end(), {-0.004f, -0.003f, 0, 0, 0.005f, 0});
    faces.insert(faces.end(), {n, n + 1u, n + 2u});
    auto height = [&](float h) {
        for (uint32_t v = n; v <= n + 2u; ++v) pos[3u * v + 2u] = h;
    };
    height(0.003f);
    if (n == 31u) {
        // The fan fills all 32 vertex slots. Face n is in a different meshlet outside the
        // center's short masks. Use a disconnected face to check propagation via slot 7 too.
        pos.insert(pos.end(), {-0.002f, -0.002f, 0.004f, 0.002f, -0.002f, 0.004f, 0, 0.002f, 0.004f});
        faces.insert(faces.end(), {n + 3u, n + 4u, n + 5u});
    }
    HighMeshlet det(pos, faces);
    if (!det.det) return;
    const auto vt = std::make_pair(0u, n);
    if (n == 31u) {
        det.detect(pos);
        CHECK(!std::binary_search(det.vt.begin(), det.vt.end(), vt), "wide ring: false VT outside local masks");
        uint32_t hints[4] = {}, reordered = 0;
        CHECK(fcd_test_meshlet_reverse_hints(det.det, 0u, -1, hints, &reordered) == 0, "clear fan history");
        CHECK(fcd_test_meshlet_seed_vt(det.det, 8u, n + 1u) == 0, "seed only the eighth neighbor");
        det.detect(pos);
        det.expect(kModeR, 1u, "eighth neighbor", 1u);
        CHECK(std::binary_search(det.vt.begin(), det.vt.end(), std::make_pair(0u, n + 1u)),
              "wide ring: the overflow marker hid the eighth neighbor's seed");
        return;
    }
    const auto ee = std::make_pair(det.edge(0u, 2u), det.edge(10u, 12u));
    auto check = [&](float h, uint32_t mode) {
        height(h);
        det.detect(pos);
        CHECKF(det.state().mode == mode, "wide ring: expected mode %u at height %g", mode, h);
        const bool inside = h < 0.0024f;
        CHECKF(std::binary_search(det.vt.begin(), det.vt.end(), vt) == inside,
               "wide ring: wrong VT (0,10) in mode %u at height %g", mode, h);
        // The two edges cross in projection. Only (0,10) witnesses their locality.
        CHECKF(std::binary_search(det.ee.begin(), det.ee.end(), ee) == inside,
               "wide ring: wrong EE (%u,%u) in mode %u at height %g", ee.first, ee.second, mode, h);
    };
    for (uint32_t mode : {kModeR, kModeF, kModeT}) {
        height(0.003f);
        det.detectFresh(pos);
        CHECK(!std::binary_search(det.vt.begin(), det.vt.end(), vt), "wide ring: false initial VT");
        for (float h : {0.003f, 0.0023f, 0.0025f, 0.003f}) {
            if (mode == kModeF) fcd_reset(det.det);
            if (mode == kModeT) {
                // Two other spokes move 2 mm in opposite directions. Trigger VT refresh without a full step.
                pos[3u * 5u + 2u] = 0.002f - pos[3u * 5u + 2u];
                pos[3u * 6u + 2u] = -pos[3u * 5u + 2u];
            }
            check(h, mode);
            // Discovery must tag this slot local so that own-history reuse also applies the cutoff.
            if (mode != kModeR && h == 0.0023f) check(0.0025f, kModeR);
        }
    }
}

// The displacement extrema are reduced per 256-thread block. Padding and virtual samples must not take part.
void testMeshletHighMotionReduction() {
    std::printf("[test] CUDA meshlet-knn high recall: motion reduction across blocks\n");
    const float r = kHighRadius;
    for (const uint32_t n : {255u, 256u, 257u}) {
        std::vector<float> rest;
        std::vector<uint32_t> faces;
        for (uint32_t i = 0u; i < n; ++i) {
            rest.insert(rest.end(), {static_cast<float>(i) * 0.05f, static_cast<float>(i % 2u) * 0.01f, 0.0f});
            if (i + 2u < n) faces.insert(faces.end(), {i, i + 1u, i + 2u});
        }
        HighMeshlet det(rest, faces);
        if (!det.det) return;
        det.detect(rest);
        CHECKF(det.state().virtuals > 0u, "n=%u: expected virtual samples", n);
        std::vector<float> pos = rest;
        for (uint32_t step = 1u; step <= 4u; ++step) {
            const uint32_t axis = (step - 1u) % 3u;
            const float d = (step % 2u ? 0.15f : -0.15f) * r;
            for (uint32_t i = 0u; i < n; ++i) pos[i * 3u + axis] += d;
            det.detect(pos);
            det.expect(kModeR, step, "translation", step);
            CHECKF(det.state().budget < 1e-3f * r, "n=%u step %u: translation added %g to the budget",
                   n, step, det.state().budget);
        }
        // One vertex moves against all others: 0.25 r each, 0.50 r relative.
        for (const uint32_t odd : {0u, n / 2u, n - 1u}) {
            fcd_reset(det.det);
            det.detect(rest);
            pos = rest;
            for (uint32_t i = 0u; i < n; ++i) pos[i * 3u + 1u] += (i == odd ? -0.25f : 0.25f) * r;
            det.detect(pos);
            det.expect(kModeT, 1u, "opposite vertex", odd);
        }
    }
}

void testMeshletHighRadiusAndNonFinite() {
    std::printf("[test] CUDA meshlet-knn high recall: radius change and non-finite recovery\n");
    const float r = kHighRadius, wider = std::nextafterf(r, 1.0f);
    CHECK(r * r != wider * wider, "the radii must differ on the device");
    HighMeshlet det(twoLayers(0.9f), kTwoLayerFaces), ref(twoLayers(0.9f), kTwoLayerFaces);
    if (!det.det || !ref.det) return;
    det.detect(twoLayers(0.9f));
    det.detect(twoLayers(1.1f));
    det.expect(kModeR, 1u, "radius", 1u);
    CHECK(std::fabs(det.state().budget - 0.2f * r) < 1e-3f * r, "radius: motion missing from the budget");
    det.detect(twoLayers(1.1f), wider);
    det.expect(kModeF, 0u, "radius", 2u);
    det.detect(twoLayers(1.1f), wider);
    det.expect(kModeR, 1u, "radius", 3u);
    det.detect(twoLayers(1.1f));
    det.expect(kModeF, 0u, "radius", 4u);

    // Adjacent positive floats can have identical subnormal squares. Both the cached
    // graph parameters and the previous radius on the device must retain the raw value.
    const float tiny = std::ldexp(1.0f, -65), next = std::nextafterf(tiny, 1.0f);
    CHECK(tiny != next && tiny * tiny == next * next, "expected distinct radii with equal FP32 squares");
    auto scaled = twoLayers(0.9f);
    for (float& x : scaled) x *= tiny / r;
    HighMeshlet small(scaled, kTwoLayerFaces, tiny);
    if (!small.det) return;
    uint32_t step = 0u;
    for (float radius : {tiny, tiny, next, next, tiny}) {
        small.detect(scaled, radius);
        small.expect(step % 2u ? kModeR : kModeF, step % 2u, "equal radius squares", step);
        CHECK(small.state().step == step + 1u, "tiny radius change reset the step counter");
        ++step;
    }

    fcd_reset(det.det);
    for (const float gap : {0.90f, 1.32f, 0.90f}) det.detect(twoLayers(gap));
    det.expect(kModeT, 2u, "non-finite", 2u);
    std::vector<float> bad = twoLayers(0.9f);
    bad[4u * 3u + 1u] = std::nanf("");
    det.detect(bad);
    det.expect(kModeF, 0u, "non-finite", 3u);
    for (const auto& p : det.vt) CHECK(p.first != 4u && p.second != 1u, "non-finite: pair with the bad vertex");
    ref.detectFresh(twoLayers(0.9f));
    for (uint32_t i = 0u; i < 3u; ++i) {
        det.detect(twoLayers(0.9f));
        // The step after the bad frame still sees it as the previous position.
        det.expect(i == 0u ? kModeF : kModeR, i, "non-finite", 4u + i);
        expectSamePairs(det, ref, "non-finite", 4u + i);
    }
}

// Three edges of different reordered positions and thread blocks scatter to one hint slot of edge (0, 1).
// The lowest original ID must win, whatever the order in which they run.
void testMeshletHighReverseHints() {
    if (kBothSides) return;  // each edge keeps its lower partners itself, so reuse does not send these hints
    std::printf("[test] CUDA meshlet-knn high recall: deterministic reverse hints\n");
    const float r = kHighRadius;
    constexpr uint32_t count = 44u, last = 3u * (count - 1u);
    std::vector<float> pos;
    std::vector<uint32_t> faces;
    for (uint32_t i = 0u; i < count; ++i) {
        const bool stacked = i < 2u || i == count - 1u;
        const float x = stacked ? 0.0f : 0.1f * static_cast<float>(i);
        const float z = i == 1u ? 0.60f * r : (i == count - 1u ? -0.70f * r : 0.0f);
        pos.insert(pos.end(), {x, 0, z, x + 0.003f, 0, z, x, 0.003f, z});
        faces.insert(faces.end(), {3u * i, 3u * i + 1u, 3u * i + 2u});
    }
    pos[4u * 3u + 2u] = 1.30f * r;  // vertex 4 does not reach face 0
    HighMeshlet det(pos, faces);
    if (!det.det) return;
    const uint32_t target = det.edge(0u, 1u);
    // (4, 5) sees face 0 from its second endpoint only, (3, 5) and (last, last + 1) from their first.
    const uint32_t winner = det.edge(4u, 5u), sibling = det.edge(3u, 5u), remote = det.edge(last, last + 1u);
    uint32_t hints[4] = {}, reWinner = 0u, reSibling = 0u, reRemote = 0u, unused = 0u;
    det.detect(pos);
    CHECK(fcd_test_meshlet_reverse_hints(det.det, winner, -2, hints, &reWinner) == 0 &&
          fcd_test_meshlet_reverse_hints(det.det, sibling, -2, hints, &reSibling) == 0 &&
          fcd_test_meshlet_reverse_hints(det.det, remote, -2, hints, &reRemote) == 0, "hint hook failed");
    CHECKF(((winner + 1u) & 3u) == (sibling & 3u) && (sibling & 3u) == (remote & 3u), "edges %u, %u, %u do not compete",
           winner, sibling, remote);
    CHECKF(winner < sibling && sibling < remote && reSibling < reWinner && reWinner / 128u != reRemote / 128u,
           "unexpected edge order: %u, %u, %u", reWinner, reSibling, reRemote);

    std::vector<uint32_t> expected = {det.edge(3u, 4u), winner, det.edge(last + 1u, last + 2u), UINT32_MAX};
    std::sort(expected.begin(), expected.end());
    fcd_reset(det.det);
    for (uint32_t step = 0u; step < 8u; ++step) {
        det.detect(pos);
        det.expect(step % 6u ? kModeR : kModeF, step % 6u, "reverse hints", step);
        CHECK(fcd_test_meshlet_reverse_hints(det.det, target, -2, hints, &unused) == 0, "hint hook failed");
        std::vector<uint32_t> got(hints, hints + 4);
        std::sort(got.begin(), got.end());
        CHECKF(got == expected, "step %u: hints %u %u %u %u", step, hints[0], hints[1], hints[2], hints[3]);
    }

    // With one hint as the only history, the step must recover that pair. With none, it finds nothing.
    for (int32_t keep = -1; keep < 4; ++keep) {
        fcd_reset(det.det);
        det.detect(pos);
        CHECK(fcd_test_meshlet_reverse_hints(det.det, target, keep, hints, &unused) == 0, "hint hook failed");
        det.detect(pos);
        det.expect(kModeR, 1u, "single hint", 1u);
        const uint32_t hint = keep >= 0 ? hints[keep] : UINT32_MAX;
        if (hint < det.ne) {
            CHECKF(std::count(det.ee.begin(), det.ee.end(), std::make_pair(target, hint)) == 1,
                   "hint slot %d: pair (%u, %u) missed", keep, target, hint);
        } else {
            CHECKF(det.ee.empty(), "hint slot %d: %zu EE pairs without history", keep, det.ee.size());
        }
    }

    // Triangle 2 has triangle 1 in its first VT slot and triangle 0 in its second. Both scatter on every step.
    pos.clear();
    for (const float z : {0.0f, 1.10f * r, 0.60f * r}) pos.insert(pos.end(), {0, 0, z, 0.003f, 0, z, 0, 0.003f, z});
    faces.resize(9u);
    HighMeshlet second(pos, faces);
    if (!second.det) return;
    for (uint32_t step = 0u; step < 4u; ++step) {
        second.detect(pos);
        CHECK(fcd_test_meshlet_reverse_hints(second.det, second.edge(0u, 1u), -2, hints, &unused) == 0, "hint hook failed");
        CHECKF(std::count(hints, hints + 4, second.edge(6u, 7u)) == 1, "second VT slot sent no hint at step %u", step);
    }

    if (kMeshletSlots != 8u) return;
    // Four nearer faces push face 0 into the upper half of the VT slots, which must scatter as well.
    constexpr float wide = 0.010f;
    const float heights[6] = {0.0f, 0.0105f, 0.0110f, 0.0115f, 0.0120f, 0.0065f};
    pos.clear();
    for (const float z : heights) pos.insert(pos.end(), {0, 0, z, 0.003f, 0, z, 0, 0.003f, z});
    faces.clear();
    for (uint32_t v = 0u; v < 18u; ++v) faces.push_back(v);
    HighMeshlet upper(pos, faces, wide);
    if (!upper.det) return;
    const uint32_t low = upper.edge(0u, 1u), high = upper.edge(15u, 16u);
    for (uint32_t step = 0u; step < 2u; ++step) {
        fcd_reset(upper.det);
        for (uint32_t i = 0u; i <= step; ++i) upper.detect(pos, wide);
        CHECK(fcd_test_meshlet_reverse_hints(upper.det, low, -2, hints, &unused) == 0, "hint hook failed");
        const int32_t slot = static_cast<int32_t>(std::find(hints, hints + 4, high) - hints);
        CHECKF(slot < 4, "upper VT slot sent no hint at step %u", step);
        if (slot == 4) continue;
        CHECK(fcd_test_meshlet_reverse_hints(upper.det, low, slot, hints, &unused) == 0, "hint hook failed");
        upper.detect(pos, wide);
        CHECKF(std::count(upper.ee.begin(), upper.ee.end(), std::make_pair(low, high)) == 1,
               "upper VT slot: hinted pair missed after step %u", step);
    }
}

// Internal parity graphs with changing position pointers, and a user graph that captures both parities.
void testMeshletHighGraphReplay() {
    std::printf("[test] CUDA meshlet-knn high recall: internal and user CUDA Graph replay\n");
    std::vector<std::vector<float>> poses;
    for (const float gap : kReversalGaps) poses.push_back(twoLayers(gap));
    HighMeshlet det(poses[0], kTwoLayerFaces), ref(poses[0], kTwoLayerFaces);
    if (!det.det || !ref.det) return;
    DeviceDetectBuffers a, b;
    cudaStream_t stream = nullptr;
    const bool ready = a.alloc(poses[0], det.vtCap, det.eeCap) && b.alloc(poses[0], det.vtCap, det.eeCap) &&
                       cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess;
    CHECK(ready, "graph replay buffers failed");
    if (!ready) return;
    const size_t bytes = poses[0].size() * sizeof(float);
    auto upload = [&](float* d_pos, const std::vector<float>& pos) {
        CHECK(cudaMemcpy(d_pos, pos.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess, "pose upload failed");
    };
    auto compare = [&](const DeviceDetectBuffers& out, const char* name, size_t step) {
        det.read(out);
        ref.detect(poses[step]);
        expectSamePairs(det, ref, name, step);
    };

    // Each parity runs twice per pointer, then switches: the replay must patch the gather node.
    fcd_reset(det.det);
    for (size_t i = 0; i < poses.size(); ++i) {
        float* d_pos = (i / 2u) % 2u ? b.d_pos : a.d_pos;
        upload(d_pos, poses[i]);
        upload(d_pos == a.d_pos ? b.d_pos : a.d_pos, twoLayers(3.0f));
        det.encode(a, d_pos, stream);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "internal graph sync failed");
        compare(a, "internal graph", i);
        det.expect(kReversalModes[i], static_cast<uint32_t>(i % 6u), "internal graph", i);
    }

    auto capture = [&](float firstRadius, float secondRadius) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin capture failed");
        det.encode(a, a.d_pos, stream, firstRadius);
        det.encode(b, b.d_pos, stream, secondRadius);
        CHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph, "end capture failed");
        if (graph) {
            CHECK(instantiateGraph(&exec, graph) == cudaSuccess && exec, "instantiate failed");
            cudaGraphDestroy(graph);
        }
        return exec;
    };
    fcd_reset(det.det);
    cudaGraphExec_t exec = capture(kHighRadius, kHighRadius);
    if (exec) {
        for (int pass = 0; pass < 2; ++pass) {
            fcd_reset(det.det);
            fcd_reset(ref.det);
            for (size_t i = 0; i + 1u < poses.size(); i += 2u) {
                upload(a.d_pos, poses[i]);
                upload(b.d_pos, poses[i + 1u]);
                CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch failed");
                CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "graph sync failed");
                compare(a, "user graph", i);
                compare(b, "user graph", i + 1u);
                det.expect(kReversalModes[i + 1u], static_cast<uint32_t>((i + 1u) % 6u), "user graph", i + 1u);
            }
        }
        cudaGraphExecDestroy(exec);
    }

    // Warm up at r, then capture a radius increase at odd parity. The device step includes the
    // warm-up. Relative to that step, replay ends at (age, step) = (1,2), (3,4), (5,6), (1,8).
    // Also change radius inside the pair, starting at even parity. Both steps must then be full.
    const auto pose = twoLayers(1.05f);
    upload(a.d_pos, pose);
    upload(b.d_pos, pose);
    const float wider = 1.1f * kHighRadius;
    for (bool alternate : {false, true}) {
        const float second = alternate ? kHighRadius : wider;
        const uint32_t warmSteps = alternate ? 2u : 1u;
        fcd_reset(det.det);
        fcd_reset(ref.det);
        for (uint32_t i = 0; i < warmSteps; ++i) {
            det.detect(pose);
            ref.detect(pose);
        }
        exec = capture(wider, second);
        if (!exec) continue;
        for (uint32_t step = 2u; step <= 8u; step += 2u) {
            CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess, "radius graph launch failed");
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "radius graph sync failed");
            det.read(a);
            ref.detect(pose, wider);
            expectSamePairs(det, ref, "radius graph", step - 1u);
            CHECK(det.vt.size() == 6u, "radius graph missed newly in-range faces");
            det.read(b);
            ref.detect(pose, second);
            expectSamePairs(det, ref, "radius graph", step);
            det.expect(alternate ? kModeF : kModeR, alternate ? 0u : (step - 1u) % 6u, "radius graph", step);
            const auto s = det.state(), expected = ref.state();
            CHECKF(s.step == warmSteps + step && s.step == expected.step &&
                   s.age == expected.age && s.mode == expected.mode,
                   "radius graph: after %u warm-up and %u captured steps, age %u step %u",
                   warmSteps, step, s.age, s.step);
        }
        cudaGraphExecDestroy(exec);
        det.detect(pose, second);
        ref.detect(pose, second);
        expectSamePairs(det, ref, "after radius graph", 9u);
        det.expect(kModeR, alternate ? 1u : 2u, "after radius graph", 9u);
        CHECK(det.state().step == warmSteps + 9u, "step counter lost on return to ordinary detection");
    }
    cudaStreamDestroy(stream);
}

void testMeshletHigh() {
    testMeshletHighVtRefreshSchedule();
    testMeshletHighCreaseReuse();
    testMeshletHighCreaseSeeds();
    testMeshletHighWideRing(10u);
    testMeshletHighWideRing(31u);
    testMeshletHighMotionReduction();
    testMeshletHighRadiusAndNonFinite();
    testMeshletHighReverseHints();
    testMeshletHighGraphReplay();
}
#endif // !FCD_TEST_SPATIAL_ONLY

} // namespace

int main(int argc, char** argv) {
    int devCount = 0;
    const cudaError_t err = cudaGetDeviceCount(&devCount);
    if (err != cudaSuccess || devCount <= 0) {
        std::printf("SKIP: no CUDA GPU available (%s)\n", cudaGetErrorString(err));
        return 77;
    }

#ifndef FCD_TEST_SPATIAL_ONLY
    if (argc == 2 && std::strcmp(argv[1], "--meshlet-high-only") == 0) {
        testMeshletHigh();
        std::printf("%d check(s) failed\n", g_failures);
        return g_failures ? 1 : 0;
    }
#endif
    testMeshletSpatialDiscovery();
    testMeshletSpatialDenseEmission();
#ifdef FCD_EE_BOTH_SIDES
    testMeshletSpatialReverseOwners();
#endif
#ifndef FCD_TEST_SPATIAL_ONLY
    if (argc == 2 && std::strcmp(argv[1], "--meshlet-spatial-only") == 0) return g_failures ? 1 : 0;
    testMeshletHigh();
    testCudaGraphCaptureAllBackends();
    testCudaGraphAfterSetBackendAndRebuildGuard();
    testMeshletQueryRadiusIncreaseAndCapture();
    testMeshletRebuildOnNonBlockingStream();
    testMeshletApproachingSheetsNoTunneling();
    testMeshletVtUniqueAfterRediscovery();
    testMeshletK8UpperSlotVtToEeSeeding();
    if (kMeshletSlots == 8u) testStK8FanRecovery();
    if (kMeshletSlots == 8u) testStK8VtTailOnRefresh();
    testMultiGpuDeviceIsolation();
    testFoundCountsExceedASmallPairCapacity();
    testSharedWorlds();
    testConcurrentMortonClones();
    if (kMeshletSlots == 4u) testStKnnOverflowNearestFour();
    testStKnnOverflowReuse();
    testStKnnShuffledIds();
    testDirectedVtValidationAndSwitch();
    testDirectedVtMultiWorldOracleAndFarOffset();
    testDirectedVtApproachingMaskAndSingleStepGraph();
    testDirectedVtRadiusShrinkAndGrow();
    testDirectedVtGroupExclusion();
    testGridHashAllocationRetry();
    testBvhHighRecallAndCudaGraph();
    testAmortizedBvhNonFiniteRecovery();
    testBvhRecoveringVertexKeepsTheCorrectivePass();
    testAmortizedBvhRadiusGrowth();
    testBvhFaceFrameKeepsNearContacts();
    testBvhLongEdge();

    if (g_failures == 0) {
        std::printf("ALL CUDA REGRESSION TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
    return 1;
#else
    (void)argc;
    (void)argv;
    return g_failures ? 1 : 0;
#endif
}
