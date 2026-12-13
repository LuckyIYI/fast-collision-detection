#include <algorithm>
#include <cmath>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "fast_collision.h"
#include "fast_collision_cuda.h"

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

FcdDetectStats measureFreshBvh8(
    const std::vector<float>& pos,
    const std::vector<uint32_t>& faces,
    float qR
) {
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    FcdConfig cfg{};
    fcd_default_config(FCD_BACKEND_BVH8, qR, &cfg);
    FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
    CHECK(det != nullptr, "reference bvh8 create failed");
    FcdDetectStats stats{};
    if (det) {
        CHECK(fcd_detect(det, pos.data(), qR, nullptr, nullptr, nullptr, nullptr, &stats) == 0,
              "reference bvh8 detect failed");
        fcd_destroy(det);
    }
    return stats;
}

void testCudaGraphCaptureAllBackends() {
    std::printf("[test] CUDA Graph capture across all 4 backends\n");
    CHECK(fcd_cuda_set_device(0) == 0, "fcd_cuda_set_device(0) failed");

    std::vector<float> pos;
    std::vector<uint32_t> faces;
    makeTwoSheets(16, 0.01f, 0.004f, pos, faces);
    const uint32_t nv = static_cast<uint32_t>(pos.size() / 3);
    const uint32_t nf = static_cast<uint32_t>(faces.size() / 3);
    const float qR = 0.01f;

    const FcdDetectStats refStats = measureFreshBvh8(pos, faces, qR);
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
                    CHECKF(hCnt[0] == refStats.vt_count && hCnt[1] == refStats.ee_count,
                           "%s graph replay counts (%u, %u) != ref (%u, %u)",
                           names[b], hCnt[0], hCnt[1], refStats.vt_count, refStats.ee_count);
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

// ST-kNN renumbers a mesh with shuffled vertex IDs into Morton order (CollisionMesh::wantsStRemap:
// at least 1024 vertices, edges far apart in ID order). Its pairs must still come back in the
// caller's IDs: every VT pair lies within the radius of the caller's geometry, and the counts
// match the same mesh with ordered IDs.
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
        fcd_destroy(det);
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
    uint32_t selfEe = 0;
    for (uint32_t i = 0; i < shuffled.stats.ee_count; ++i) {
        if (shuffled.ee0[i] == shuffled.ee1[i]) { ++selfEe; }
    }
    CHECKF(selfEe == 0u, "%u shuffled-mesh EE pairs pair an edge with itself", selfEe);
    const FcdDetectStats& a = ordered.stats;
    const FcdDetectStats& b = shuffled.stats;
    CHECKF(a.vt_count > 0u && a.ee_count > 0u, "ordered mesh found (%u, %u) pairs", a.vt_count, a.ee_count);
    CHECKF(10u * b.vt_count >= 9u * a.vt_count && 9u * b.vt_count <= 10u * a.vt_count &&
           10u * b.ee_count >= 9u * a.ee_count && 9u * b.ee_count <= 10u * a.ee_count,
           "shuffled (%u, %u) pairs far from ordered (%u, %u)", b.vt_count, b.ee_count, a.vt_count, a.ee_count);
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

} // namespace

int main() {
    int devCount = 0;
    const cudaError_t err = cudaGetDeviceCount(&devCount);
    if (err != cudaSuccess || devCount <= 0) {
        std::printf("SKIP: no CUDA GPU available (%s)\n", cudaGetErrorString(err));
        return 77;
    }

    testCudaGraphCaptureAllBackends();
    testCudaGraphAfterSetBackendAndRebuildGuard();
    testMeshletQueryRadiusIncreaseAndCapture();
    testMeshletApproachingSheetsNoTunneling();
    testMeshletVtUniqueAfterRediscovery();
    testMultiGpuDeviceIsolation();
    testFoundCountsExceedASmallPairCapacity();
    testSharedWorlds();
    testConcurrentMortonClones();
    testStKnnShuffledIds();
    testDirectedVtValidationAndSwitch();
    testDirectedVtMultiWorldOracleAndFarOffset();
    testDirectedVtApproachingMaskAndSingleStepGraph();
    testDirectedVtRadiusShrinkAndGrow();

    if (g_failures == 0) {
        std::printf("ALL CUDA REGRESSION TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
    return 1;
}
