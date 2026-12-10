#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

    for (int b = 0; b < 4; ++b) {
        (void)cudaGetLastError();
        FcdConfig cfg{};
        fcd_default_config(backends[b], qR, &cfg);
        FcdDetector* det = fcd_create(pos.data(), nv, faces.data(), nf, &cfg);
        CHECKF(det != nullptr, "%s create failed", names[b]);
        if (!det) continue;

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
    testMultiGpuDeviceIsolation();
    testFoundCountsExceedASmallPairCapacity();

    if (g_failures == 0) {
        std::printf("ALL CUDA REGRESSION TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
    return 1;
}
